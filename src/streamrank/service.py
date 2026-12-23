"""The recommendation API.

Run with: python -m uvicorn streamrank.service:app --port 8000 --workers 2 --no-access-log

Each worker needs about 1.7GB of memory, mostly PyTorch. Four of them, plus Docker, ran a 16GB
laptop out of memory at start-up.

GET /recommend?user_id=17&k=10 runs the whole path: live features from Redis, a shortlist from
Qdrant, the ranker, then exploration. Every video shown is logged to Redpanda with the model
version and the chance it had of being shown, which off-policy evaluation needs later.

The registry says which model is live. If it also names a shadow model, that one handles a share of
the same requests afterwards on another thread. Its answers are compared and logged, never returned.
"""

import json
import os
import queue
import random
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import redis
import torch
from confluent_kafka import Producer
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from grpc import RpcError
from qdrant_client import QdrantClient, grpc

from streamrank.bundle import Bundle, collection
from streamrank.checks import connect
from streamrank.online import OnlineStore, connect_redis
from streamrank.registry import Registry
from streamrank.stream import BROKER, IMPRESSIONS, SHADOW

SHORTLIST = 500  # videos the ranker scores
FETCH = 750  # videos asked of Qdrant, so enough are left after removing seen ones
EXPLORE = 0.05  # chance that a slot shows a random shortlisted video instead (docs/M6_RESULTS.md)
SHADOW_SHARE = 0.2  # of requests also sent to the shadow model. It shares the machine, so all of them slows real answers
STATS_REFRESH_S, REGISTRY_POLL_S = 10, 2


def choose(scores: np.ndarray, k: int, explore: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Pick k positions, and the chance each one had of being picked for its slot.

    Slot i holds the i-th best video, but with probability `explore` it shows one drawn evenly from
    those outside the top k instead. No video appears twice. If fewer than k are left outside the
    top k, nothing is explored.
    """
    order = np.argsort(-scores, kind="stable")
    k = min(k, len(order))
    best, rest = order[:k], order[k:]
    if k == 0 or len(rest) < k or explore == 0:
        return best, np.ones(k)
    swap = rng.random(k) < explore
    others = rng.choice(rest, k, replace=False)
    return np.where(swap, others, best), np.where(swap, explore / len(rest), 1 - explore)


@dataclass
class Ranked:
    ids: np.ndarray
    scores: np.ndarray
    policy: str
    marks: list[float]  # clock readings: start, after features, after retrieval, after ranking


class Recommender:
    """One model version, ready to answer requests."""

    def __init__(self, bundle: Bundle, store: OnlineStore, qdrant: QdrantClient, producer=None, explore: float = EXPLORE):
        self.bundle, self.store, self.qdrant, self.producer = bundle, store, qdrant, producer
        self.explore, self.collection = explore, collection(bundle)
        self.rngs = threading.local()
        self.refresh_stats()

    def refresh_stats(self) -> None:
        loaded = self.store.load_stats()
        n = len(self.bundle.catalogue.video_ids)
        self.stats_date, self.stats = loaded or (0, np.zeros((n, 3), np.float32))
        # A brand-new user has no vector. They get the videos with the most long views.
        self.popular = self.bundle.catalogue.video_ids[np.argsort(-self.stats[:, 0], kind="stable")]

    def rows(self, video_ids) -> np.ndarray:
        return np.searchsorted(self.bundle.catalogue.video_ids, video_ids)

    def shortlist(self, user_id: int, user_row: int) -> tuple[np.ndarray, np.ndarray]:
        """Unseen videos with the best two-tower scores, and those scores."""
        ids, scores = self.search(user_row, FETCH)
        keep = self.store.unseen(user_id, ids)
        if keep.sum() < SHORTLIST // 5:  # a heavy user has seen most of them: ask again, leaving those out
            seen = [int(v) for v in self.store.redis.smembers(self.store.key("seen", user_id))]
            return self.search(user_row, SHORTLIST, seen)
        return ids[keep][:SHORTLIST], scores[keep][:SHORTLIST]

    def search(self, user_row: int, limit: int, exclude=()) -> tuple[np.ndarray, np.ndarray]:
        """Best videos by two-tower score. Reads Qdrant's raw reply, which takes half the time of its Python objects."""
        vector = grpc.DenseVector(data=self.bundle.towers.user_vecs[user_row].tolist())
        hidden = grpc.HasIdCondition(has_id=[grpc.PointId(num=v) for v in exclude])
        reply = self.qdrant.grpc_points.Query(grpc.QueryPoints(
            collection_name=self.collection, query=grpc.Query(nearest=grpc.VectorInput(dense=vector)), limit=limit,
            filter=grpc.Filter(must_not=[grpc.Condition(has_id=hidden)]) if len(exclude) else None,
            with_payload=grpc.WithPayloadSelector(enable=False),
        ), timeout=5).result
        n = len(reply)
        return np.fromiter((p.id.num for p in reply), np.int64, n), np.fromiter((p.score for p in reply), np.float32, n)

    def score(self, user_row: int, video_ids: np.ndarray, tower: np.ndarray, history: list[int]) -> np.ndarray:
        rows = self.rows(video_ids)
        logits = self.bundle.long_view_logits(user_row, rows, self.rows(history), self.stats[rows])
        return tower + self.bundle.mix * logits

    def rank(self, user_id: int) -> Ranked:
        """The shortlist with its final scores, before exploration."""
        marks = [time.perf_counter()]
        mark = lambda: marks.append(time.perf_counter())
        users = self.bundle.catalogue.user_ids
        user_row = int(np.searchsorted(users, user_id))
        if user_row < len(users) and users[user_row] == user_id:
            history = self.store.history(user_id, self.bundle.config.history)
            mark()
            ids, tower = self.shortlist(user_id, user_row)
            mark()
            scores, policy = self.score(user_row, ids, tower, history) if len(ids) else tower, "two_stage"
            if not np.isfinite(scores).all():
                raise ValueError(f"model {self.bundle.version} gave a score that is not a number")
        else:
            mark()
            ids = self.popular[:FETCH]
            ids = ids[self.store.unseen(user_id, ids)][:SHORTLIST]
            mark()
            scores, policy = -np.arange(len(ids), dtype=np.float32), "popular"
        mark()
        return Ranked(ids, scores, policy, marks)

    def recommend(self, user_id: int, k: int) -> dict:
        return self.respond(user_id, k, self.rank(user_id))

    def respond(self, user_id: int, k: int, ranked: Ranked) -> dict:
        if not hasattr(self.rngs, "rng"):
            self.rngs.rng = np.random.default_rng()
        picks, chances = choose(ranked.scores, k, self.explore, self.rngs.rng)
        response = {
            "request_id": uuid.uuid4().hex, "user_id": user_id, "model_version": self.bundle.version,
            "policy": ranked.policy,
            "items": [{"video_id": int(ranked.ids[i]), "score": float(ranked.scores[i]), "probability": float(c)}
                      for i, c in zip(picks, chances)],
        }
        self.log(response, len(ranked.ids))
        marks = [*ranked.marks, time.perf_counter()]
        names = ("features", "retrieval", "ranking", "select_and_log")
        response["timing_ms"] = {n: round(1000 * (b - a), 3) for n, a, b in zip(names, marks, marks[1:])}
        return response

    def log(self, response: dict, shortlist_size: int) -> None:
        if self.producer is None:
            return
        shared = {key: response[key] for key in ("request_id", "user_id", "model_version", "policy")}
        shared |= {"served_ms": time.time_ns() // 1_000_000, "shortlist": shortlist_size, "explore": self.explore}
        for position, item in enumerate(response["items"]):
            self.producer.produce(IMPRESSIONS, json.dumps(shared | item | {"position": position}),
                                  key=str(response["user_id"]))
        self.producer.poll(0)


class Shadow:
    """Runs a second model on real requests without affecting the answers people get.

    Requests wait in a short queue for one background thread. When the queue is full they are
    dropped, and errors are logged instead of raised, so a slow or broken model stays harmless.
    """

    def __init__(self, model: Recommender, producer, share: float = SHADOW_SHARE):
        self.model, self.producer, self.share, self.dropped = model, producer, share, 0
        self.queue: queue.Queue = queue.Queue(maxsize=50)
        threading.Thread(target=self._work, daemon=True).start()

    def offer(self, response: dict, live: Ranked) -> None:
        if random.random() >= self.share:
            return
        try:
            self.queue.put_nowait((response["request_id"], response["user_id"], response["model_version"], live))
        except queue.Full:
            self.dropped += 1

    def stop(self) -> None:
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            self.queue.get_nowait()
            self.queue.put_nowait(None)

    def _work(self) -> None:
        top = lambda r: set(r.ids[np.argsort(-r.scores, kind="stable")[:10]].tolist())
        while (task := self.queue.get()) is not None:
            request_id, user_id, live_version, live = task
            row = {"request_id": request_id, "user_id": user_id, "live": live_version,
                   "candidate": self.model.bundle.version, "served_ms": time.time_ns() // 1_000_000,
                   "ms": None, "overlap": None, "error": None}
            start = time.perf_counter()
            try:
                mine = self.model.rank(user_id)
                row["ms"] = 1000 * (time.perf_counter() - start)
                row["overlap"] = len(top(mine) & top(live)) / max(1, len(top(live)))
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"[:300]
            self.producer.produce(SHADOW, json.dumps(row), key=str(user_id))
            self.producer.poll(0)


class Service:
    """The live model and the shadow model, kept in line with the registry."""

    def __init__(self, registry: Registry, device: str, producer, explore: float):
        self.registry, self.device, self.producer, self.explore = registry, device, producer, explore
        self.store = OnlineStore(connect_redis())
        self.qdrant = QdrantClient("127.0.0.1", grpc_port=6334, prefer_grpc=True)
        self.live: Recommender | None = None
        self.shadow: Shadow | None = None
        self.sync()
        if self.live is None:
            raise RuntimeError("no model is live. See streamrank.registry, or run python -m streamrank.demo")

    def load(self, name: str) -> Recommender:
        """Load a version and warm it up, so its first real request isn't slow."""
        model = Recommender(Bundle(self.registry.model(name), self.device), self.store, self.qdrant, None, self.explore)
        # At start-up, use many threads so that connections are opened too. Later, go gently: people are waiting.
        with ThreadPoolExecutor(1 if self.live else 16) as pool:
            list(pool.map(lambda user: model.recommend(int(user), 10), model.bundle.catalogue.user_ids[:50 if self.live else 200]))
        model.producer = self.producer
        return model

    def sync(self) -> None:
        """Load whatever the registry now asks for. The old model keeps answering until the new one is ready."""
        state = self.registry.state()
        wanted = state["stack"][-1] if state["stack"] else None
        if wanted and (self.live is None or self.live.bundle.version != wanted):
            self.live = self.load(wanted)
        current = self.shadow.model.bundle.version if self.shadow else None
        if state["shadow"] != current:
            old, self.shadow = self.shadow, None
            if old:
                old.stop()
            if state["shadow"]:
                try:
                    model = self.load(state["shadow"])
                except Exception as e:  # a broken candidate must still be recorded, and must not stop the API
                    print(f"shadow model {state['shadow']} failed while warming up: {e}")
                    model = Recommender(Bundle(self.registry.model(state["shadow"]), self.device), self.store, self.qdrant)
                self.shadow = Shadow(model, self.producer)

    def recommend(self, user_id: int, k: int) -> dict:
        live, shadow = self.live, self.shadow  # fixed for this request, even if a switch happens now
        ranked = live.rank(user_id)
        response = live.respond(user_id, k, ranked)
        if shadow:
            shadow.offer(response, ranked)
        return response


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = os.environ.get("STREAMRANK_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(int(os.environ.get("STREAMRANK_THREADS", "4")))
    producer = Producer({"bootstrap.servers": BROKER, "linger.ms": 50, "compression.type": "lz4"})
    service = Service(Registry(), device, producer, float(os.environ.get("STREAMRANK_EXPLORE", EXPLORE)))
    videos = connect().execute("SELECT video_id, video_duration / 1000, tag FROM videos").fetchall()
    app.state.videos = {v: {"length_s": length, "topic": tag} for v, length, tag in videos}
    app.state.service, stop = service, threading.Event()

    def every(seconds: float, action) -> None:
        def loop():
            while not stop.wait(seconds):
                try:
                    action()
                except Exception as e:  # keep serving with what is already loaded
                    print(f"background update failed: {type(e).__name__}: {e}")
        threading.Thread(target=loop, daemon=True).start()

    def refresh_stats():
        for model in (service.live, service.shadow.model if service.shadow else None):
            if model:
                model.refresh_stats()

    every(STATS_REFRESH_S, refresh_stats)
    every(REGISTRY_POLL_S, service.sync)
    yield
    stop.set()
    producer.flush(10)


app = FastAPI(title="StreamRank", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def page() -> FileResponse:
    return FileResponse(Path(__file__).with_name("page.html"))


@app.get("/recommend")
def recommend(user_id: int = Query(ge=0), k: int = Query(10, ge=1, le=50)) -> dict:
    try:
        return app.state.service.recommend(user_id, k)
    except redis.RedisError as e:
        raise HTTPException(503, "live features are unavailable") from e
    except RpcError as e:
        raise HTTPException(503, "retrieval is unavailable") from e


@app.get("/history")
def history(user_id: int = Query(ge=0), k: int = Query(10, ge=1, le=50)) -> dict:
    """The person's latest long views, newest first."""
    try:
        return {"user_id": user_id, "video_ids": app.state.service.store.history(user_id, k)}
    except redis.RedisError as e:
        raise HTTPException(503, "live features are unavailable") from e


@app.get("/videos")
def videos(ids: str = Query(pattern=r"^\d+(,\d+){0,99}$")) -> dict:
    """Length and topic numbers. KuaiRand has no titles or pictures."""
    return {i: app.state.videos.get(int(i)) for i in ids.split(",")}


@app.get("/health")
def health() -> dict:
    s = app.state.service
    return {"model_version": s.live.bundle.version, "device": s.live.bundle.device,
            "videos": len(s.live.bundle.catalogue.video_ids), "stats_date": s.live.stats_date, "explore": s.explore,
            "shadow_version": s.shadow.model.bundle.version if s.shadow else None,
            "shadow_dropped": s.shadow.dropped if s.shadow else 0}
