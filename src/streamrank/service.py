"""The recommendation API.

Run with: python -m uvicorn streamrank.service:app --port 8000 --workers 2 --no-access-log

Each worker needs about 1.7GB of memory, mostly PyTorch. Four of them, plus Docker, ran a 16GB
laptop out of memory at start-up.

GET /recommend?user_id=17&k=10 runs the whole path: live features from Redis, a shortlist from
Qdrant, the ranker, then one exploration slot. Every video shown is logged to Redpanda with the
model version and the chance it had of being shown, which off-policy evaluation needs later.
"""

import json
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import numpy as np
import redis
import torch
from confluent_kafka import Producer
from fastapi import FastAPI, HTTPException, Query
from grpc import RpcError
from qdrant_client import QdrantClient, grpc

from streamrank.bundle import Bundle, collection
from streamrank.online import OnlineStore, connect_redis
from streamrank.stream import BROKER, IMPRESSIONS

SHORTLIST = 500  # videos the ranker scores
FETCH = 750  # videos asked of Qdrant, so enough are left after removing seen ones
STATS_REFRESH_S = 10


def choose(scores: np.ndarray, k: int, explore: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Pick k positions, best first, and the chance each one had of being picked for its slot.

    The first k-1 slots always hold the best videos. The last slot normally holds the next best,
    but with probability `explore` it is drawn evenly from everything not yet placed.
    """
    order = np.argsort(-scores, kind="stable")
    k = min(k, len(order))
    if k == 0:
        return order, np.zeros(0)
    rest = order[k - 1:]
    pick = int(rng.integers(len(rest))) if rng.random() < explore else 0
    chance = explore / len(rest) + (1 - explore if pick == 0 else 0)
    return np.r_[order[:k - 1], rest[pick]], np.r_[np.ones(k - 1), chance]


class Recommender:
    def __init__(self, bundle: Bundle, store: OnlineStore, qdrant: QdrantClient, producer=None, explore: float = 0.1):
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

    def recommend(self, user_id: int, k: int) -> dict:
        marks = [time.perf_counter()]
        mark = lambda: marks.append(time.perf_counter())
        users = self.bundle.catalogue.user_ids
        user_row = int(np.searchsorted(users, user_id))
        known = user_row < len(users) and users[user_row] == user_id
        if known:
            history = self.store.history(user_id, self.bundle.config.history)
            mark()
            ids, tower = self.shortlist(user_id, user_row)
            mark()
            scores = self.score(user_row, ids, tower, history) if len(ids) else tower
        else:
            mark()
            ids = self.popular[:FETCH]
            ids = ids[self.store.unseen(user_id, ids)][:SHORTLIST]
            mark()
            scores = -np.arange(len(ids), dtype=np.float32)
        mark()
        if not hasattr(self.rngs, "rng"):
            self.rngs.rng = np.random.default_rng()
        picks, chances = choose(scores, k, self.explore, self.rngs.rng)
        policy = "two_stage" if known else "popular"
        response = {
            "request_id": uuid.uuid4().hex, "user_id": user_id, "model_version": self.bundle.version, "policy": policy,
            "items": [{"video_id": int(ids[i]), "score": float(scores[i]), "probability": float(c)}
                      for i, c in zip(picks, chances)],
        }
        self.log(response, len(ids))
        mark()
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = os.environ.get("STREAMRANK_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(int(os.environ.get("STREAMRANK_THREADS", "4")))
    producer = Producer({"bootstrap.servers": BROKER, "linger.ms": 50, "compression.type": "lz4"})
    service = Recommender(
        Bundle(device=device), OnlineStore(connect_redis()), QdrantClient("127.0.0.1", grpc_port=6334, prefer_grpc=True),
        producer, float(os.environ.get("STREAMRANK_EXPLORE", "0.1")),
    )
    # Warm up without logging: open connections and load GPU code before the first real request.
    service.producer = None
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda user: service.recommend(int(user), 10), service.bundle.catalogue.user_ids[:200]))
    service.producer = producer
    app.state.service, stop = service, threading.Event()

    def refresh():
        while not stop.wait(STATS_REFRESH_S):
            try:
                service.refresh_stats()
            except redis.RedisError as e:  # keep serving with the previous statistics
                print(f"could not refresh video statistics: {e}")

    threading.Thread(target=refresh, daemon=True).start()
    yield
    stop.set()
    producer.flush(10)


app = FastAPI(title="StreamRank", lifespan=lifespan)


@app.get("/recommend")
def recommend(user_id: int = Query(ge=0), k: int = Query(10, ge=1, le=50)) -> dict:
    try:
        return app.state.service.recommend(user_id, k)
    except redis.RedisError as e:
        raise HTTPException(503, "live features are unavailable") from e
    except RpcError as e:
        raise HTTPException(503, "retrieval is unavailable") from e


@app.get("/health")
def health() -> dict:
    s = app.state.service
    return {"model_version": s.bundle.version, "device": s.bundle.device, "videos": len(s.bundle.catalogue.video_ids),
            "stats_date": s.stats_date}
