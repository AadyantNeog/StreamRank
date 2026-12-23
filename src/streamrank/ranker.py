"""Rankers that predict click, long view and watch time for a (user, video) pair.

The network is DCN-v2 (explicit feature crosses) followed by either one shared
layer or MMoE (each task mixes several expert layers its own way). `tasks` says
which outcomes it is trained on. Everything else stays the same, so rankers
trained for different goals can be compared fairly.
"""

from dataclasses import dataclass

import duckdb
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from streamrank.data import TRAIN_EVENTS, check_training_window, daily_video_stats, load_positives
from streamrank.two_tower import (
    USER_FEATURES, VIDEO_FEATURES, _id_codes, _load_features, _load_tags, _positions, _width,
)

TASKS = ("click", "long_view", "watch")
MAIN_FEED = 1  # the tab every evaluation row comes from
TIME_SPAN = 2**41  # larger than any timestamp in ms, so user * TIME_SPAN + time sorts by user, then time


@dataclass
class RankConfig:
    tasks: tuple[str, ...] = TASKS
    mmoe: bool = True
    epochs: int = 5
    batch_size: int = 4096
    lr: float = 1e-3
    weight_decay: float = 1e-5
    id_dim: int = 32
    id_dropout: float = 0.1
    dropout: float = 0.1
    cross_layers: int = 3
    experts: int = 4
    hidden: int = 128
    history: int = 20
    # Random videos added per impression, labelled as not clicked and not watched. Without them
    # the ranker never sees videos the app chose not to show, and ranks those badly (docs/M3_RESULTS.md).
    negatives: int = 1
    seed: int = 0


class CrossLayer(nn.Module):
    """x_next = x0 * (W x + b) + x, with W split into two thin matrices to save parameters."""

    def __init__(self, width: int, rank: int = 64):
        super().__init__()
        self.down, self.up = nn.Linear(width, rank, bias=False), nn.Linear(rank, width)

    def forward(self, x0, x):
        return x0 * self.up(self.down(x)) + x


class MMoE(nn.Module):
    """Shared expert layers, and one gate per task that decides how to mix them."""

    def __init__(self, width: int, hidden: int, experts: int, tasks: int):
        super().__init__()
        self.experts = nn.ModuleList(nn.Sequential(nn.Linear(width, hidden), nn.ReLU()) for _ in range(experts))
        self.gates = nn.ModuleList(nn.Linear(width, experts) for _ in range(tasks))

    def forward(self, x):
        outputs = torch.stack([expert(x) for expert in self.experts], 1)  # [B, experts, hidden]
        return [(gate(x).softmax(1)[:, :, None] * outputs).sum(1) for gate in self.gates]


class SharedLayer(nn.Module):
    def __init__(self, width: int, hidden: int, tasks: int):
        super().__init__()
        self.layer, self.tasks = nn.Sequential(nn.Linear(width, hidden), nn.ReLU()), tasks

    def forward(self, x):
        return [self.layer(x)] * self.tasks


class Network(nn.Module):
    def __init__(self, cfg: RankConfig, n_users: int, n_videos: int, sizes: list[int], n_tags: int, n_tabs: int):
        super().__init__()
        self.id_dropout = cfg.id_dropout
        self.user_emb, self.video_emb = nn.Embedding(n_users, cfg.id_dim), nn.Embedding(n_videos, cfg.id_dim)
        self.history_emb = nn.EmbeddingBag(n_videos, cfg.id_dim, mode="mean", padding_idx=0)
        self.feature_embs = nn.ModuleList(nn.Embedding(n, _width(n)) for n in sizes)
        self.tag_emb = nn.EmbeddingBag(n_tags, 16, mode="mean", padding_idx=0)
        self.tab_emb = nn.Embedding(n_tabs, 4)
        for emb in (self.user_emb, self.video_emb, self.history_emb, self.tag_emb, self.tab_emb, *self.feature_embs):
            nn.init.normal_(emb.weight, std=0.05)
        for emb in (self.history_emb, self.tag_emb):
            nn.init.zeros_(emb.weight[0])
        width = 3 * cfg.id_dim + sum(_width(n) for n in sizes) + 16 + 4 + 3
        self.cross = nn.ModuleList(CrossLayer(width) for _ in range(cfg.cross_layers))
        self.deep = nn.Sequential(
            nn.Linear(width, 2 * cfg.hidden), nn.ReLU(), nn.Dropout(cfg.dropout),
        )
        out, n_tasks = 2 * cfg.hidden, len(cfg.tasks)
        self.mix = MMoE(out, cfg.hidden, cfg.experts, n_tasks) if cfg.mmoe else SharedLayer(out, cfg.hidden, n_tasks)
        self.heads = nn.ModuleList(nn.Linear(cfg.hidden, 1) for _ in cfg.tasks)

    def forward(self, user, video, features, tags, tab, history, stats):
        if self.training:
            hide = lambda ids: ids.masked_fill(torch.rand(ids.shape, device=ids.device) < self.id_dropout, 0)
            user, video = hide(user), hide(video)
        x0 = torch.cat([
            self.user_emb(user), self.video_emb(video), self.history_emb(history),
            *(emb(features[:, i]) for i, emb in enumerate(self.feature_embs)),
            self.tag_emb(tags), self.tab_emb(tab), stats,
        ], 1)
        x = x0
        for layer in self.cross:
            x = layer(x0, x)
        return [head(h)[:, 0] for head, h in zip(self.heads, self.mix(self.deep(x)))]


class Catalogue:
    """Fixed facts about users and videos, already turned into numbers for the network."""

    def __init__(self, con: duckdb.DuckDBPyConnection, device: str):
        check_training_window(con)
        self.user_ids, u_feat, u_sizes = _load_features(con, "users", "user_id", USER_FEATURES)
        buckets = """(SELECT *, CASE WHEN video_duration > 0 THEN floor(2 * log2(video_duration / 1000)) END
                      AS duration_bucket FROM videos)"""
        self.video_ids, v_feat, v_sizes = _load_features(con, buckets, "video_id", VIDEO_FEATURES)
        tags, self.n_tags = _load_tags(con)
        seen = con.execute("SELECT DISTINCT user_id, video_id FROM log_standard_early").fetchnumpy()
        self.u_code = _id_codes(self.user_ids, seen["user_id"]).to(device)
        self.v_code = _id_codes(self.video_ids, seen["video_id"]).to(device)
        self.u_feat, self.v_feat, self.tags = u_feat.to(device), v_feat.to(device), tags.to(device)
        self.sizes = u_sizes + v_sizes

    def inputs(self, u, v, tab, history_codes, stats) -> tuple:
        """Network inputs for rows of users and videos. Training and the live service both use this."""
        features = torch.cat([self.u_feat[u], self.v_feat[v]], 1)
        return self.u_code[u], self.v_code[v], features, self.tags[v], tab, history_codes, stats


class FeatureStore:
    """Offline features: the catalogue, plus changing facts looked up as of a given moment."""

    def __init__(
        self, con: duckdb.DuckDBPyConnection, cfg: RankConfig, device: str,
        catalogue: Catalogue | None = None, events: str = TRAIN_EVENTS,
    ):
        self.device, self.cfg = device, cfg
        self.catalogue = catalogue or Catalogue(con, device)
        self.user_ids, self.video_ids = self.catalogue.user_ids, self.catalogue.video_ids
        pos = load_positives(con, events)
        self.pos_user = _positions(self.user_ids, pos.user_id)
        self.pos_key = self.pos_user * TIME_SPAN + pos.time_ms
        self.pos_video = pos.video_id
        self.pos_code = torch.cat([  # the extra 0 at the end is what index -1 picks: padding
            self.catalogue.v_code[torch.tensor(_positions(self.video_ids, pos.video_id), device=device)],
            torch.zeros(1, dtype=torch.long, device=device),
        ])
        self.dates, stats = daily_video_stats(con, self.video_ids, events)
        self.stats = torch.tensor(stats, device=device)

    def history_rows(self, user_row: np.ndarray, time_ms: np.ndarray | None) -> np.ndarray:
        """Indices of each user's latest long views strictly before `time_ms` (None = end of training), or -1."""
        time_ms = np.full(len(user_row), TIME_SPAN - 1) if time_ms is None else time_ms
        end = np.searchsorted(self.pos_key, user_row * TIME_SPAN + time_ms)
        start = np.searchsorted(self.pos_key, user_row * TIME_SPAN)
        index = end[:, None] - 1 - np.arange(self.cfg.history)[None, :]
        return np.where(index >= start[:, None], index, -1)

    def rows(self, user_ids, video_ids, time_ms=None, date=None, tab=None) -> tuple:
        """Compact description of the rows. Without time and date, use what was known when training ended."""
        u, v = _positions(self.user_ids, user_ids), _positions(self.video_ids, video_ids)
        day = np.full(len(u), len(self.dates) - 1) if date is None else np.searchsorted(self.dates, date)
        tab = np.full(len(u), MAIN_FEED) if tab is None else tab
        history = self.history_rows(u, time_ms).astype(np.int32)
        return tuple(torch.tensor(x, device=self.device) for x in (u, v, day, tab, history))

    def inputs(self, u, v, day, tab, history) -> tuple:
        return self.catalogue.inputs(u, v, tab, self.pos_code[history.long()], self.stats[day, v])


@dataclass
class Ranker:
    network: Network
    store: FeatureStore
    tasks: tuple[str, ...]
    watch_mean: float
    watch_std: float

    @torch.no_grad()
    def predict(
        self, user_ids: np.ndarray, video_ids: np.ndarray, time_ms=None, date=None, batch: int = 32768
    ) -> dict[str, np.ndarray]:
        """Click and long-view probabilities, and predicted log(1 + watch seconds).

        Without `time_ms` and `date`, features are those known at the end of the store's events.
        """
        self.network.eval()
        rows = self.store.rows(user_ids, video_ids, time_ms, date)
        parts = [self.network(*self.store.inputs(*(r[i] for r in rows)))
                 for i in torch.arange(len(user_ids), device=self.store.device).split(batch)]
        out = {}
        for task, chunks in zip(self.tasks, zip(*parts)):
            x = torch.cat(chunks)
            x = x * self.watch_std + self.watch_mean if task == "watch" else x.double().sigmoid()
            out[task] = x.cpu().numpy()
        return out


def load_impressions(con: duckdb.DuckDBPyConnection) -> dict[str, np.ndarray]:
    """Every usable training impression, including the ones people skipped."""
    check_training_window(con)
    return con.execute("""
        WITH cap AS (SELECT quantile_cont(play_time_ms, 0.99) AS c FROM log_standard_early)
        SELECT user_id, video_id, time_ms, date, tab, is_click AS click, long_view,
               ln(1 + least(play_time_ms, c) / 1000) AS watch
        FROM log_standard_early, cap WHERE duration_ms > 0 ORDER BY time_ms, user_id, video_id""").fetchnumpy()


def train_ranker(con: duckdb.DuckDBPyConnection, cfg: RankConfig = RankConfig(), on_epoch=None) -> Ranker:
    """Train one ranker. `on_epoch(epoch, ranker, mean_loss)` is called after each pass over the data."""
    if not cfg.tasks or set(cfg.tasks) - set(TASKS):
        raise ValueError(f"tasks must come from {TASKS}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed)
    store = FeatureStore(con, cfg, device)
    data = load_impressions(con)
    rows = store.rows(data["user_id"], data["video_id"], data["time_ms"], data["date"], data["tab"])
    mean, std = float(data["watch"].mean()), float(data["watch"].std()) or 1.0
    labels = torch.tensor(np.stack([
        (data[t] - mean) / std if t == "watch" else data[t] for t in cfg.tasks
    ], 1).astype(np.float32), device=device)

    nothing = torch.tensor([[-mean / std if t == "watch" else 0.0 for t in cfg.tasks]], device=device)

    network = Network(
        cfg, int(store.catalogue.u_code.max()) + 1, int(store.catalogue.v_code.max()) + 1,
        store.catalogue.sizes, store.catalogue.n_tags,
        n_tabs=max(int(data["tab"].max()), MAIN_FEED) + 1,
    ).to(device)
    ranker = Ranker(network, store, cfg.tasks, mean, std)
    optimizer = torch.optim.AdamW(network.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    for epoch in range(cfg.epochs):
        network.train()
        total, batches = 0.0, torch.randperm(len(labels), device=device).split(cfg.batch_size)
        for batch in batches:
            u, v, day, tab, history = (r[batch] for r in rows)
            target = labels[batch]
            if cfg.negatives:  # same user and moment, but a video picked at random
                extra = torch.randint(len(store.video_ids), (cfg.negatives * len(batch),), device=device)
                u, day, tab, history = (torch.cat([x] * (1 + cfg.negatives)) for x in (u, day, tab, history))
                v = torch.cat([v, extra])
                target = torch.cat([target, nothing.expand(len(extra), -1)])
            outputs = network(*store.inputs(u, v, day, tab, history))
            losses = [
                F.mse_loss(out, y) if task == "watch" else F.binary_cross_entropy_with_logits(out, y)
                for task, out, y in zip(cfg.tasks, outputs, target.unbind(1))
            ]
            loss = sum(losses) / len(losses)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.detach()
        if on_epoch:
            on_epoch(epoch + 1, ranker, float(total) / len(batches))
    return ranker


def blend(predictions: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """One score per row: weighted log-odds for click and long view, plus weighted log watch time."""
    score = 0.0
    for task, weight in weights.items():
        x = predictions[task]
        if task != "watch":
            x = np.clip(x, 1e-9, 1 - 1e-9)
            x = np.log(x / (1 - x))
        score = score + weight * x
    return score
