"""A two-tower retrieval model trained with in-batch negatives.

Training needs PyTorch. The result is a `VectorModel`: one vector per user and
per video, which scores pairs and finds the best videos by exact search.
"""

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from streamrank.data import daily_video_stats, load_positives, past_rows

# Left out on purpose: upload date (every test age is unseen in training) and
# user_active_degree (it may summarise activity from the test period).
USER_FEATURES = [
    "follow_user_num_range", "fans_user_num_range", "friend_user_num_range", "register_days_range",
    "is_live_streamer", "is_video_author", *(f"onehot_feat{i}" for i in range(18)),
]
VIDEO_FEATURES = ["author_id", "video_type", "upload_type", "music_type", "duration_bucket"]
MAX_TAGS = 3


@dataclass
class Config:
    dim: int = 64
    hidden: int = 128
    epochs: int = 5
    batch_size: int = 2048
    lr: float = 1e-3
    weight_decay: float = 1e-5
    temperature: float = 0.1
    id_dropout: float = 0.1  # share of ids hidden in training, so "unknown" is learned too
    seed: int = 0
    logq: bool = True  # correct for popular videos appearing more often as wrong answers
    # Options that made no measurable difference in M2 (docs/M2_RESULTS.md), so off by default.
    video_bias: bool = False  # let a video score higher for everyone
    history: int = 0  # number of recent long views given to the user tower
    video_stats: bool = False  # past performance given to the video tower


@dataclass
class VectorModel:
    user_ids: np.ndarray  # sorted
    user_vecs: np.ndarray
    video_ids: np.ndarray  # sorted
    video_vecs: np.ndarray

    def score(self, user_ids: np.ndarray, video_ids: np.ndarray) -> np.ndarray:
        u = self.user_vecs[_positions(self.user_ids, user_ids)]
        v = self.video_vecs[_positions(self.video_ids, video_ids)]
        return (u * v).sum(1)

    def recommend(self, user_id: int, k: int = 10, exclude=()) -> list[int]:
        """The k best videos for one user, by exact search over all videos."""
        scores = self.video_vecs @ self.user_vecs[_positions(self.user_ids, np.array([user_id]))[0]]
        scores[np.isin(self.video_ids, np.asarray(list(exclude), dtype=np.int64))] = -np.inf
        top = np.argsort(-scores, kind="stable")[:k]
        return self.video_ids[top[np.isfinite(scores[top])]].tolist()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **self.__dict__)

    @classmethod
    def load(cls, path: Path) -> "VectorModel":
        with np.load(path) as f:
            return cls(**f)


def _positions(sorted_ids: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    pos = np.minimum(np.searchsorted(sorted_ids, wanted), len(sorted_ids) - 1)
    if (sorted_ids[pos] != wanted).any():
        raise KeyError("unknown user or video id")
    return pos


class Tower(nn.Module):
    """Embeds an id, categorical features and optional extras, then mixes them.

    Returns a unit vector and one extra number, used as the bias for videos.
    """

    def __init__(
        self, n_ids: int, sizes: list[int], cfg: Config, n_tags: int = 0, n_history: int = 0, n_numeric: int = 0
    ):
        super().__init__()
        self.id_dropout = cfg.id_dropout
        self.id_emb = nn.Embedding(n_ids, cfg.dim)
        self.feature_embs = nn.ModuleList(nn.Embedding(n, _width(n)) for n in sizes)
        self.tag_emb = nn.EmbeddingBag(n_tags, 16, mode="mean", padding_idx=0) if n_tags else None
        self.history_emb = nn.EmbeddingBag(n_history, cfg.dim, mode="mean", padding_idx=0) if n_history else None
        for emb in (self.id_emb, *self.feature_embs):
            nn.init.normal_(emb.weight, std=0.05)
        if self.history_emb is not None:
            nn.init.normal_(self.history_emb.weight, std=0.05)
            nn.init.zeros_(self.history_emb.weight[0])
        width = cfg.dim + sum(_width(n) for n in sizes) + (16 if n_tags else 0) + (cfg.dim if n_history else 0)
        self.mlp = nn.Sequential(
            nn.Linear(width + n_numeric, cfg.hidden), nn.ReLU(), nn.Linear(cfg.hidden, cfg.dim + 1)
        )

    def forward(self, ids, features, tags=None, history=None, numeric=None):
        if self.training:
            ids = ids.masked_fill(torch.rand(ids.shape, device=ids.device) < self.id_dropout, 0)
        parts = [self.id_emb(ids)] + [emb(features[:, i]) for i, emb in enumerate(self.feature_embs)]
        if self.tag_emb is not None:
            parts.append(self.tag_emb(tags))
        if self.history_emb is not None:
            parts.append(self.history_emb(history))
        if numeric is not None:
            parts.append(numeric)
        out = self.mlp(torch.cat(parts, 1))
        return F.normalize(out[:, :-1], dim=1), out[:, -1]


def _width(n_values: int) -> int:
    return min(16, 2 + int(n_values**0.5))


def in_batch_loss(logits: torch.Tensor, video: torch.Tensor, log_q: torch.Tensor | None = None) -> torch.Tensor:
    """Each user's own video should beat the other videos in the batch.

    `logits[i, j]` scores user i with the video of row j. `log_q` is the log
    chance of drawing each video into a batch; subtracting it stops popular
    videos from being pushed down just for turning up often. Other rows with the
    same video are masked: they are not wrong answers.
    """
    if log_q is not None:
        logits = logits - log_q[None, :]
    same = video[:, None] == video[None, :]
    same.fill_diagonal_(False)
    return F.cross_entropy(logits.masked_fill(same, -torch.inf), torch.arange(len(logits), device=logits.device))


def _load_features(con, source: str, key: str, names: list[str]) -> tuple[np.ndarray, torch.Tensor, list[int]]:
    """Ids in order, and each feature as whole numbers from 0, with missing as its own value."""
    codes = ", ".join(f"dense_rank() OVER (ORDER BY {n} NULLS FIRST) - 1 AS {n}" for n in names)
    rows = con.execute(f"SELECT {key}, {codes} FROM {source} ORDER BY {key}").fetchnumpy()
    values = np.stack([rows[n] for n in names], 1)
    return rows[key], torch.tensor(values), (values.max(0) + 1).tolist()


def _load_tags(con) -> tuple[torch.Tensor, int]:
    """Up to MAX_TAGS tag codes per video in id order, padded with 0, and the number of codes."""
    rows = con.execute("""
        SELECT dense_rank() OVER (ORDER BY coalesce(tag, '')) - 1 AS combo FROM videos ORDER BY video_id""")
    combo = rows.fetchnumpy()["combo"]
    names = con.execute("SELECT DISTINCT coalesce(tag, '') AS tag FROM videos ORDER BY tag").fetchall()
    split = [[t for t in name.split(",") if t][:MAX_TAGS] for (name,) in names]
    code = {t: i + 1 for i, t in enumerate(sorted({t for tags in split for t in tags}))}
    table = torch.tensor([[code[t] for t in ts] + [0] * (MAX_TAGS - len(ts)) for ts in split])
    return table[torch.tensor(combo)], len(code) + 1


def _id_codes(all_ids: np.ndarray, trained: np.ndarray) -> torch.Tensor:
    """1, 2, ... for ids with training examples, and 0 ("unknown") for the rest."""
    known = np.isin(all_ids, trained)
    return torch.tensor(np.where(known, np.cumsum(known), 0))


def train(con: duckdb.DuckDBPyConnection, cfg: Config = Config(), log=lambda message: None) -> VectorModel:
    user_ids, u_feat, u_sizes = _load_features(con, "users", "user_id", USER_FEATURES)
    buckets = """(SELECT *, CASE WHEN video_duration > 0 THEN floor(2 * log2(video_duration / 1000)) END
                  AS duration_bucket FROM videos)"""
    video_ids, v_feat, v_sizes = _load_features(con, buckets, "video_id", VIDEO_FEATURES)
    tags, n_tags = _load_tags(con)

    pos = load_positives(con)
    pos_user, pos_video = pos.user_id, pos.video_id
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed)
    u_id = _id_codes(user_ids, pos_user).to(device)
    v_id = _id_codes(video_ids, pos_video).to(device)
    u_feat, v_feat, tags = u_feat.to(device), v_feat.to(device), tags.to(device)

    rows_u = torch.tensor(_positions(user_ids, pos_user), device=device)
    rows_v = torch.tensor(_positions(video_ids, pos_video), device=device)
    log_q = torch.log(torch.bincount(rows_v, minlength=len(video_ids)) / len(rows_v)) if cfg.logq else None

    history = final_history = stats = day = None
    if cfg.history:
        codes = torch.cat([v_id[rows_v], torch.zeros(1, dtype=torch.long, device=device)])  # index -1 -> padding
        history = codes[torch.tensor(past_rows(pos_user, pos.time_ms, cfg.history), device=device)]
        final_history = codes[torch.tensor(_latest_rows(user_ids, pos_user, cfg.history), device=device)]
    if cfg.video_stats:
        dates, values = daily_video_stats(con, video_ids)
        stats = torch.tensor(values, device=device)
        day = torch.tensor(np.searchsorted(dates, pos.date), device=device)

    n_videos = int(v_id.max()) + 1
    user_tower = Tower(int(u_id.max()) + 1, u_sizes, cfg, n_history=n_videos if cfg.history else 0).to(device)
    video_tower = Tower(
        n_videos, v_sizes, cfg, n_tags=n_tags, n_numeric=3 if cfg.video_stats else 0
    ).to(device)
    params = [*user_tower.parameters(), *video_tower.parameters()]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    for epoch in range(cfg.epochs):
        total, batches = 0.0, torch.randperm(len(rows_u), device=device).split(cfg.batch_size)
        for batch in batches:
            iu, iv = rows_u[batch], rows_v[batch]
            u, _ = user_tower(u_id[iu], u_feat[iu], history=None if history is None else history[batch])
            v, bias = video_tower(
                v_id[iv], v_feat[iv], tags[iv], numeric=None if stats is None else stats[day[batch], iv]
            )
            logits = u @ v.T / cfg.temperature + (bias if cfg.video_bias else 0)
            loss = in_batch_loss(logits, iv, None if log_q is None else log_q[iv])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.detach()
        log(f"epoch {epoch + 1}: loss {float(total) / len(batches):.3f}")

    user_tower.eval(), video_tower.eval()
    with torch.no_grad():
        u, _ = user_tower(u_id, u_feat, history=final_history)
        parts = [
            video_tower(v_id[rows], v_feat[rows], tags[rows], numeric=None if stats is None else stats[-1][rows])
            for rows in torch.arange(len(video_ids), device=device).split(200_000)
        ]
        v, bias = (torch.cat(p) for p in zip(*parts))
        u = u / cfg.temperature
        if cfg.video_bias:  # one more dimension, so a plain dot product includes the bias
            u, v = torch.cat([u, torch.ones_like(u[:, :1])], 1), torch.cat([v, bias[:, None]], 1)
        return VectorModel(user_ids, u.cpu().numpy(), video_ids, v.cpu().numpy())


def _latest_rows(user_ids: np.ndarray, sorted_users: np.ndarray, length: int) -> np.ndarray:
    """For each user, the indices of their last `length` rows, or -1."""
    start, end = np.searchsorted(sorted_users, user_ids), np.searchsorted(sorted_users, user_ids, side="right")
    index = end[:, None] - 1 - np.arange(length)[None, :]
    return np.where(index >= start[:, None], index, -1)
