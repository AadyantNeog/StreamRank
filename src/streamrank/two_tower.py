"""A basic two-tower retrieval model trained with in-batch negatives.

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

from streamrank.data import load_positives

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
    """Embeds an id, categorical features and optional tags, then mixes them."""

    def __init__(self, n_ids: int, sizes: list[int], cfg: Config, n_tags: int = 0):
        super().__init__()
        self.id_dropout = cfg.id_dropout
        self.id_emb = nn.Embedding(n_ids, cfg.dim)
        self.feature_embs = nn.ModuleList(nn.Embedding(n, _width(n)) for n in sizes)
        self.tag_emb = nn.EmbeddingBag(n_tags, 16, mode="mean", padding_idx=0) if n_tags else None
        for emb in (self.id_emb, *self.feature_embs):
            nn.init.normal_(emb.weight, std=0.05)
        width = cfg.dim + sum(_width(n) for n in sizes) + (16 if n_tags else 0)
        self.mlp = nn.Sequential(nn.Linear(width, cfg.hidden), nn.ReLU(), nn.Linear(cfg.hidden, cfg.dim))

    def forward(self, ids, features, tags=None):
        if self.training:
            ids = ids.masked_fill(torch.rand(ids.shape, device=ids.device) < self.id_dropout, 0)
        parts = [self.id_emb(ids)] + [emb(features[:, i]) for i, emb in enumerate(self.feature_embs)]
        if self.tag_emb is not None:
            parts.append(self.tag_emb(tags))
        return F.normalize(self.mlp(torch.cat(parts, 1)), dim=1)


def _width(n_values: int) -> int:
    return min(16, 2 + int(n_values**0.5))


def in_batch_loss(u: torch.Tensor, v: torch.Tensor, video: torch.Tensor, temperature: float) -> torch.Tensor:
    """Each user's own video should beat the other videos in the batch.

    Other rows with the same video are masked: they are not wrong answers.
    """
    logits = u @ v.T / temperature
    same = video[:, None] == video[None, :]
    same.fill_diagonal_(False)
    return F.cross_entropy(logits.masked_fill(same, -torch.inf), torch.arange(len(u), device=u.device))


def _encode(columns: dict, names: list[str]) -> tuple[torch.Tensor, list[int]]:
    """Turn each column into whole numbers starting at 0, with missing as its own value."""
    codes, sizes = [], []
    for name in names:
        values, code = np.unique(np.array([str(x) for x in columns[name]]), return_inverse=True)
        codes.append(code)
        sizes.append(len(values))
    return torch.tensor(np.stack(codes, 1)), sizes


def _id_codes(all_ids: np.ndarray, trained: np.ndarray) -> torch.Tensor:
    """1, 2, ... for ids with training examples, and 0 ("unknown") for the rest."""
    known = np.isin(all_ids, trained)
    return torch.tensor(np.where(known, np.cumsum(known), 0))


def train(con: duckdb.DuckDBPyConnection, cfg: Config = Config(), log=lambda message: None) -> VectorModel:
    users = con.execute(f"SELECT user_id, {', '.join(USER_FEATURES)} FROM users ORDER BY user_id").fetchall()
    users = dict(zip(["user_id", *USER_FEATURES], map(list, zip(*users))))
    videos = con.execute("""
        SELECT video_id, author_id, video_type, upload_type, music_type,
               floor(2 * log2(video_duration / 1000)) AS duration_bucket, coalesce(tag, '') AS tag
        FROM videos ORDER BY video_id""").fetchall()
    videos = dict(zip(["video_id", *VIDEO_FEATURES, "tag"], map(list, zip(*videos))))
    user_ids, video_ids = np.array(users["user_id"]), np.array(videos["video_id"])

    split = [[t for t in tag.split(",") if t][:MAX_TAGS] for tag in videos["tag"]]
    tag_code = {t: i + 1 for i, t in enumerate(sorted({t for tags in split for t in tags}))}
    tags = torch.tensor([[tag_code[t] for t in ts] + [0] * (MAX_TAGS - len(ts)) for ts in split])

    pos_user, pos_video = load_positives(con)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed)
    u_id = _id_codes(user_ids, pos_user).to(device)
    v_id = _id_codes(video_ids, pos_video).to(device)
    (u_feat, u_sizes), (v_feat, v_sizes) = _encode(users, USER_FEATURES), _encode(videos, VIDEO_FEATURES)
    u_feat, v_feat, tags = u_feat.to(device), v_feat.to(device), tags.to(device)
    user_tower = Tower(int(u_id.max()) + 1, u_sizes, cfg).to(device)
    video_tower = Tower(int(v_id.max()) + 1, v_sizes, cfg, n_tags=len(tag_code) + 1).to(device)
    params = [*user_tower.parameters(), *video_tower.parameters()]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    rows_u = torch.tensor(_positions(user_ids, pos_user), device=device)
    rows_v = torch.tensor(_positions(video_ids, pos_video), device=device)
    for epoch in range(cfg.epochs):
        total, batches = 0.0, torch.randperm(len(rows_u), device=device).split(cfg.batch_size)
        for batch in batches:
            iu, iv = rows_u[batch], rows_v[batch]
            loss = in_batch_loss(
                user_tower(u_id[iu], u_feat[iu]), video_tower(v_id[iv], v_feat[iv], tags[iv]), iv, cfg.temperature
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.detach()
        log(f"epoch {epoch + 1}: loss {float(total) / len(batches):.3f}")

    user_tower.eval(), video_tower.eval()
    with torch.no_grad():
        return VectorModel(
            user_ids, user_tower(u_id, u_feat).cpu().numpy(),
            video_ids, video_tower(v_id, v_feat, tags).cpu().numpy(),
        )
