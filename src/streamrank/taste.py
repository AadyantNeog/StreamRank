"""What simulated users like: a model of real random impressions, kept apart from the ranker.

  python -m streamrank.taste    fit the model, check it on held-out impressions and save it

It is a factorisation machine: a chance of a long view built from user, video and feature effects,
plus how well a user's and a video's hidden traits match.

People have only about 42 random impressions each, too few to show their personal taste. So the
model also gets a score from a plain matrix factorisation of everything they long-viewed in normal
recommendations, before and after 22 April. How much that score counts is learned from the random
impressions.

The ranker and the two-tower model are never used here, so the simulator doesn't repeat their opinions.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from streamrank.checks import connect
from streamrank.data import EvalLists
from streamrank.metrics import calibration_error, user_metrics
from streamrank.prepare import ROOT
from streamrank.ranker import Catalogue

PATH = ROOT / "data" / "models" / "taste.pt"
WATCH_BUCKETS, WATCH_POINTS = 20, 256


class Taste(nn.Module):
    """Every user and video is described by several codes. Each code has an effect and a trait vector."""

    def __init__(self, user_sizes: list[int], video_sizes: list[int], dim: int = 16):
        super().__init__()
        self.base = nn.Parameter(torch.tensor(-2.4))
        self.habit_weight = nn.Parameter(torch.zeros(3))
        make = lambda sizes, width, std: nn.ModuleList(nn.Embedding(n, width) for n in sizes)
        self.user_effect, self.video_effect = make(user_sizes, 1, 0), make(video_sizes, 1, 0)
        self.user_trait, self.video_trait = make(user_sizes, dim, 0), make(video_sizes, dim, 0)
        for group, std in ((self.user_effect, 0.01), (self.video_effect, 0.01),
                           (self.user_trait, 0.05), (self.video_trait, 0.05)):
            for e in group:
                nn.init.normal_(e.weight, std=std)

    @staticmethod
    def add(embeddings, codes):
        return sum(e(codes[:, i]) for i, e in enumerate(embeddings))

    def parts(self, users, videos):
        """User effect, user traits, video effect, video traits."""
        return (self.add(self.user_effect, users)[:, 0], self.add(self.user_trait, users),
                self.add(self.video_effect, videos)[:, 0], self.add(self.video_trait, videos))

    def habit_effect(self, habit):
        """A smooth curve, so a very strong match can count for more or less than in proportion."""
        x = torch.stack([habit, habit.clamp(min=0) ** 2, habit.clamp(min=0) ** 0.5], -1)
        return x @ self.habit_weight

    def forward(self, users, videos, habit):
        ue, ut, ve, vt = self.parts(users, videos)
        return self.base + ue + ve + (ut * vt).sum(1) + self.habit_effect(habit)


def habits(con, c: Catalogue, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Low-rank factors of who long-viewed what in normal recommendations. Their product is the score."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = con.execute("""
        SELECT DISTINCT user_id, video_id FROM (SELECT * FROM log_standard_early UNION ALL SELECT * FROM log_standard_late)
        WHERE long_view = 1 AND duration_ms > 0 ORDER BY 1, 2""").fetchnumpy()
    u, v = np.searchsorted(c.user_ids, rows["user_id"]), np.searchsorted(c.video_ids, rows["video_id"])
    # Common users and videos count for less, so the factors describe taste more than popularity.
    size = (np.bincount(u, minlength=len(c.user_ids)) + 5.0)[u] * (np.bincount(v, minlength=len(c.video_ids)) + 20.0)[v]
    matrix = torch.sparse_coo_tensor(torch.tensor(np.stack([u, v])), torch.tensor(size**-0.5, dtype=torch.float32),
                                     (len(c.user_ids), len(c.video_ids)), check_invariants=True).to(device)
    torch.manual_seed(0)
    left, strength, right = torch.svd_lowrank(matrix, q=rank, niter=6)
    left = left * strength
    spread = float((left[:2000] @ right.T).std())
    return left / spread, right


def load(con):
    """Random main-feed impressions, and code tables for users and videos."""
    c = Catalogue(con, "cpu")
    rows = con.execute("""
        SELECT user_id, video_id, is_click, long_view, play_time_ms / 1000 AS watch_s, duration_ms / 1000 AS length_s
        FROM log_random WHERE tab = 1 AND duration_ms > 0 ORDER BY user_id, time_ms, video_id""").fetchnumpy()
    n_user_features = c.u_feat.shape[1]
    users = torch.cat([torch.arange(len(c.user_ids))[:, None], c.u_feat], 1)
    # Author is left out: most authors have a single video here, so it adds nothing to the video id.
    videos = torch.cat([torch.arange(len(c.video_ids))[:, None], c.v_feat[:, 1:], c.tags[:, :1]], 1)
    sizes = [len(c.user_ids), *c.sizes[:n_user_features]], [len(c.video_ids), *c.sizes[n_user_features + 1:], c.n_tags]
    return c, rows, users, videos, sizes


def fit(rows, users, videos, habit, sizes, keep: np.ndarray, u, v, epochs: int, dim: int, decay: float, log=None) -> Taste:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model, users, videos = Taste(*sizes, dim=dim).to(device), users.to(device), videos.to(device)
    u, v = torch.tensor(u, device=device), torch.tensor(v, device=device)
    y = torch.tensor(rows["long_view"].astype(np.float32), device=device)
    index = torch.tensor(np.flatnonzero(keep), device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for epoch in range(epochs):
        for batch in index[torch.randperm(len(index), device=device)].split(8192):
            ue, ut, ve, vt = model.parts(users[u[batch]], videos[v[batch]])
            score = (habit[0][u[batch]] * habit[1][v[batch]]).sum(1)
            loss = F.binary_cross_entropy_with_logits(
                model.base + ue + ve + (ut * vt).sum(1) + model.habit_effect(score), y[batch])
            # Pull effects and traits towards zero, so rare users and videos stay close to average.
            loss = loss + decay * (ue**2 + ve**2 + (ut**2).sum(1) + (vt**2).sum(1)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if log:
            log(epoch + 1, model)
    return model


@torch.no_grad()
def predict(model: Taste, users, videos, habit, u, v) -> np.ndarray:
    device = model.base.device
    users, videos = users.to(device), videos.to(device)
    parts = [model(users[a], videos[b], (habit[0][a] * habit[1][b]).sum(1)) for a, b in zip(torch.tensor(u, device=device).split(500_000),
                                                       torch.tensor(v, device=device).split(500_000))]
    return torch.cat(parts).double().sigmoid().cpu().numpy()


def watch_table(rows) -> tuple[np.ndarray, np.ndarray]:
    """Real watch times, by video length and by whether it was a long view.

    Returns the edges between length groups, and quantiles [length group, long view, point].
    """
    edges = np.quantile(rows["length_s"], np.linspace(0, 1, WATCH_BUCKETS + 1)[1:-1])
    group, points = np.searchsorted(edges, rows["length_s"], side="right"), (np.arange(WATCH_POINTS) + 0.5) / WATCH_POINTS
    return edges, np.array([[np.quantile(rows["watch_s"][(group == g) & (rows["long_view"] == y)], points)
                             for y in (0, 1)] for g in range(WATCH_BUCKETS)])


def quality(rows, p, test) -> str:
    y = rows["long_view"][test].astype(float)
    m = user_metrics(EvalLists(rows["user_id"][test], rows["video_id"][test], y, y, y), p, ks=(10,))
    return (f"loss {-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean():.4f}, AUC within users {np.nanmean(m['AUC']):.4f}, "
            f"calibration error {100 * calibration_error(p, y):.2f} points")


def main() -> None:
    con = connect()
    c, rows, users, videos, sizes = load(con)
    u, v = np.searchsorted(c.user_ids, rows["user_id"]), np.searchsorted(c.video_ids, rows["video_id"])
    test = np.random.default_rng(0).random(len(u)) < 0.1
    flat = np.full(test.sum(), rows["long_view"][~test].mean())
    print(f"{len(u):,} random impressions, {test.sum():,} held out\nconstant guess: {quality(rows, flat, test)}")
    best = (np.inf, None)
    for rank, dim, decay in ((32, 16, 3e-3), (128, 16, 3e-3), (512, 16, 3e-3)):
        habit = habits(con, c, rank)
        def log(epoch, model):
            nonlocal best
            p = predict(model, users, videos, habit, u[test], v[test])
            y = rows["long_view"][test]
            loss = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
            print(f"  history rank {rank}, dim {dim}, decay {decay:g}, epoch {epoch}: {quality(rows, p, test)}", flush=True)
            if loss < best[0]:
                best = (loss, (rank, dim, decay, epoch))
        fit(rows, users, videos, habit, sizes, ~test, u, v, 5, dim, decay, log)
    rank, dim, decay, epochs = best[1]
    habit = habits(con, c, rank)
    print(f"chosen: history rank {rank}, dim {dim}, decay {decay:g}, epochs {epochs}. Refitting on every row")
    model = fit(rows, users, videos, habit, sizes, np.ones(len(u), bool), u, v, epochs, dim, decay)
    edges, table = watch_table(rows)
    with torch.no_grad():
        ue, ut, _, _ = model.parts(users.to(model.base.device), videos.to(model.base.device)[:1])
        _, _, ve, vt = model.parts(users.to(model.base.device)[:1], videos.to(model.base.device))
    torch.save({"base": model.base.detach().cpu(), "user_effect": ue.cpu(), "user_trait": ut.cpu(),
                "video_effect": ve.cpu(), "video_trait": vt.cpu(), "habit_weight": model.habit_weight.detach().cpu(),
                "user_habit": habit[0].cpu(), "video_habit": habit[1].cpu(), "edges": torch.tensor(edges),
                "watch": torch.tensor(table)}, PATH)
    print(f"saved {PATH}\nspread of long-view log-odds: users {ue.std():.2f}, videos {ve.std():.2f}, "
          f"match {float((ut[:2000] @ vt.T).std()):.2f}")


if __name__ == "__main__":
    main()
