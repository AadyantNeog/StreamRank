"""A bandit that learns from its own recommendations, and MMR for more varied lists.

The learner predicts reward as: a weighted sum of features (the M3 models' outputs, popularity,
length) + an offset per video + an offset per user. It keeps track of how unsure it is about the
weights and offsets. The policies differ only in how they use that:

  greedy     always show what looks best
  epsilon    like greedy, but swap a slot for a random shortlisted video some of the time
  thompson   draw plausible weights and offsets, and show what looks best under that draw, so
             videos the learner is unsure about sometimes get a chance

Epsilon and Thompson explore within the same shortlist: the 500 videos that look best, as in the
live API.
"""

import torch

SHORTLIST = 500
MMR_CANDIDATES = 100


class Learner:
    """Bayesian linear regression with random offsets for videos and users, refitted on all data so far."""

    def __init__(self, features: torch.Tensor):
        self.features = features  # [user, video, feature]
        users, videos, d = features.shape
        self.device = features.device
        self.weight, self.weight_cov = torch.zeros(d, device=self.device), torch.eye(d, device=self.device)
        self.offset, self.offset_var = torch.zeros(videos, device=self.device), torch.full((videos,), 0.05**2, device=self.device)
        self.user_offset = torch.zeros(users, device=self.device)
        self.noise, self.spread, self.user_spread = 0.09, 0.05**2, 0.05**2  # variances, re-estimated from data
        self.data = [torch.zeros(0, dtype=torch.long, device=self.device)] * 2 + [torch.zeros(0, device=self.device)]

    def update(self, users: torch.Tensor, videos: torch.Tensor, rewards: torch.Tensor, sweeps: int = 3) -> None:
        self.data = [torch.cat([old, new]) for old, new in zip(self.data, (users, videos, rewards))]
        u, v, y = self.data
        x = self.features[u, v]
        gram, d = x.T @ x, x.shape[1]
        for _ in range(sweeps):
            self.weight_cov = torch.linalg.inv(gram / self.noise + torch.eye(d, device=self.device))
            self.weight = self.weight_cov @ (x.T @ (y - self.offset[v] - self.user_offset[u])) / self.noise
            rest = y - x @ self.weight
            self.offset, self.offset_var, self.spread = self._offsets(rest - self.user_offset[u], v, len(self.offset), self.spread)
            self.user_offset, _, self.user_spread = self._offsets(rest - self.offset[v], u, len(self.user_offset), self.user_spread)
            self.noise = float(((rest - self.offset[v] - self.user_offset[u]) ** 2).mean()) + 1e-4

    def _offsets(self, rest, group, size, spread):
        """Each group's average error, pulled towards zero when there is little data."""
        n = torch.zeros(size, device=self.device).index_add_(0, group, torch.ones_like(rest))
        total = torch.zeros(size, device=self.device).index_add_(0, group, rest)
        var = 1 / (1 / spread + n / self.noise)
        mean = var * total / self.noise
        known = n > 0
        return mean, var, float((mean[known] ** 2 + var[known]).mean()) + 1e-6

    def expected(self) -> torch.Tensor:
        """Predicted reward for every user and video. User offsets are left out: they don't change an order."""
        return self.features @ self.weight + self.offset

    def sampled(self, generator: torch.Generator) -> torch.Tensor:
        """The same, with a separate plausible draw of weights and offsets for every user."""
        users, videos, d = self.features.shape
        draw = lambda *shape: torch.randn(*shape, device=self.device, generator=generator)
        weights = self.weight + draw(users, d) @ torch.linalg.cholesky(self.weight_cov).T
        return torch.einsum("uvd,ud->uv", self.features, weights) + self.offset + draw(users, videos) * self.offset_var.sqrt()


def explore(scores: torch.Tensor, k: int, epsilon: float, generator: torch.Generator) -> torch.Tensor:
    """The best k videos, with each slot swapped with chance `epsilon` for a random one from the shortlist."""
    order = scores.topk(SHORTLIST, 1).indices
    best, rest = order[:, :k], order[:, k:]
    draw = lambda *shape: torch.rand(*shape, device=scores.device, generator=generator)
    others = rest.gather(1, draw(*rest.shape).topk(k, 1).indices)
    return torch.where(draw(*best.shape) < epsilon, others, best)


def mmr(scores: torch.Tensor, vectors: torch.Tensor, k: int, relevance: float) -> torch.Tensor:
    """Maximal marginal relevance: pick videos one by one, trading score against similarity to those chosen.

    `relevance` 1 keeps the plain ranking. `vectors` are unit vectors, one per video. Scores are
    put on a common scale among each user's best candidates first.
    """
    values, order = scores.topk(MMR_CANDIDATES, 1)
    values = (values - values.mean(1, keepdim=True)) / values.std(1, keepdim=True).clamp_min(1e-9)
    candidates = vectors[order]  # [user, candidate, dim]
    closest = torch.full_like(values, -1.0)
    taken = torch.zeros_like(values, dtype=torch.bool)
    picks = []
    for step in range(k):
        # The first pick has nothing to be similar to.
        total = values if step == 0 else relevance * values - (1 - relevance) * closest
        pick = total.masked_fill(taken, -torch.inf).argmax(1)
        picks.append(pick)
        taken[torch.arange(len(pick), device=pick.device), pick] = True
        chosen = candidates[torch.arange(len(pick), device=pick.device), pick]
        closest = torch.maximum(closest, (candidates @ chosen[:, :, None])[:, :, 0])
    return order.gather(1, torch.stack(picks, 1))
