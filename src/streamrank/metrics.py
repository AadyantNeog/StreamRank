"""Ranking metrics per user, with confidence intervals from resampling users."""

import numpy as np

from streamrank.data import EvalLists


def user_metrics(lists: EvalLists, scores: np.ndarray, ks: tuple[int, ...] = (5, 10), seed: int = 0) -> dict:
    """Score every user's list. Users for whom a metric is undefined get NaN.

    NDCG and AUC use long views as the relevant items, and need at least one
    relevant and one irrelevant video. Top-5 averages need more than 5 videos,
    because otherwise every ranking has the same top 5. Tied scores are ordered
    at random for the top-k metrics and count as half for AUC.
    """
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    starts = np.flatnonzero(np.r_[True, lists.user_id[1:] != lists.user_id[:-1]])
    n = np.diff(np.r_[starts, len(lists.user_id)])
    group = np.repeat(np.arange(len(starts)), n)
    y = lists.long_view.astype(float)
    pos = np.add.reduceat(y, starts)
    usable = (pos > 0) & (pos < n)

    tiebreak = np.random.default_rng(seed).random(len(scores))
    order = np.lexsort((tiebreak, -scores, group))
    rank = np.arange(len(scores)) - np.repeat(starts, n)  # 0 = top, in `order`
    discount = 1 / np.log2(rank + 2)

    out = {}
    ideal_cum = np.r_[0, np.cumsum(1 / np.log2(np.arange(n.max()) + 2))]
    for k in ks:
        dcg = np.add.reduceat(y[order] * discount * (rank < k), starts)
        ideal = ideal_cum[np.minimum(pos, k).astype(int)]
        out[f"NDCG@{k}"] = np.where(usable, dcg / np.where(ideal > 0, ideal, 1), np.nan)
    out["AUC"] = np.where(usable, _auc(group, scores, y, starts, n, pos), np.nan)

    top, long_enough = rank < 5, n > 5
    for name, values in (("click@5", lists.click), ("long view@5", y), ("watch s@5", lists.watch_s)):
        out[name] = np.where(long_enough, np.add.reduceat(values[order] * top, starts) / 5, np.nan)
    return out


def _auc(group, scores, y, starts, n, pos):
    order = np.lexsort((scores, group))
    g, s = group[order], scores[order]
    new = np.r_[True, (g[1:] != g[:-1]) | (s[1:] != s[:-1])]
    first = np.flatnonzero(new)
    size = np.diff(np.r_[first, len(s)])
    # Average 1-based rank of each tied block, relative to its user's list.
    mean_rank = np.repeat(first + (size + 1) / 2, size) - np.repeat(starts, n)
    rank_sum = np.add.reduceat(mean_rank * y[order], starts)
    pairs = pos * (n - pos)
    return (rank_sum - pos * (pos + 1) / 2) / np.where(pairs > 0, pairs, 1)


def bootstrap_mean(values: np.ndarray, reps: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Mean over users and its 95% interval, ignoring users with NaN."""
    values = values[~np.isnan(values)]
    rng = np.random.default_rng(seed)
    means = np.array([values[rng.integers(0, len(values), len(values))].mean() for _ in range(reps)])
    low, high = np.quantile(means, [0.025, 0.975])
    return values.mean(), low, high


def fit_platt(p: np.ndarray, y: np.ndarray, steps: int = 50) -> tuple[float, float]:
    """Fit y ~ sigmoid(a * logit(p) + b), which corrects probabilities without changing their order (a > 0)."""
    a, b = fit_logistic(np.stack([_logit(p), np.ones(len(p))], 1), y, np.array([1.0, 0.0]), steps)
    return float(a), float(b)


def fit_logistic(x: np.ndarray, y: np.ndarray, start: np.ndarray, steps: int = 50) -> np.ndarray:
    """Weights w for y ~ sigmoid(x @ w)."""

    def loss(w):
        z = x @ w
        return (np.logaddexp(0, z) - y * z).mean()

    w, current = start.astype(float), loss(start.astype(float))
    for _ in range(steps):
        q = _sigmoid(x @ w)
        step = np.linalg.solve(x.T @ (x * (q * (1 - q))[:, None]) + 1e-9 * np.eye(len(w)), x.T @ (y - q))
        # Newton's method overshoots when predictions start far off, so shorten any step that doesn't help.
        while (new := loss(w + step)) > current and np.abs(step).max() > 1e-10:
            step /= 2
        if new > current or current - new < 1e-12:
            break
        w, current = w + step, new
    return w


def apply_platt(p: np.ndarray, ab: tuple[float, float]) -> np.ndarray:
    return _sigmoid(ab[0] * _logit(p) + ab[1])


def calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Average gap between predicted and observed rates over equal-sized groups of similar predictions."""
    groups = np.array_split(np.argsort(p, kind="stable"), bins)
    return float(sum(len(g) * abs(p[g].mean() - y[g].mean()) for g in groups) / len(p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0, -z))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))
