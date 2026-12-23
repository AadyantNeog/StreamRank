"""Off-policy evaluation: estimate how a new policy would do, using logs from another one.

For each logged row we know the reward, and the weight = (chance the new policy picks this video)
/ (chance the logging policy picked it).

  IPS    average of weight * reward. Right on average if the logged chances are right, but noisy.
  SNIPS  the same, divided by the average weight. Slightly biased, usually steadier.
  DM     "direct method": average reward a model predicts for the new policy. Steady, but as wrong
         as the model is.
  DR     "doubly robust": DM plus a weighted correction for the model's errors on logged rows.
         Right on average if either the chances or the model are right.
  SNDR   DR with the correction divided by the average weight.

The average weight should be 1. If it is lower, the logging policy could not show some of the
new policy's picks, although we thought it could. IPS then counts those picks as earning nothing,
which makes it a lower bound. SNIPS and SNDR assume they would earn as much as the other picks.
"""

from dataclasses import dataclass

import numpy as np

ESTIMATORS = ("IPS", "SNIPS", "DM", "DR", "SNDR")

# Written before any result on real data: an estimate is called usable only if both hold.
MIN_EFFECTIVE_ROWS = 500
MAX_RELATIVE_HALF_WIDTH = 0.10


@dataclass
class Estimate:
    value: float
    low: float
    high: float
    draws: np.ndarray  # resampled values, kept so that two policies can be compared on the same resamples

    def minus(self, other: "Estimate") -> "Estimate":
        return _estimate(self.value - other.value, self.draws - other.draws)

    def plus(self, other: "Estimate") -> "Estimate":
        return _estimate(self.value + other.value, self.draws + other.draws)


def _estimate(value: float, draws: np.ndarray) -> Estimate:
    return Estimate(float(value), *(float(q) for q in np.quantile(draws, [0.025, 0.975])), draws)


class Evaluator:
    """Estimates for one set of logged rows, with 95% intervals from resampling whole users."""

    def __init__(self, user_ids: np.ndarray, reps: int = 1000, seed: int = 0):
        _, self.group = np.unique(user_ids, return_inverse=True)
        self.users, self.rows = int(self.group.max()) + 1, len(user_ids)
        rng = np.random.default_rng(seed)
        # How many times each user is drawn in each resample.
        self.times = np.stack([
            np.bincount(rng.integers(0, self.users, self.users), minlength=self.users) for _ in range(reps)
        ]).astype(np.float32)

    def ratio(self, top: np.ndarray, bottom: np.ndarray) -> Estimate:
        """Sum of `top` over sum of `bottom`."""
        a, b = (np.bincount(self.group, x, self.users) for x in (top, bottom))
        with np.errstate(divide="ignore", invalid="ignore"):
            draws = (self.times @ a) / (self.times @ b)
            return _estimate(a.sum() / b.sum(), np.nan_to_num(draws))

    def estimate(
        self, weight: np.ndarray, reward: np.ndarray, predicted: np.ndarray | None = None,
        policy_predicted: np.ndarray | None = None,
    ) -> dict[str, Estimate]:
        """`predicted` is the model's reward for the logged video, and `policy_predicted` its average
        reward over the videos the new policy would pick for that row."""
        one = np.ones(self.rows)
        out = {"IPS": self.ratio(weight * reward, one), "SNIPS": self.ratio(weight * reward, weight)}
        if predicted is not None:
            out["DM"] = self.ratio(policy_predicted, one)
            out["DR"] = self.ratio(policy_predicted + weight * (reward - predicted), one)
            out["SNDR"] = out["DM"].plus(self.ratio(weight * (reward - predicted), weight))
        return out


def effective_rows(weight: np.ndarray) -> float:
    """How many equally weighted rows would be as informative as these."""
    return float(weight.sum() ** 2 / max((weight**2).sum(), 1e-12))


def usable(estimate: Estimate, weight: np.ndarray) -> bool:
    half_width = (estimate.high - estimate.low) / 2
    return effective_rows(weight) >= MIN_EFFECTIVE_ROWS and half_width <= MAX_RELATIVE_HALF_WIDTH * abs(estimate.value)
