"""The estimators must recover values that are known exactly."""

import numpy as np
import pytest

from streamrank.ope import ESTIMATORS, Evaluator, effective_rows, usable

USERS, VIDEOS = 300, 40


class World:
    """Users differ in taste and in which videos they can be shown. True values are computed exactly."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.reward = 1 / (1 + np.exp(-(rng.normal(-1.5, 1, (USERS, VIDEOS)) + rng.normal(0, 0.7, (USERS, 1)))))
        self.eligible = rng.random((USERS, VIDEOS)) < rng.uniform(0.5, 1, (USERS, 1))
        self.rows_per_user = rng.integers(1, 30, USERS)
        # The new policy picks evenly from each user's top 5 by a noisy score.
        score = np.where(self.eligible, self.reward + rng.normal(0, 0.1, (USERS, VIDEOS)), -np.inf)
        self.policy = np.zeros((USERS, VIDEOS))
        np.put_along_axis(self.policy, np.argsort(-score, 1)[:, :5], 0.2, axis=1)
        # The logging policy prefers some videos.
        likes = self.eligible * np.exp(rng.normal(0, 0.5, VIDEOS))
        self.logging = likes / likes.sum(1, keepdims=True)
        self.truth = np.average((self.policy * self.reward).sum(1), weights=self.rows_per_user)

    def log(self, rng):
        users = np.repeat(np.arange(USERS), self.rows_per_user)
        videos = (self.logging[users].cumsum(1) > rng.random((len(users), 1))).argmax(1)
        return users, videos, (rng.random(len(users)) < self.reward[users, videos]).astype(float)

    def estimate(self, rng, model, chances=None, reps=200):
        users, videos, reward = self.log(rng)
        chances = self.logging if chances is None else chances
        weight = self.policy[users, videos] / chances[users, videos]
        return Evaluator(users, reps).estimate(
            weight, reward, model[users, videos], (self.policy * model).sum(1)[users])


@pytest.fixture(scope="module")
def world():
    return World()


def average(world, model, chances=None, runs=150):
    rng = np.random.default_rng(1)
    results = [world.estimate(rng, model, chances, reps=2) for _ in range(runs)]
    values = {e: np.array([r[e].value for r in results]) for e in ESTIMATORS}
    return {e: (v.mean() - world.truth, v.std(), v.std() / np.sqrt(runs)) for e, v in values.items()}


def test_right_chances_and_a_wrong_model(world):
    wrong = np.full((USERS, VIDEOS), 0.2)
    bias = average(world, wrong)
    assert abs(bias["DM"][0]) > 0.1  # the model alone is badly off
    for name in ("IPS", "DR"):
        assert abs(bias[name][0]) < 4 * bias[name][2]
    assert abs(bias["SNIPS"][0]) < 0.01 and abs(bias["SNDR"][0]) < 0.01


def test_wrong_chances_and_a_right_model(world):
    even = world.eligible / world.eligible.sum(1, keepdims=True)  # ignores the logging policy's preferences
    skewed = even * np.where(np.arange(VIDEOS) % 2, 0.6, 1.4)
    bias = average(world, world.reward, skewed)
    assert abs(bias["IPS"][0]) > 0.03
    for name in ("DM", "DR"):
        assert abs(bias[name][0]) < 4 * bias[name][2] + 1e-9


def test_a_good_model_makes_dr_steadier_than_ips(world):
    spread = average(world, world.reward)
    assert spread["DR"][1] < 0.8 * spread["IPS"][1]
    assert spread["SNIPS"][1] < spread["IPS"][1]


def test_intervals_contain_the_truth_about_95_percent_of_the_time(world):
    rng = np.random.default_rng(2)
    model = np.clip(world.reward + 0.1, 0, 1)
    hits = {e: 0 for e in ("IPS", "SNIPS", "DR", "SNDR")}
    for _ in range(300):
        for name, e in world.estimate(rng, model).items():
            if name in hits:
                hits[name] += e.low <= world.truth <= e.high
    # A correct 95% interval lands outside 0.905-0.985 less than once in a thousand tries.
    for name, count in hits.items():
        assert 0.905 <= count / 300 <= 0.985, (name, count / 300)


def test_logging_policy_itself_gives_the_plain_average(world):
    users, _, reward = world.log(np.random.default_rng(3))
    one = np.ones(len(users))
    est = Evaluator(users, 50).estimate(one, reward, one * 0.3, one * 0.3)
    for name in ("IPS", "SNIPS", "DR", "SNDR"):
        assert est[name].value == pytest.approx(reward.mean())
    assert est["DM"].value == pytest.approx(0.3)
    same = est["IPS"].minus(est["SNIPS"])
    assert same.value == pytest.approx(0) and same.high - same.low == pytest.approx(0, abs=1e-6)


def test_picks_that_could_not_really_be_shown():
    """The app skips 30% of the policy's picks without telling us, as seems to happen in KuaiRand."""
    world = World(1)
    rng = np.random.default_rng(5)
    hidden = (rng.random((USERS, VIDEOS)) < 0.3) & (world.policy > 0)
    believed = world.logging
    shown = np.where(hidden, 0, believed)
    world.logging = shown / shown.sum(1, keepdims=True)
    # Compared with the true value over the picks that could be shown.
    left = np.where(hidden, 0, world.policy)
    weights = world.rows_per_user[:, None] * left
    world.truth = (weights * world.reward).sum() / weights.sum()
    bias = average(world, np.full((USERS, VIDEOS), 0.2), believed)
    assert bias["IPS"][0] < -0.02 and bias["DR"][0] < 0
    for name in ("SNIPS", "SNDR"):
        assert abs(bias[name][0]) < 0.25 * abs(bias["IPS"][0])


def test_effective_rows_and_usable():
    assert effective_rows(np.ones(100)) == pytest.approx(100)
    assert effective_rows(np.r_[np.full(10, 7.0), np.zeros(990)]) == pytest.approx(10)
    users, reward = np.arange(20_000), np.random.default_rng(0).integers(0, 2, 20_000).astype(float)
    good = np.ones(20_000)
    assert usable(Evaluator(users, 100).estimate(good, reward)["IPS"], good)
    few = np.where(users < 100, 200.0, 0.0)
    assert not usable(Evaluator(users, 100).estimate(few, reward)["IPS"], few)
