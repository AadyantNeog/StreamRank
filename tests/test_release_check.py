import numpy as np
import pytest

from streamrank.data import EvalLists
from streamrank.release_check import check_meaning, check_quality, check_speed


@pytest.fixture(scope="module")
def world():
    """1,500 users with 12 videos each. `good` scores predict long views, `noise` does not."""
    rng = np.random.default_rng(0)
    n = 1500 * 12
    taste = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(1 - 1.5 * taste))).astype(int)
    lists = EvalLists(np.repeat(np.arange(1500), 12), np.arange(n), y, y, 20.0 * y)
    return lists, taste, rng.normal(size=n), rng


def failed(checks):
    return [c["name"] for c in checks if not c["passed"]]


def test_an_equally_good_model_passes(world):
    lists, taste, noise, rng = world
    assert failed(check_quality(lists, taste + 0.05 * rng.normal(size=len(taste)), taste, noise)) == []
    assert failed(check_quality(lists, taste, None, noise)) == []  # the first model has nothing to compare with


def test_a_worse_model_fails(world):
    lists, taste, noise, _ = world
    names = failed(check_quality(lists, taste + 1.5 * noise, taste, noise))
    assert "quality: NDCG@10" in names and "quality: long view@5" in names
    assert "better than popularity" in failed(check_quality(lists, noise, None, taste))


def test_losing_watch_time_alone_is_enough_to_fail(world):
    """Videos come in twins: equally likely to be a long view, one short and one long (the M5 problem)."""
    lists, taste, noise, _ = world
    taste, y = np.repeat(taste[::2], 2), np.repeat(lists.long_view[::2], 2)
    short = np.arange(len(taste)) % 2 == 0
    lists = EvalLists(lists.user_id, lists.video_id, y, y, y * np.where(short, 5.0, 60.0))
    names = failed(check_quality(lists, taste + 1e-6 * short, taste + 1e-6 * ~short, noise))
    assert names == ["quality: watch s@5"]


def test_one_bad_number_fails(world):
    lists, taste, noise, _ = world
    broken = taste.copy()
    broken[77] = np.nan
    assert failed(check_quality(lists, broken, taste, noise)) == ["numbers", "quality"]


def test_speed_limits():
    fast = np.full(100, 8.0)
    assert check_speed(fast, fast)["passed"] and check_speed(fast, None)["passed"]
    assert not check_speed(np.full(100, 13.0), fast)["passed"]  # under 30ms, but much slower than the live model
    assert not check_speed(np.full(100, 40.0), np.full(100, 39.0))["passed"]


def test_swapped_outputs_fail_the_meaning_check():
    rng = np.random.default_rng(0)
    p = {"click": rng.uniform(0.05, 0.6, 20_000), "long_view": rng.uniform(0, 0.2, 20_000)}
    click, long_view = ((rng.random(20_000) < p[t]).astype(int) for t in ("click", "long_view"))
    lists, same = EvalLists(np.arange(20_000), np.arange(20_000), click, long_view, click), (1.0, 0.0)
    platt = {"click": same, "long_view": same}
    assert failed(check_meaning(lists, p, platt)) == []
    swapped = {"click": p["long_view"], "long_view": p["click"]}
    assert failed(check_meaning(lists, swapped, platt)) == ["meaning: click", "meaning: long_view"]
    broken = p | {"click": np.where(np.arange(20_000) == 5, np.nan, p["click"])}
    assert failed(check_meaning(lists, broken, platt)) == ["meaning: click"]
