import numpy as np
import pytest

from streamrank.data import EvalLists
from streamrank.metrics import bootstrap_mean, user_metrics


def lists(users, labels, watch=None):
    n = len(users)
    return EvalLists(
        np.array(users), np.arange(n), np.array(labels), np.array(labels),
        np.array(watch if watch is not None else np.zeros(n), dtype=float),
    )


def test_hand_computed_values():
    data = lists([1, 1, 1, 2, 2], [1, 0, 1, 0, 1])
    m = user_metrics(data, np.array([3.0, 2.0, 1.0, 5.0, 4.0]), ks=(1, 5))
    ideal = 1 + 1 / np.log2(3)
    assert m["NDCG@5"] == pytest.approx([(1 + 0.5) / ideal, 1 / np.log2(3)])
    assert m["NDCG@1"] == pytest.approx([1, 0])
    assert m["AUC"] == pytest.approx([0.5, 0])


def test_matches_brute_force_auc_with_ties():
    rng = np.random.default_rng(1)
    users = np.sort(rng.integers(0, 30, 600))
    y, s = rng.integers(0, 2, 600), rng.integers(0, 5, 600).astype(float)
    got = user_metrics(lists(users, y), s)["AUC"]
    for i, u in enumerate(np.unique(users)):
        p, q = s[(users == u) & (y == 1)], s[(users == u) & (y == 0)]
        want = ((p[:, None] > q) + 0.5 * (p[:, None] == q)).mean() if len(p) and len(q) else np.nan
        assert got[i] == pytest.approx(want, nan_ok=True)


def test_users_without_a_usable_list_are_nan():
    m = user_metrics(lists([1, 1, 2, 2, 3, 3], [0, 0, 1, 1, 0, 1]), np.arange(6.0))
    for name in ("NDCG@5", "AUC"):
        assert np.isnan(m[name]).tolist() == [True, True, False]
    assert np.isnan(m["watch s@5"]).all()  # nobody has more than 5 videos


def test_top5_averages():
    m = user_metrics(lists([1] * 6, [1, 0, 0, 0, 0, 0], [60, 1, 1, 1, 1, 1]), np.array([0.0, 5, 4, 3, 2, 1]))
    assert m["watch s@5"] == pytest.approx([1])
    assert m["long view@5"] == pytest.approx([0])


def test_ties_are_not_broken_by_row_order():
    # A constant score must behave like random, even with positives listed first.
    users = np.repeat(np.arange(2000), 10)
    y = np.tile([1] + [0] * 9, 2000)
    m = user_metrics(lists(users, y), np.zeros(20000), ks=(1,))
    assert m["AUC"] == pytest.approx(np.full(2000, 0.5))
    assert m["NDCG@1"].mean() == pytest.approx(0.1, abs=0.03)


def test_rejects_missing_scores():
    with pytest.raises(ValueError):
        user_metrics(lists([1, 1], [0, 1]), np.array([np.nan, 1.0]))


def test_bootstrap_interval_is_close_to_theory():
    values = np.r_[np.random.default_rng(0).normal(2, 1, 4000), np.nan]
    mean, low, high = bootstrap_mean(values)
    assert low < mean < high
    assert high - low == pytest.approx(2 * 1.96 / np.sqrt(4000), rel=0.15)
