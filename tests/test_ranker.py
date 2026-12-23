import duckdb
import numpy as np
import pytest
import torch

from streamrank.metrics import apply_platt, calibration_error, fit_platt
from streamrank.rank_eval import weight_options
from streamrank.ranker import CrossLayer, FeatureStore, MMoE, RankConfig, blend, train_ranker
from streamrank.two_tower import USER_FEATURES


@pytest.fixture(scope="module")
def con():
    """Users like videos of their own parity. They click everything short but only finish what they like."""
    c = duckdb.connect()
    c.execute("CREATE TABLE users AS SELECT range AS user_id, " + ", ".join(f"0 AS {f}" for f in USER_FEATURES)
              + " FROM range(100)")
    c.execute("""CREATE TABLE videos AS SELECT range AS video_id, range % 7 AS author_id, 'NORMAL' AS video_type,
                 'Web' AS upload_type, 4.0 AS music_type, 20000.0 AS video_duration, '1' AS tag FROM range(40)""")
    c.execute("""CREATE TABLE log_standard_early AS
        SELECT u.range AS user_id, v.range AS video_id, 20220410 + (hash(u.range + 100 * v.range) % 3)::INT AS date,
               (hash(u.range + 100 * v.range) % 3) * 1000 + hash(v.range + 100 * u.range) % 1000 AS time_ms, 1 AS tab,
               (v.range < 20)::INT AS is_click, (u.range % 2 = v.range % 2)::INT AS long_view,
               20000 * (u.range % 2 = v.range % 2)::INT AS play_time_ms, 20000 AS duration_ms, 0 AS is_rand
        FROM range(100) u, range(40) v WHERE hash(u.range * 41 + v.range) % 4 > 0""")
    c.execute("CREATE TABLE log_random AS SELECT 1000000 AS time_ms")
    return c


def test_each_head_learns_its_own_label(con):
    ranker = train_ranker(con, RankConfig(epochs=25, batch_size=256, lr=0.01, negatives=0, history=5))
    users, videos = np.divmod(np.arange(4000), 40)
    p = ranker.predict(users, videos)
    clicked, liked = videos < 20, users % 2 == videos % 2
    assert p["click"][clicked].mean() > 0.9 > 0.1 > p["click"][~clicked].mean()
    assert np.median(p["long_view"][liked]) > 0.7 > 0.3 > np.median(p["long_view"][~liked])
    assert np.median(p["watch"][liked]) > np.median(p["watch"][~liked]) + 1
    single = train_ranker(con, RankConfig(tasks=("click",), epochs=1))
    assert list(single.predict(users[:3], videos[:3])) == ["click"]


def test_history_only_uses_strictly_earlier_long_views(con):
    store = FeatureStore(con, RankConfig(history=4), "cpu")
    pos = con.execute("""SELECT user_id, min(time_ms) AS t FROM log_standard_early WHERE long_view = 1
                         GROUP BY user_id, video_id ORDER BY user_id, t, video_id""").fetchnumpy()
    users, times = np.array([0, 0, 7, 99]), np.array([1500, 0, 2100, 900])
    for u, t, rows in zip(users, times, store.history_rows(users, times)):
        used = rows[rows >= 0]
        earlier = np.flatnonzero((pos["user_id"] == u) & (pos["t"] < t))
        assert used.tolist() == earlier[::-1][:4].tolist()
    # Without a time, it is the latest history of the same user.
    assert store.history_rows(np.array([7]), None)[0, 0] == np.flatnonzero(pos["user_id"] == 7)[-1]


def test_layers():
    x0, x = torch.randn(5, 8), torch.randn(5, 8)
    cross = CrossLayer(8, rank=2)
    want = x0 * (x @ cross.down.weight.T @ cross.up.weight.T + cross.up.bias) + x
    assert torch.allclose(cross(x0, x), want, atol=1e-5)
    mix = MMoE(8, 6, experts=3, tasks=2)
    with torch.no_grad():  # a gate that picks only expert 1 must return expert 1
        mix.gates[0].weight.zero_()
        mix.gates[0].bias.copy_(torch.tensor([-50.0, 50.0, -50.0]))
        assert torch.allclose(mix(x)[0], mix.experts[1](x), atol=1e-5)


def test_blend_and_weight_options():
    p = {"click": np.array([0.5, 0.9]), "watch": np.array([1.0, 2.0])}
    assert blend(p, {"click": 1.0, "watch": 0.5}) == pytest.approx([0.5, np.log(9) + 1])
    assert weight_options(("click",)) == [{"click": 1.0}]
    options = weight_options(("click", "long_view", "watch"))
    assert len(options) == 19 and all(max(o.values()) == 1 for o in options)


def test_platt_repairs_shifted_probabilities():
    rng = np.random.default_rng(0)
    true = rng.uniform(0.02, 0.6, 50_000)
    y = (rng.random(50_000) < true).astype(float)
    odds = 3 * true / (1 - true)
    shifted = odds / (1 + odds)
    fixed = apply_platt(shifted, fit_platt(shifted, y))
    assert calibration_error(shifted, y) > 0.15
    assert calibration_error(fixed, y) < 0.01
    assert (np.argsort(fixed) == np.argsort(shifted)).all()


def test_platt_converges_from_a_bad_start():
    """Confident predictions that barely relate to the label used to make the fit diverge."""
    rng = np.random.default_rng(1)
    z = rng.normal(-6, 4, 50_000)
    y = (rng.random(50_000) < 1 / (1 + np.exp(-(0.2 * z - 0.5)))).astype(float)
    p = 1 / (1 + np.exp(-z))
    a, b = fit_platt(p, y)
    assert (a, b) == pytest.approx((0.2, -0.5), abs=0.05)
    assert apply_platt(p, (a, b)).mean() == pytest.approx(y.mean(), abs=1e-3)
