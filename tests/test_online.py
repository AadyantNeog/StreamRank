"""Live features must equal the offline ones that training uses. Needs Redis (docker compose up -d)."""

import duckdb
import numpy as np
import pytest
import redis

from streamrank.data import daily_video_stats, load_positives
from streamrank.online import OnlineStore

DAYS = np.array([20220429, 20220430, 20220501, 20220502])  # crosses a month end
VIDEOS = np.arange(3, 60)


@pytest.fixture(scope="module")
def client():
    # Docker Desktop can hold the port open while Redis is stopped, so a timeout also means "not running".
    try:
        redis.Redis(host="127.0.0.1", socket_connect_timeout=1, socket_timeout=1, retry=None).ping()
    except (redis.ConnectionError, redis.TimeoutError):
        pytest.skip("Redis is not running")
    return redis.Redis(host="127.0.0.1")


@pytest.fixture
def store(client):
    s = OnlineStore(client, "pytest")
    s.clear()
    yield s
    s.clear()


@pytest.fixture(scope="module")
def events():
    rng, n = np.random.default_rng(3), 4000
    day = rng.integers(0, len(DAYS), n)
    rows = {
        "user_id": rng.integers(1, 12, n), "video_id": rng.choice(VIDEOS, n), "date": DAYS[day],
        "time_ms": day * 1000 + rng.integers(0, 1000, n),  # few distinct times, so ties happen
        "long_view": rng.integers(0, 2, n), "duration_ms": rng.choice([0, 9000], n, p=[0.1, 0.9]),
        "is_rand": rng.integers(0, 2, n),
    }
    out = {}
    for i in range(n):  # one event per user, video and time, as in the prepared logs
        e = {k: int(v[i]) for k, v in rows.items()}
        out[e["user_id"], e["video_id"], e["time_ms"]] = e
    return sorted(out.values(), key=lambda e: e["time_ms"])


def offline(events):
    con = duckdb.connect()
    con.execute("CREATE TABLE t (user_id BIGINT, video_id BIGINT, date BIGINT, time_ms BIGINT, long_view BIGINT,"
                " duration_ms BIGINT, is_rand BIGINT)")
    con.executemany("INSERT INTO t VALUES (?, ?, ?, ?, ?, ?, ?)", [tuple(e.values()) for e in events])
    return load_positives(con, "t"), daily_video_stats(con, VIDEOS, "t")


def deliver(store, events, order):
    rng = np.random.default_rng(0)
    if order == "late":
        events = [events[i] for i in np.argsort([e["time_ms"] + 1500 * (rng.random() < 0.2) for e in events])]
    if order == "shuffled":
        events = [events[i] for i in rng.permutation(len(events))]
    if order == "repeated":
        events = events + [events[i] for i in rng.integers(0, len(events), 1500)]
    return sum(store.apply(events[i:i + 300]) for i in range(0, len(events), 300))


@pytest.mark.parametrize("order", ["in order", "late", "shuffled", "repeated"])
def test_live_features_equal_offline_features(store, events, order):
    assert deliver(store, events, order) == len(events)
    pos, (dates, stats) = offline(events)
    for user in range(1, 13):  # user 12 has no events
        for before in (0, 700, 1000, 2345, 4000, None):
            mine = pos.user_id == user
            if before is not None:
                mine &= pos.time_ms < before
            assert store.history(user, 20, before) == pos.video_id[mine][::-1][:20].tolist()
    assert dates.tolist() == [*DAYS.tolist(), DAYS[-1] + 1]
    for date, expected in zip(dates, stats):
        assert store.compute_stats(VIDEOS, int(date)) == pytest.approx(expected, abs=1e-6)


def test_unseen_and_published_stats(store, events):
    deliver(store, events[:500], "in order")
    seen = {e["video_id"] for e in events[:500] if e["user_id"] == 3}
    assert store.unseen(3, VIDEOS).tolist() == [v not in seen for v in VIDEOS.tolist()]
    assert store.load_stats() is None
    store.publish_stats(VIDEOS, 20220430)
    date, stats = store.load_stats()
    assert date == 20220430 and (stats == store.compute_stats(VIDEOS, 20220430)).all()
