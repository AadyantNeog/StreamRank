import duckdb
import numpy as np
import pytest
import redis
from qdrant_client import QdrantClient

from streamrank.bundle import PATH, Bundle, collection
from streamrank.checks import connect
from streamrank.prepare import OUT
from streamrank.ranker import FeatureStore, Ranker
from streamrank.online import OnlineStore
from streamrank.service import SHORTLIST, Recommender, choose
from streamrank.stream import FIELDS, HistoryWriter, delivery_order, read_history

needs_data = pytest.mark.skipif(not (OUT / "videos.parquet").exists(), reason="prepared data is missing")


def test_choose_without_exploration_is_the_plain_ranking():
    picks, chances = choose(np.array([1.0, 3, 2, 0]), 3, 0.0, np.random.default_rng(0))
    assert picks.tolist() == [1, 2, 0] and chances.tolist() == [1, 1, 1]
    assert len(choose(np.array([1.0]), 10, 0.5, np.random.default_rng(0))[0]) == 1
    assert len(choose(np.zeros(0), 10, 0.5, np.random.default_rng(0))[0]) == 0


def test_logged_chances_match_how_often_videos_are_really_picked():
    scores, rng, n = np.arange(6.0), np.random.default_rng(0), 60_000
    counts, claimed = np.zeros(6), {}
    for _ in range(n):
        picks, chances = choose(scores, 3, 0.3, rng)
        assert picks[:2].tolist() == [5, 4] and len(set(picks.tolist())) == 3
        counts[picks[2]] += 1
        claimed[int(picks[2])] = chances[2]
    assert sum(claimed.values()) == pytest.approx(1)  # the slot's chances cover every option
    for video, chance in claimed.items():
        assert counts[video] / n == pytest.approx(chance, abs=0.01)


def test_history_files_drop_repeated_events(tmp_path):
    event = dict(zip(FIELDS, (1, 10, 20220422, 100, 1, 1, 1, 9000, 9000, 0)))
    writer = HistoryWriter(tmp_path / "it's here")
    for rows in ([event, event | {"video_id": 11}], [event]):  # the repeat lands in another file
        writer.rows = rows
        writer.flush()
    con = connect() if (OUT / "videos.parquet").exists() else duckdb.connect()
    view = read_history(con, tmp_path / "it's here")
    assert con.execute(f"SELECT video_id FROM {view} ORDER BY 1").fetchall() == [(10,), (11,)]
    assert not list((tmp_path / "it's here").glob("*.tmp"))


@needs_data
def test_replay_order_has_late_and_repeated_events():
    con = connect()
    clean = con.execute("SELECT count(*) FROM log_standard_early WHERE date <= 20220410").fetchone()[0]
    rows = np.array(delivery_order(con, 20220410, 0.05, 0.02).fetchall(), dtype=np.int64)
    assert len(rows) / clean == pytest.approx(1.02, abs=0.003)
    assert len(np.unique(rows[:, [0, 1, 3]], axis=0)) == clean
    behind = np.maximum.accumulate(rows[:, 3]) - rows[:, 3]
    assert 0 < behind.max() <= 600_000 and (behind > 0).mean() > 0.03
    in_order = np.array(delivery_order(con, 20220410, 0, 0).fetchall(), dtype=np.int64)
    assert (np.diff(in_order[:, 3]) >= 0).all() and len(in_order) == clean


@needs_data
@pytest.mark.skipif(not PATH.exists(), reason="run python -m streamrank.bundle build first")
def test_serving_scores_equal_offline_scores():
    bundle, con, rng = Bundle(), connect(), np.random.default_rng(0)
    store = FeatureStore(con, bundle.config, "cpu", bundle.catalogue)
    offline = Ranker(bundle.network, store, bundle.config.tasks, 0.0, 1.0)
    for user_row in rng.choice(len(store.user_ids), 20, replace=False):
        videos = rng.choice(len(store.video_ids), 200, replace=False)
        ids = np.full(200, store.user_ids[user_row]), store.video_ids[videos]
        p = offline.predict(*ids)["long_view"]
        rows = store.history_rows(np.array([user_row]), None)[0]
        history = np.searchsorted(store.video_ids, store.pos_video[rows[rows >= 0]])
        live = bundle.long_view_logits(int(user_row), videos, history, store.stats[-1].numpy()[videos])
        assert live == pytest.approx(np.log(p / (1 - p)), abs=1e-3)


@needs_data
@pytest.mark.skipif(not PATH.exists(), reason="run python -m streamrank.bundle build first")
def test_shortlist_is_the_best_unseen_videos():
    """Against exact scores, for a light user and for one who has seen nearly everything."""
    client, qdrant = redis.Redis(host="127.0.0.1", socket_connect_timeout=1), QdrantClient("127.0.0.1", grpc_port=6334, prefer_grpc=True)
    bundle = Bundle()
    try:
        client.ping()
        if not qdrant.collection_exists(collection(bundle)):
            pytest.skip("run python -m streamrank.bundle index first")
    except Exception:
        pytest.skip("Redis or Qdrant is not running")
    store = OnlineStore(client, "pytest-service")
    store.clear()
    try:
        service = Recommender(bundle, store, qdrant, producer=None, explore=0.0)
        user, ids = int(bundle.catalogue.user_ids[5]), bundle.catalogue.video_ids
        exact = bundle.towers.video_vecs @ bundle.towers.user_vecs[5]
        ranked = ids[np.argsort(-exact)]
        for seen in (ranked[[0, 3, 10]], ranked[:7000]):
            client.sadd(store.key("seen", user), *seen.tolist())
            got, scores = service.shortlist(user, 5)
            left = ranked[~np.isin(ranked, seen)][:SHORTLIST]
            assert not np.isin(got, seen).any() and len(got) == SHORTLIST
            assert np.isin(got, left).mean() > 0.99
            assert scores == pytest.approx(exact[np.searchsorted(ids, got)], abs=1e-3)
        response = service.recommend(user, 10)
        assert len({i["video_id"] for i in response["items"]}) == 10
        assert service.recommend(10**9, 5)["policy"] == "popular"
    finally:
        store.clear()
