import duckdb
import numpy as np
import pytest
import torch

from streamrank.two_tower import USER_FEATURES, Config, VectorModel, _id_codes, _latest_rows, in_batch_loss, train


def tiny_model():
    return VectorModel(
        np.array([1, 5]), np.array([[1.0, 0], [0, 1]]),
        np.array([10, 20, 30]), np.array([[1.0, 0], [0.5, 0.5], [0, 1]]),
    )


def test_recommend_orders_by_score_and_leaves_out_excluded(tmp_path):
    model = tiny_model()
    assert model.recommend(1, 2) == [10, 20]
    assert model.recommend(1, 10, exclude=[10]) == [20, 30]
    assert model.score(np.array([1, 5]), np.array([20, 30])).tolist() == [0.5, 1]
    with pytest.raises(KeyError):
        model.recommend(2)
    model.save(tmp_path / "m" / "model.npz")
    assert VectorModel.load(tmp_path / "m" / "model.npz").recommend(5, 1) == [30]


def test_ids_without_training_examples_share_the_unknown_code():
    assert _id_codes(np.array([3, 4, 7, 9]), np.array([9, 4, 4])).tolist() == [0, 1, 0, 2]


def test_loss_ignores_repeats_of_the_same_video():
    u = torch.eye(3)
    v = torch.eye(3)[[0, 0, 2]]
    masked = in_batch_loss(u[[0, 0, 2]] @ v.T, torch.tensor([7, 7, 8]))
    # Each row then has one wrong answer (rows 0 and 1) or two (row 2).
    e = np.e
    want = -np.mean([np.log(e / (e + 1)), np.log(e / (e + 1)), np.log(e / (e + 2))])
    assert masked.item() == pytest.approx(want, rel=1e-5)


def test_logq_correction_removes_the_popularity_penalty():
    """With log-popularity scores, corrected logits are equal, so no video is favoured."""
    q = torch.tensor([0.7, 0.2, 0.1])
    logits = torch.log(q).expand(3, 3)
    loss = in_batch_loss(logits, torch.arange(3), torch.log(q))
    assert loss.item() == pytest.approx(np.log(3), rel=1e-5)


def test_latest_rows():
    assert _latest_rows(np.array([1, 2, 3]), np.array([1, 1, 1, 3]), 2).tolist() == [[2, 1], [-1, -1], [3, -1]]


@pytest.mark.parametrize("extras", [False, True])
def test_training_learns_which_group_likes_what(extras):
    """Two groups of users each like their own half of the videos."""
    # The viewing order is random. In a fixed order, history predicts the next video instead of taste.
    con = duckdb.connect()
    con.execute("CREATE TABLE users AS SELECT range AS user_id, " + ", ".join(f"0 AS {f}" for f in USER_FEATURES)
                + " FROM range(200)")
    con.execute("""CREATE TABLE videos AS SELECT range AS video_id, range AS author_id, 'NORMAL' AS video_type,
                   'Web' AS upload_type, 4.0 AS music_type, 20000.0 AS video_duration,
                   CASE WHEN range = 39 THEN NULL ELSE '1,2' END AS tag FROM range(40)""")
    con.execute("""CREATE TABLE log_standard_early AS
        SELECT u.range AS user_id, v.range AS video_id, 20220410 AS date, hash(u.range * 1000 + v.range) % 1000000 AS time_ms, 1 AS long_view,
               20000 AS duration_ms, 0 AS is_rand
        FROM range(200) u, range(40) v WHERE u.range % 2 = v.range % 2 AND (u.range * 7 + v.range) % 3 > 0""")
    con.execute("CREATE TABLE log_random AS SELECT 1000000 AS time_ms")
    model = train(con, Config(dim=16, hidden=32, epochs=30, batch_size=128, lr=0.01,
                              logq=extras, video_bias=extras, history=5 * extras, video_stats=extras))
    users, videos = np.divmod(np.arange(200 * 40), 40)
    scores = model.score(users, videos)
    held_out = (users * 7 + videos) % 3 == 0  # pairs never seen in training
    same = users % 2 == videos % 2
    assert np.median(scores[held_out & same]) > np.quantile(scores[held_out & ~same], 0.9)
