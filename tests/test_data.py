import duckdb
import numpy as np
import pytest

from streamrank.baselines import PopularityModel
from streamrank.data import check_training_window, load_eval, load_positives

DAY = 86_400_000


@pytest.fixture
def con():
    c = duckdb.connect()
    for table in ("log_standard_early", "log_random"):
        c.execute(f"""CREATE TABLE {table} (user_id INT, video_id INT, date INT, time_ms BIGINT, tab INT,
                      is_click INT, long_view INT, play_time_ms INT, duration_ms INT)""")
    c.execute("""INSERT INTO log_standard_early VALUES
        (1, 10, 20220420, 100, 1, 1, 1, 9000, 9000), (1, 10, 20220421, 200, 1, 1, 1, 9000, 9000),
        (2, 10, 20220421, 210, 1, 0, 0, 0, 9000), (1, 11, 20220421, 300, 1, 1, 1, 9000, 0),
        (2, 12, 20220421, 310, 1, 1, 1, 9000, 9000)""")
    c.execute(f"""INSERT INTO log_random VALUES
        (1, 12, 20220422, {DAY}, 1, 1, 1, 9000, 9000), (1, 13, 20220428, {DAY + 1}, 1, 0, 0, 0, 9000),
        (1, 14, 20220429, {DAY + 2}, 1, 0, 0, 0, 9000), (1, 15, 20220423, {DAY + 3}, 2, 0, 0, 0, 9000),
        (1, 16, 20220423, {DAY + 4}, 1, 0, 0, 0, 0)""")
    return c


def test_no_training_row_after_the_cutoff(con):
    check_training_window(con)
    con.execute(f"INSERT INTO log_standard_early VALUES (1, 9, 20220421, {DAY}, 1, 1, 1, 1, 1)")
    for load in (check_training_window, load_positives, PopularityModel):
        with pytest.raises(ValueError, match="evaluation period"):
            load(con)


def test_positives_are_unique_and_skip_missing_durations(con):
    users, videos = load_positives(con)
    assert list(zip(users.tolist(), videos.tolist())) == [(1, 10), (2, 12)]


def test_slices_do_not_overlap_and_keep_only_usable_main_feed_rows(con):
    assert load_eval(con, "tune").video_id.tolist() == [12, 13]
    assert load_eval(con, "test").video_id.tolist() == [14]


def test_popularity_scores(con):
    count = PopularityModel(con, "count")
    assert count.score(None, np.array([10, 12, 99])).tolist() == [2, 1, 0]
    rate = PopularityModel(con, "rate", prior=1)
    overall = 4 / 5
    assert rate.table[10] == pytest.approx((2 + overall) / 4)
    assert rate.default == pytest.approx(overall)
