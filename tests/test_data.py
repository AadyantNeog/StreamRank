import duckdb
import numpy as np
import pytest

from streamrank.baselines import PopularityModel
from streamrank.data import check_training_window, daily_video_stats, load_eval, load_positives, past_rows

DAY = 86_400_000


@pytest.fixture
def con():
    c = duckdb.connect()
    for table in ("log_standard_early", "log_random"):
        c.execute(f"""CREATE TABLE {table} (user_id INT, video_id INT, date INT, time_ms BIGINT, tab INT,
                      is_click INT, long_view INT, play_time_ms INT, duration_ms INT, is_rand INT DEFAULT 0)""")
    c.execute("""INSERT INTO log_standard_early (user_id, video_id, date, time_ms, tab, is_click, long_view, play_time_ms, duration_ms) VALUES
        (1, 10, 20220420, 100, 1, 1, 1, 9000, 9000), (1, 10, 20220421, 200, 1, 1, 1, 9000, 9000),
        (2, 10, 20220421, 210, 1, 0, 0, 0, 9000), (1, 11, 20220421, 300, 1, 1, 1, 9000, 0),
        (2, 12, 20220421, 310, 1, 1, 1, 9000, 9000)""")
    c.execute(f"""INSERT INTO log_random (user_id, video_id, date, time_ms, tab, is_click, long_view, play_time_ms, duration_ms) VALUES
        (1, 12, 20220422, {DAY}, 1, 1, 1, 9000, 9000), (1, 13, 20220428, {DAY + 1}, 1, 0, 0, 0, 9000),
        (1, 14, 20220429, {DAY + 2}, 1, 0, 0, 0, 9000), (1, 15, 20220423, {DAY + 3}, 2, 0, 0, 0, 9000),
        (1, 16, 20220423, {DAY + 4}, 1, 0, 0, 0, 0)""")
    return c


def test_no_training_row_after_the_cutoff(con):
    check_training_window(con)
    con.execute(f"INSERT INTO log_standard_early (user_id, video_id, date, time_ms, tab, is_click, long_view, play_time_ms, duration_ms) VALUES (1, 9, 20220421, {DAY}, 1, 1, 1, 1, 1)")
    for load in (check_training_window, load_positives, PopularityModel):
        with pytest.raises(ValueError, match="evaluation period"):
            load(con)


def test_positives_are_unique_and_skip_missing_durations(con):
    pos = load_positives(con)
    assert list(zip(pos.user_id.tolist(), pos.video_id.tolist())) == [(1, 10), (2, 12)]
    assert pos.time_ms.tolist() == [100, 310]  # the first long view, not the repeat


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


def test_history_only_contains_strictly_earlier_rows_of_the_same_user():
    users = np.array([1, 1, 1, 1, 2, 2])
    times = np.array([5, 7, 7, 9, 1, 2])
    assert past_rows(users, times, 2).tolist() == [[-1, -1], [0, -1], [0, -1], [2, 1], [-1, -1], [4, -1]]


def test_video_stats_use_only_earlier_days(con):
    ids = np.array([10, 11, 12, 13])
    dates, stats = daily_video_stats(con, ids)
    assert dates.tolist() == [20220420, 20220421, 20220422]
    assert (stats[0] == 0).all()  # nothing is known on the first day
    # Start of 21 April: only video 10's single long view on 20 April has happened.
    assert stats[1, 0, 0] == pytest.approx(np.log(2 / 1.25), rel=1e-5)
    assert stats[1, 1, 0] == stats[1, 2, 0] == pytest.approx(np.log(1 / 1.25), rel=1e-5)
    # Changing the last day's events must not change what earlier days knew.
    con.execute("INSERT INTO log_standard_early (user_id, video_id, date, time_ms, tab, is_click, long_view, play_time_ms, duration_ms) SELECT 3, 13, 20220421, 400, 1, 1, 1, 9000, 9000 FROM range(50)")
    again = daily_video_stats(con, ids)[1]
    assert (again[:2] == stats[:2]).all() and (again[2] != stats[2]).any()
