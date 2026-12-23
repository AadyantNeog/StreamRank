import duckdb
import pytest

from streamrank.returns import auc, create_sessions, horizon_table

MIN = 60_000
HOUR = 60 * MIN


@pytest.fixture
def con():
    connection = duckdb.connect()
    for table in ("log_standard_early", "log_standard_late", "log_random"):
        connection.execute(
            f"CREATE TABLE {table} (user_id INT, time_ms BIGINT, long_view INT, is_click INT, play_time_ms INT)"
        )
    return connection


def add(con, table, user, *times):
    con.executemany(f"INSERT INTO {table} VALUES (?, ?, 0, 1, 1000)", [(user, t) for t in times])


def test_sessions_split_on_gaps_and_combine_logs(con):
    # A random show between two standard ones keeps the session together.
    add(con, "log_standard_early", 1, 0, 40 * MIN, 5 * HOUR)
    add(con, "log_random", 1, 20 * MIN)
    add(con, "log_standard_late", 2, 10 * MIN)
    create_sessions(con)
    rows = con.execute(
        "SELECT user_id, videos, end_ms, hours_to_next FROM sessions ORDER BY user_id, start_ms"
    ).fetchall()
    assert rows[0][:3] == (1, 3, 40 * MIN)
    assert rows[0][3] == pytest.approx(5 - 40 / 60)
    assert rows[1] == (1, 1, 5 * HOUR, None)
    assert rows[2][:2] == (2, 1)


def test_sessions_with_unknown_outcomes_are_dropped(con):
    add(con, "log_standard_early", 1, 0, 2 * HOUR, 50 * HOUR)
    create_sessions(con)
    horizon_table(con, 24)
    labels = con.execute("SELECT start_ms, y FROM labelled ORDER BY start_ms").fetchall()
    assert labels == [(0, 1), (2 * HOUR, 0)]  # the 50h session is too close to the end


def test_auc_handles_ties(con):
    con.execute("CREATE TEMP TABLE scored AS SELECT * FROM (VALUES (1, 0.9), (0, 0.1), (1, 0.5), (0, 0.5)) t(y, s)")
    assert auc(con, "s") == pytest.approx(0.875)
