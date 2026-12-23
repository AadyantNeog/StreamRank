import duckdb
import pytest

from streamrank.checks import connect
from streamrank.prepare import OUT, RAW_ROWS, TABLES, convert

LOG_HEADER = "user_id,video_id,date,time_ms,is_click,long_view,play_time_ms\n"


def test_convert_removes_repeated_events_and_keeps_tags_as_text(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    for table, filename in TABLES.items():
        if table.startswith("log"):
            text = LOG_HEADER + (
                "1,10,20220422,200,0,0,5\n"  # later event, must be sorted last
                "1,10,20220422,100,0,0,3\n"  # same event as the next row
                "1,10,20220422,100,1,1,9\n"
                "2,10,20220422,100,0,0,4\n"  # same time, different user
            )
        elif table == "videos":
            text = "video_id,tag\n10,12\n11,\"12,65\"\n"
        else:
            text = "user_id\n1\n2\n"
        (raw / filename).write_text(text)

    counts = convert(raw, out)

    assert counts["log_random"] == (4, 3)
    log = f"{(out / 'log_random.parquet').as_posix()}"
    rows = duckdb.sql(f"SELECT user_id, time_ms, play_time_ms FROM '{log}'").fetchall()
    assert rows == [(1, 100, 9), (2, 100, 4), (1, 200, 5)]
    videos = f"{(out / 'videos.parquet').as_posix()}"
    assert duckdb.sql(f"SELECT tag FROM '{videos}'").fetchall() == [("12",), ("12,65",)]


def test_month_long_video_statistics_are_not_prepared():
    assert not any("statistic" in filename for filename in TABLES.values())


needs_data = pytest.mark.skipif(
    not all((OUT / f"{t}.parquet").exists() for t in TABLES),
    reason="run python -m streamrank.prepare first",
)


@pytest.fixture(scope="module")
def con():
    with connect() as connection:
        yield connection


@needs_data
def test_logs_have_unique_events(con):
    for table in (t for t in TABLES if t.startswith("log")):
        n, unique = con.execute(
            f"SELECT count(*), count(DISTINCT (user_id, video_id, time_ms)) FROM {table}"
        ).fetchone()
        assert n == unique <= RAW_ROWS[table]


@needs_data
def test_training_logs_end_before_random_logs_start(con):
    last_train = con.execute("SELECT max(time_ms) FROM log_standard_early").fetchone()[0]
    first_random = con.execute("SELECT min(time_ms) FROM log_random").fetchone()[0]
    assert last_train < first_random


@needs_data
def test_random_flag_matches_the_file(con):
    assert con.execute("SELECT min(is_rand) FROM log_random").fetchone()[0] == 1
    assert con.execute("SELECT max(is_rand) FROM log_standard_early").fetchone()[0] == 0


@needs_data
def test_every_logged_user_and_video_has_features(con):
    for table in (t for t in TABLES if t.startswith("log")):
        for key, features in (("user_id", "users"), ("video_id", "videos")):
            missing = con.execute(
                f"SELECT count(*) FROM {table} ANTI JOIN {features} USING ({key})"
            ).fetchone()[0]
            assert missing == 0
