"""Load training rows and evaluation lists from the prepared KuaiRand-Pure tables."""

from dataclasses import dataclass

import duckdb
import numpy as np

# Local (Shanghai) dates, inclusive. Training stops before the random logs start.
TRAIN_END = 20220421
SLICES = {"tune": (20220422, 20220428), "test": (20220429, 20220508)}


@dataclass
class EvalLists:
    """Random impressions, sorted so that each user's rows are next to each other."""

    user_id: np.ndarray
    video_id: np.ndarray
    click: np.ndarray
    long_view: np.ndarray
    watch_s: np.ndarray


def cutoff_ms(con: duckdb.DuckDBPyConnection) -> int:
    """First moment that training must not reach: the first random impression."""
    return con.execute("SELECT min(time_ms) FROM log_random").fetchone()[0]


def check_training_window(con: duckdb.DuckDBPyConnection) -> None:
    """Raise if any training row is at or after the evaluation period."""
    late = con.execute(
        "SELECT count(*) FROM log_standard_early WHERE date > ? OR time_ms >= ?",
        [TRAIN_END, cutoff_ms(con)],
    ).fetchone()[0]
    if late:
        raise ValueError(f"{late} training rows fall in the evaluation period")


def load_positives(con: duckdb.DuckDBPyConnection) -> tuple[np.ndarray, np.ndarray]:
    """Unique (user, video) pairs with a long view in the training logs.

    Videos without a duration are skipped because their label is unreliable.
    """
    check_training_window(con)
    rows = con.execute("""
        SELECT DISTINCT user_id, video_id FROM log_standard_early
        WHERE long_view = 1 AND duration_ms > 0 ORDER BY user_id, video_id""").fetchnumpy()
    return rows["user_id"], rows["video_id"]


def load_eval(con: duckdb.DuckDBPyConnection, name: str) -> EvalLists:
    """Random main-feed impressions for one slice.

    Watch time is capped at the 99th percentile of training watch time, so a few
    extreme values don't decide the result.
    """
    first, last = SLICES[name]
    cap = con.execute("SELECT quantile_cont(play_time_ms, 0.99) FROM log_standard_early").fetchone()[0]
    rows = con.execute("""
        SELECT user_id, video_id, is_click, long_view, least(play_time_ms, ?) / 1000 AS watch_s
        FROM log_random WHERE tab = 1 AND duration_ms > 0 AND date BETWEEN ? AND ?
        ORDER BY user_id, time_ms, video_id""", [cap, first, last]).fetchnumpy()
    return EvalLists(rows["user_id"], rows["video_id"], rows["is_click"], rows["long_view"], rows["watch_s"])
