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


@dataclass
class Positives:
    """The first long view of each (user, video) pair, sorted by user and time."""

    user_id: np.ndarray
    video_id: np.ndarray
    time_ms: np.ndarray
    date: np.ndarray


def load_positives(con: duckdb.DuckDBPyConnection) -> Positives:
    """Unique long views in the training logs.

    Videos without a duration are skipped because their label is unreliable.
    """
    check_training_window(con)
    rows = con.execute("""
        SELECT user_id, video_id, min(time_ms) AS time_ms, min(date) AS date FROM log_standard_early
        WHERE long_view = 1 AND duration_ms > 0 GROUP BY ALL ORDER BY user_id, time_ms, video_id""").fetchnumpy()
    return Positives(rows["user_id"], rows["video_id"], rows["time_ms"], rows["date"])


def past_rows(users: np.ndarray, times: np.ndarray, length: int) -> np.ndarray:
    """For each row, the indices of the same user's latest `length` earlier rows, or -1.

    Rows must be sorted by user and time. "Earlier" is strict, so a row never
    sees itself or anything that happened at the same moment.
    """
    n = len(users)
    new_block = np.r_[True, (users[1:] != users[:-1]) | (times[1:] != times[:-1])]
    block_start = np.maximum.accumulate(np.where(new_block, np.arange(n), 0))
    index = block_start[:, None] - 1 - np.arange(length)[None, :]
    valid = index >= 0
    valid &= users[np.maximum(index, 0)] == users[:, None]
    return np.where(valid, index, -1)


def daily_video_stats(con: duckdb.DuckDBPyConnection, video_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What was known about each video at the start of each day.

    Returns the dates and an array [date, video, 3] holding log long views and
    log impressions, each relative to the average video, and a smoothed long-view
    rate relative to the overall rate. The last date is the day after training.
    """
    check_training_window(con)
    rows = con.execute("""
        SELECT date, video_id, count(*) AS shown, sum(long_view) AS good
        FROM log_standard_early GROUP BY 1, 2""").fetchnumpy()
    days = np.unique(rows["date"])
    column = np.searchsorted(video_ids, rows["video_id"])
    totals = np.zeros((2, len(days) + 1, len(video_ids)))
    day = np.searchsorted(days, rows["date"]) + 1  # a day's events count from the next day on
    np.add.at(totals[0], (day, column), rows["shown"].astype(float))
    np.add.at(totals[1], (day, column), rows["good"].astype(float))
    shown, good = totals.cumsum(1)
    rate = (good.sum(1, keepdims=True) + 1) / (shown.sum(1, keepdims=True) + 3)
    stats = np.stack([
        np.log((good + 1) / (good.mean(1, keepdims=True) + 1)),
        np.log((shown + 1) / (shown.mean(1, keepdims=True) + 1)),
        np.log((good + 20 * rate) / (shown + 20) / rate),
    ], axis=2)
    return np.r_[days, TRAIN_END + 1], stats.astype(np.float32)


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
