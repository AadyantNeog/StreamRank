"""Simple models that learned ones have to beat.

Every model has `score(user_ids, video_ids)`, returning one number per pair.
"""

import duckdb
import numpy as np

from streamrank.data import check_training_window


class RandomModel:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def score(self, user_ids: np.ndarray, video_ids: np.ndarray) -> np.ndarray:
        return self.rng.random(len(video_ids))


class PopularityModel:
    """Same ranking for everyone, from the training logs.

    `count` ranks by number of long views. `rate` ranks by the share of
    impressions that were long views, pulled towards the average for videos with
    few impressions.
    """

    def __init__(self, con: duckdb.DuckDBPyConnection, kind: str = "count", prior: float = 20):
        check_training_window(con)
        rows = con.execute("""
            SELECT video_id, sum(long_view) AS good, count(*) AS shown
            FROM log_standard_early GROUP BY 1""").fetchnumpy()
        good, shown = rows["good"].astype(float), rows["shown"].astype(float)
        if kind == "count":
            values, self.default = good, 0.0
        elif kind == "rate":
            self.default = good.sum() / shown.sum()
            values = (good + prior * self.default) / (shown + prior)
        else:
            raise ValueError(f"unknown kind: {kind}")
        self.table = dict(zip(rows["video_id"].tolist(), values.tolist()))

    def score(self, user_ids: np.ndarray, video_ids: np.ndarray) -> np.ndarray:
        return np.array([self.table.get(v, self.default) for v in video_ids.tolist()])
