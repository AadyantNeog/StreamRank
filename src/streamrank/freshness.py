"""Does fresher information about users and videos improve ranking?

Run with: python -m streamrank.freshness
Uses the tuning slice only. The rankers are trained once, on data up to 21 April, and then
score the same impressions with features that are frozen, refreshed daily, or live.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from streamrank.checks import connect
from streamrank.data import create_all_events, load_eval
from streamrank.evaluate import print_table
from streamrank.metrics import bootstrap_mean
from streamrank.rank_eval import RANKERS, SEEDS, all_metrics
from streamrank.ranker import FeatureStore, Ranker, train_ranker
from streamrank.two_tower import Config, train

NAME = "Multi-task, shared layer"
VERSIONS = ("Frozen", "Daily refresh", "Live history", "Live history, daily video statistics")


def run_seed(seed: int) -> dict:
    from dataclasses import replace

    con = connect()
    lists = load_eval(con, "tune")
    tower = train(con, Config(seed=seed)).score(lists.user_id, lists.video_id)
    frozen = train_ranker(con, replace(RANKERS[NAME], seed=seed))
    old = frozen.store
    new = FeatureStore(con, old.cfg, old.device, old.catalogue, events=create_all_events(con))
    # First moment of each impression's local day, for the daily refresh. Shanghai is UTC+8 all year.
    midnight = (lists.time_ms + 8 * 3_600_000) // 86_400_000 * 86_400_000 - 8 * 3_600_000

    def score(history_time, fresh_stats):
        store = new if history_time is not None else old
        if history_time is not None and not fresh_stats:  # live history with the statistics known at training end
            store = FeatureStore.__new__(FeatureStore)
            store.__dict__ = new.__dict__ | {"stats": old.stats[-1:].expand(len(new.dates), -1, -1)}
        ranker = Ranker(frozen.network, store, frozen.tasks, frozen.watch_mean, frozen.watch_std)
        p = ranker.predict(lists.user_id, lists.video_id, history_time, lists.date if fresh_stats else None)
        return np.log(p["long_view"] / (1 - p["long_view"]))

    scores = dict(zip(VERSIONS, (
        score(None, False), score(midnight, True), score(lists.time_ms, False), score(lists.time_ms, True),
    )))
    return {n: all_metrics(lists, s) for n, s in scores.items()} | {
        f"Two-tower + {n}": all_metrics(lists, tower + s) for n, s in scores.items()
    }


def main() -> None:
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = list(pool.map(run_seed, SEEDS))
    metrics = ["NDCG@10", "AUC", "click@5", "long view@5", "watch s@5"]
    mean = {n: {m: np.mean([r[n][m] for r in runs], axis=0) for m in metrics} for n in runs[0]}
    print(f"Tuning slice, mean of {len(SEEDS)} seeds [95% interval over users]\n")
    print_table(metrics, {n: [bootstrap_mean(r[m]) for m in metrics] for n, r in mean.items()}, "")
    print("\nDifference from the frozen version\n")
    print_table(metrics, {
        n: [bootstrap_mean(mean[n][m] - mean["Two-tower + Frozen" if n.startswith("Two") else "Frozen"][m])
            for m in metrics]
        for n in mean if not n.endswith("Frozen")
    }, "+")
    print("\nNDCG@10 by seed")
    for n in mean:
        print(f"  {n}: " + ", ".join(f"{np.nanmean(r[n]['NDCG@10']):.4f}" for r in runs))


if __name__ == "__main__":
    main()
