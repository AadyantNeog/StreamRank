"""Measure what each retrieval change adds, on the tuning slice.

Run with: python -m streamrank.ablate
Each version is trained with several seeds. Per-user metrics are averaged over
seeds before resampling users.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from streamrank.baselines import PopularityModel
from streamrank.checks import connect
from streamrank.data import load_eval
from streamrank.evaluate import REFERENCE, print_table
from streamrank.metrics import bootstrap_mean, user_metrics
from streamrank.two_tower import Config, train

OFF = {"logq": False, "video_bias": False, "history": 0, "video_stats": False}
ALL = {"logq": True, "video_bias": True, "history": 20, "video_stats": True}
VERSIONS = {
    "M1 model": OFF,
    "+ video bias": OFF | {"video_bias": True},
    "+ logQ": OFF | {"logq": True},
    "+ logQ, bias": OFF | {"logq": True, "video_bias": True},
    "+ logQ, bias, history": OFF | {"logq": True, "video_bias": True, "history": 20},
    "+ logQ, bias, stats": OFF | {"logq": True, "video_bias": True, "video_stats": True},
    "+ all": ALL,
}


def run_seed(seed: int) -> dict[str, dict[str, np.ndarray]]:
    con = connect()
    lists = load_eval(con, "tune")
    return {
        name: user_metrics(lists, train(con, Config(seed=seed, **changes)).score(lists.user_id, lists.video_id))
        for name, changes in VERSIONS.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = list(pool.map(run_seed, range(args.seeds)))

    con = connect()
    lists = load_eval(con, "tune")
    base = user_metrics(lists, PopularityModel(con, "count").score(lists.user_id, lists.video_id))
    metrics = list(base)
    mean = {name: {m: np.mean([r[name][m] for r in runs], axis=0) for m in metrics} for name in VERSIONS}
    print(f"Mean over users and {args.seeds} seeds [95% interval over users]\n")
    print_table(metrics, {n: [bootstrap_mean(r[m]) for m in metrics] for n, r in {REFERENCE: base, **mean}.items()}, "")
    print(f"\nDifference from {REFERENCE}\n")
    print_table(metrics, {n: [bootstrap_mean(r[m] - base[m]) for m in metrics] for n, r in mean.items()}, "+")
    print("\nDifference from '+ logQ, bias'\n")
    before = mean["+ logQ, bias"]
    print_table(metrics, {
        n: [bootstrap_mean(mean[n][m] - before[m]) for m in metrics] for n in list(VERSIONS)[4:]
    }, "+")
    print("\nNDCG@10 by seed")
    for name in VERSIONS:
        print(f"  {name}: " + ", ".join(f"{np.nanmean(r[name]['NDCG@10']):.4f}" for r in runs))


if __name__ == "__main__":
    main()
