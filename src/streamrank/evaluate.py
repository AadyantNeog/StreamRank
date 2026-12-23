"""Train the models, score them the same way and print the results table.

Run with: python -m streamrank.evaluate
The final test slice is only used when asked for with --slice test.
"""

import argparse

import numpy as np

from streamrank.baselines import PopularityModel, RandomModel
from streamrank.checks import connect
from streamrank.data import load_eval
from streamrank.metrics import bootstrap_mean, user_metrics
from streamrank.prepare import ROOT
from streamrank.two_tower import Config, train

MODEL_PATH = ROOT / "data" / "models" / "two_tower.npz"
REFERENCE = "Popularity (count)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slice", choices=("tune", "test"), default="tune")
    parser.add_argument("--seeds", type=int, default=3, help="number of two-tower training runs")
    args = parser.parse_args()

    con = connect()
    models = {
        "Random": RandomModel(),
        REFERENCE: PopularityModel(con, "count"),
        "Popularity (long-view rate)": PopularityModel(con, "rate"),
    }
    for seed in range(args.seeds):
        models[f"Two-tower (seed {seed})"] = train(con, Config(seed=seed), log=print)
    if args.seeds:
        models["Two-tower (seed 0)"].save(MODEL_PATH)

    lists = load_eval(con, args.slice)
    results = {name: user_metrics(lists, m.score(lists.user_id, lists.video_id)) for name, m in models.items()}
    metrics = list(results[REFERENCE])
    print(f"\n{args.slice} slice: {len(lists.user_id):,} impressions, {len(np.unique(lists.user_id)):,} users")
    print("Users counted: " + ", ".join(f"{m} {(~np.isnan(results[REFERENCE][m])).sum():,}" for m in metrics))

    print("\nMean over users [95% interval]\n")
    print_table(metrics, {n: [bootstrap_mean(r[m]) for m in metrics] for n, r in results.items()}, "")
    print(f"\nDifference from {REFERENCE}, same users [95% interval]\n")
    print_table(metrics, {
        n: [bootstrap_mean(r[m] - results[REFERENCE][m]) for m in metrics]
        for n, r in results.items() if n != REFERENCE
    }, "+")


def print_table(metrics: list[str], rows: dict, sign: str) -> None:
    print("| Model | " + " | ".join(metrics) + " |\n|" + "---|" * (len(metrics) + 1))
    for name, cells in rows.items():
        print(f"| {name} | " + " | ".join(f"{m:{sign}.4f} [{lo:{sign}.4f}, {hi:{sign}.4f}]" for m, lo, hi in cells) + " |")


if __name__ == "__main__":
    main()
