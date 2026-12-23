"""Answer the main question: does ranking for engagement beat ranking for clicks?

  python -m streamrank.rank_eval tune    train every version, choose settings on the tuning
                                         slice and save them to docs/m3_choices.json
  python -m streamrank.rank_eval test    retrain with the saved choices and score the final
                                         test slice. Run this once.

All rankers share the same inputs, rows and layers. Each is tuned for its own goal: the
click ranker by NDCG@10 on clicks, and the others by NDCG@10 on long views.

Decided before opening the test slice: the main comparison is "Multi-task, MMoE" minus
"Click only", without the two-tower score, on long view@5 and watch s@5. click@5 shows the
price paid in clicks. Everything else is supporting detail.
"""

import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from streamrank.baselines import PopularityModel
from streamrank.checks import connect
from streamrank.data import load_eval
from streamrank.evaluate import print_table
from streamrank.metrics import apply_platt, bootstrap_mean, calibration_error, fit_platt, user_metrics
from streamrank.prepare import ROOT
from streamrank.ranker import RankConfig, blend, train_ranker
from streamrank.two_tower import Config, train

CHOICES = ROOT / "docs" / "m3_choices.json"
SEEDS = (0, 1, 2)
MAX_EPOCHS = 10
RANKERS = {
    "Click only": RankConfig(tasks=("click",)),
    "Long view only": RankConfig(tasks=("long_view",)),
    "Multi-task, shared layer": RankConfig(mmoe=False),
    "Multi-task, MMoE": RankConfig(),
}
GOAL = {name: "click" if name == "Click only" else "long_view" for name in RANKERS}
TWO_TOWER_MIX = (0.25, 0.5, 1.0, 2.0)  # ranker weight when added to the two-tower score


def weight_options(tasks: tuple[str, ...]) -> list[dict[str, float]]:
    if len(tasks) == 1:
        return [{tasks[0]: 1.0}]
    return [dict(zip(tasks, w)) for w in itertools.product((0.0, 0.5, 1.0), repeat=len(tasks)) if max(w) == 1]


def by_label(lists, label: str):
    """The same lists, with NDCG and AUC judged on `label`."""
    return replace(lists, long_view=lists.click) if label == "click" else lists


def ndcg(lists, scores) -> float:
    return float(np.nanmean(user_metrics(lists, scores, ks=(10,))["NDCG@10"]))


def tune_seed(seed: int) -> dict:
    """NDCG@10 on each ranker's own goal, for every epoch and weighting, and the predictions behind it."""
    con = connect()
    lists = load_eval(con, "tune")
    tower = train(con, Config(seed=seed)).score(lists.user_id, lists.video_id)
    alone, saved = {}, {}
    for name, cfg in RANKERS.items():
        goal = by_label(lists, GOAL[name])

        def on_epoch(epoch, ranker, loss):
            predictions = saved[name, epoch] = ranker.predict(lists.user_id, lists.video_id)
            for i, weights in enumerate(weight_options(cfg.tasks)):
                alone[name, epoch, i] = ndcg(goal, blend(predictions, weights))

        train_ranker(con, replace(cfg, seed=seed, epochs=MAX_EPOCHS), on_epoch)
    return {"alone": alone, "predictions": saved, "tower": tower}


def tune() -> None:
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = list(pool.map(tune_seed, SEEDS))
    choices, lists = {}, load_eval(connect(), "tune")
    for name, cfg in RANKERS.items():
        options = weight_options(cfg.tasks)
        alone = {k: np.mean([r["alone"][k] for r in runs]) for k in runs[0]["alone"] if k[0] == name}
        _, epochs, i = max(alone, key=alone.get)
        # The mix keeps the ranker chosen above, so only its weight is tuned.
        goal = by_label(lists, GOAL[name])
        mixed = {w: np.mean([
            ndcg(goal, r["tower"] + w * blend(r["predictions"][name, epochs], options[i])) for r in runs
        ]) for w in TWO_TOWER_MIX}
        w = max(mixed, key=mixed.get)
        choices[name] = {"goal": GOAL[name], "epochs": epochs, "weights": options[i], "two_tower_mix": w,
                         "tune_ndcg10": round(float(alone[name, epochs, i]), 4),
                         "tune_ndcg10_mixed": round(float(mixed[w]), 4)}
        print(f"{name}: {choices[name]}")
        print("  best by epoch: " + ", ".join(
            f"{e}: {max(v for k, v in alone.items() if k[1] == e):.4f}" for e in range(1, MAX_EPOCHS + 1)))
    CHOICES.write_text(json.dumps(choices, indent=1) + "\n")


def test_seed(args: tuple[int, dict, str]) -> dict:
    """Per-user metrics for every version, plus calibration, with settings that are already fixed."""
    seed, choices, slice_name = args
    con = connect()
    lists, tuning = load_eval(con, slice_name), load_eval(con, "tune")
    tower = train(con, Config(seed=seed)).score(lists.user_id, lists.video_id)
    scores, calibration = {"Two-tower": tower}, {}
    for name, cfg in RANKERS.items():
        c = choices[name]
        ranker = train_ranker(con, replace(cfg, seed=seed, epochs=c["epochs"]))
        predictions = ranker.predict(lists.user_id, lists.video_id)
        on_tuning = ranker.predict(tuning.user_id, tuning.video_id)
        score = blend(predictions, c["weights"])
        scores[name], scores[f"Two-tower + {name}"] = score, tower + c["two_tower_mix"] * score
        for task in set(cfg.tasks) - {"watch"}:
            p, y = predictions[task], getattr(lists, task)
            fixed = apply_platt(p, fit_platt(on_tuning[task], getattr(tuning, task)))
            calibration[name, task] = (y.mean(), p.mean(), calibration_error(p, y),
                                       fixed.mean(), calibration_error(fixed, y))
    return {"metrics": {name: all_metrics(lists, s) for name, s in scores.items()}, "calibration": calibration}


def all_metrics(lists, scores) -> dict:
    m = user_metrics(lists, scores)
    clicks = user_metrics(by_label(lists, "click"), scores)
    return m | {"click NDCG@10": clicks["NDCG@10"], "click AUC": clicks["AUC"]}


def report(slice_name: str) -> None:
    choices = json.loads(CHOICES.read_text())
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = list(pool.map(test_seed, [(seed, choices, slice_name) for seed in SEEDS]))
    con = connect()
    lists = load_eval(con, slice_name)
    popular = PopularityModel(con, "count").score(lists.user_id, lists.video_id)
    base = all_metrics(lists, popular)
    metrics = list(base)
    mean = {"Popularity (count)": base} | {
        name: {m: np.mean([r["metrics"][name][m] for r in runs], axis=0) for m in metrics}
        for name in runs[0]["metrics"]
    }
    print(f"{slice_name} slice: {len(lists.user_id):,} impressions, {len(np.unique(lists.user_id)):,} users")
    print("Users counted: " + ", ".join(f"{m} {(~np.isnan(base[m])).sum():,}" for m in metrics))
    print(f"\nMean over users and {len(SEEDS)} seeds [95% interval over users]\n")
    print_table(metrics, {n: [bootstrap_mean(r[m]) for m in metrics] for n, r in mean.items()}, "")

    def compare(title, pairs):
        print(f"\n{title}\n")
        print_table(metrics, {f"{a} - {b}": [bootstrap_mean(mean[a][m] - mean[b][m]) for m in metrics]
                              for a, b in pairs}, "+")

    others = [n for n in RANKERS if n != "Click only"]
    compare("Main question: engagement ranker minus click ranker", [(n, "Click only") for n in others])
    compare("Same, with the two-tower score added to both",
            [(f"Two-tower + {n}", "Two-tower + Click only") for n in others])
    compare("Does ranking add to retrieval?", [(f"Two-tower + {n}", "Two-tower") for n in RANKERS])

    print("\nMain comparison by seed (long view@5, watch s@5, click@5)")
    for n in others:
        print(f"  {n}: " + "; ".join(", ".join(
            f"{np.nanmean(r['metrics'][n][m] - r['metrics']['Click only'][m]):+.4f}"
            for m in ("long view@5", "watch s@5", "click@5")) for r in runs))

    print("\nCalibration, mean of seeds\n\n| Ranker | Label | Observed | Predicted | Error | After correction | Error |")
    print("|---|---|---|---|---|---|---|")
    for key in runs[0]["calibration"]:
        values = np.mean([r["calibration"][key] for r in runs], axis=0)
        print(f"| {key[0]} | {key[1]} | " + " | ".join(f"{100 * x:.1f}%" for x in values) + " |")


if __name__ == "__main__":
    steps = {"tune": tune, "test": lambda: report("test"), "check": lambda: report("tune")}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    steps[sys.argv[1]]()
