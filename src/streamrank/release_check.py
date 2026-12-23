"""Decide automatically whether a model version is safe to put live.

Run with: python -m streamrank.release_check VERSION

The result is saved next to the version. `streamrank.registry promote` refuses a version that has
not passed, or that was compared with a different live model. Needs Redis and Qdrant.

  numbers   every score on the tuning slice is a real number
  quality   not clearly worse than the live model on ranking, long views or watch time, and
            clearly better than popularity. Watch time is included because M5 showed that long
            views can rise just by favouring short videos.
  meaning   each probability, after the model's own correction, matches how often it really happens.
            Without this, a model with two outputs swapped once passed every other check.
  parity    the served scores, from live features, equal scores rebuilt offline from the raw tables
  speed     fast enough, and not much slower than the live model
  shadow    has answered enough real requests in shadow mode without an error

It uses the tuning slice only. The final test slice is spent.
"""

import json
import sys
import time

import numpy as np
import torch
from qdrant_client import QdrantClient

from streamrank.baselines import PopularityModel
from streamrank.bundle import Bundle
from streamrank.checks import connect
from streamrank.data import create_all_events, load_eval
from streamrank.metrics import apply_platt, bootstrap_mean, calibration_error, user_metrics
from streamrank.online import OnlineStore, connect_redis
from streamrank.prepare import _sql
from streamrank.ranker import Catalogue, FeatureStore, Ranker
from streamrank.registry import RULES, Registry
from streamrank.service import Recommender
from streamrank.stream import HISTORY, SHADOW

# Worst acceptable loss against the live model: the whole 95% interval must stay above these.
# Retraining with another seed moves NDCG@10 by about 0.002, with intervals 0.003 wide on each side.
ALLOWED_LOSS = {"NDCG@10": 0.006, "long view@5": 0.004, "watch s@5": 0.25}
# M3 measured 1.6 to 2.9 points for healthy models after correction.
MAX_CALIBRATION_ERROR = 0.035
PARITY_ROWS, PARITY_TOLERANCE = 1000, 1e-4
SPEED_REQUESTS, MAX_P99_MS, MAX_SLOWDOWN = 400, 30.0, 1.5
SHADOW_REQUESTS = 500


def result(name: str, passed: bool, detail: str) -> dict:
    return {"name": name, "passed": bool(passed), "detail": detail}


def ranker_of(bundle: Bundle, store: FeatureStore) -> Ranker:
    return Ranker(bundle.network, store, bundle.config.tasks, 0.0, 1.0)


def slice_predictions(con, bundle: Bundle, lists) -> dict[str, np.ndarray]:
    """The ranker's outputs for each impression, with features frozen at the end of training."""
    return ranker_of(bundle, FeatureStore(con, bundle.config, bundle.device, bundle.catalogue)).predict(
        lists.user_id, lists.video_id)


def slice_scores(bundle: Bundle, lists, predictions: dict) -> np.ndarray:
    """The score the API would give each impression."""
    p = predictions["long_view"]
    with np.errstate(divide="ignore"):
        logits = np.log(p) - np.log1p(-p)
    return bundle.towers.score(lists.user_id, lists.video_id) + bundle.mix * logits


def check_quality(lists, mine: np.ndarray, live: np.ndarray | None, popular: np.ndarray) -> list[dict]:
    bad = int((~np.isfinite(mine)).sum())
    out = [result("numbers", bad == 0, f"{len(mine):,} scores, {bad:,} are not real numbers")]
    if bad:
        return [*out, result("quality", False, "not measured, because some scores are not real numbers")]
    m = user_metrics(lists, mine)
    mean, low, _ = bootstrap_mean(m["NDCG@10"] - user_metrics(lists, popular)["NDCG@10"])
    out.append(result("better than popularity", low > 0, f"NDCG@10 {mean:+.4f}, at worst {low:+.4f}"))
    if live is not None:
        before = user_metrics(lists, live)
        for name, allowed in ALLOWED_LOSS.items():
            mean, low, _ = bootstrap_mean(m[name] - before[name])
            out.append(result(f"quality: {name}", low >= -allowed,
                              f"{mean:+.4f} against the live model, at worst {low:+.4f}, limit {-allowed:+.4f}"))
    return out


def check_meaning(lists, predictions: dict, platt: dict) -> list[dict]:
    out = []
    for task in ("click", "long_view"):
        p, y = predictions[task], getattr(lists, task).astype(float)
        fixed = apply_platt(p, platt[task])
        error = calibration_error(fixed, y) if np.isfinite(fixed).all() else np.nan
        out.append(result(f"meaning: {task}", error <= MAX_CALIBRATION_ERROR,
                          f"predicts {100 * np.nanmean(fixed):.1f}%, really {100 * y.mean():.1f}%. Typical error "
                          f"{100 * error:.1f} points, limit {100 * MAX_CALIBRATION_ERROR:.1f}"))
    return out


def check_parity(con, bundle: Bundle, online: OnlineStore) -> dict:
    """Serve with the model file and live features. Rebuild the same scores from the raw tables."""
    table = create_all_events(con)
    offline = FeatureStore(con, bundle.config, "cpu", Catalogue(con, "cpu"), events=table)
    s = con.execute(f"""SELECT user_id, video_id, time_ms, date FROM {table}
                        ORDER BY hash(user_id, video_id, time_ms, 'release') LIMIT {PARITY_ROWS}""").fetchnumpy()
    want = ranker_of(bundle, offline).predict(s["user_id"], s["video_id"], s["time_ms"], s["date"])["long_view"]
    ids = bundle.catalogue.video_ids
    stats = {int(d): online.compute_stats(ids, int(d)) for d in np.unique(s["date"])}
    users, videos = np.searchsorted(bundle.catalogue.user_ids, s["user_id"]), np.searchsorted(ids, s["video_id"])
    got = np.empty(len(want))
    for i, (user, t, d) in enumerate(zip(s["user_id"].tolist(), s["time_ms"].tolist(), s["date"].tolist())):
        history = np.searchsorted(ids, online.history(user, bundle.config.history, t))
        got[i] = bundle.long_view_logits(int(users[i]), videos[i:i + 1], history, stats[d][videos[i:i + 1]])[0]
    gap = np.abs(1 / (1 + np.exp(-got)) - want)
    wrong = int((~(gap < PARITY_TOLERANCE)).sum())  # written so that "not a number" counts as wrong
    return result("parity", wrong == 0, f"{len(want):,} scores, {wrong:,} differ, largest gap {np.nanmax(gap):.1e}")


def time_requests(models: list[Recommender], users: np.ndarray) -> list[np.ndarray]:
    """Milliseconds per request. Models take turns, so both see the same conditions."""
    times = [[] for _ in models]
    for user in users:
        for model, t in zip(models, times):
            start = time.perf_counter()
            model.rank(int(user))
            t.append(1000 * (time.perf_counter() - start))
    return [np.array(t[len(t) // 5:]) for t in times]  # the first fifth is warm-up


def check_speed(mine: np.ndarray, live: np.ndarray | None) -> dict:
    p99 = float(np.quantile(mine, 0.99))
    if live is None:
        return result("speed", p99 <= MAX_P99_MS, f"p99 {p99:.1f}ms, limit {MAX_P99_MS:.0f}ms")
    ratio = float(np.median(mine) / np.median(live))
    return result("speed", p99 <= MAX_P99_MS and ratio <= MAX_SLOWDOWN,
                  f"p99 {p99:.1f}ms, limit {MAX_P99_MS:.0f}ms. Typical request takes {ratio:.2f}x the live model's time")


def check_shadow(con, name: str, live: str, prefix: str) -> dict:
    folder = HISTORY / prefix / SHADOW
    n = errors = 0
    if list(folder.glob("*.parquet")):
        n, errors, overlap, p99 = con.execute(f"""
            SELECT count(*), count(error), avg(overlap), quantile_cont(ms, 0.99)
            FROM (SELECT DISTINCT * FROM read_parquet('{_sql(folder)}/*.parquet', union_by_name=true))
            WHERE candidate = ? AND live = ?""", [name, live]).fetchone()
    detail = f"{n:,} requests, {errors:,} errors, at least {SHADOW_REQUESTS} needed"
    if n > errors:
        detail += f". Shares {10 * overlap:.1f} of its top 10 with the live model, p99 {p99:.1f}ms"
    return result("shadow", n >= SHADOW_REQUESTS and errors == 0, detail)


def run(registry: Registry, name: str) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    con, live_name, online = connect(), registry.live, OnlineStore(connect_redis())
    if name == live_name:
        raise SystemExit(f"{name} is already live")
    candidate = Bundle(registry.model(name), device)
    live = Bundle(registry.model(live_name), device) if live_name else None
    lists = load_eval(con, "tune")
    popular = PopularityModel(con, "count").score(lists.user_id, lists.video_id)
    predictions = slice_predictions(con, candidate, lists)
    before = slice_scores(live, lists, slice_predictions(con, live, lists)) if live else None
    checks = check_quality(lists, slice_scores(candidate, lists, predictions), before, popular)
    checks += check_meaning(lists, predictions, candidate.platt)
    checks.append(check_parity(con, Bundle(registry.model(name), "cpu"), online))
    try:
        qdrant = QdrantClient("127.0.0.1", grpc_port=6334, prefer_grpc=True)
        models = [Recommender(b, online, qdrant) for b in (candidate, live) if b]
        users = np.random.default_rng(0).choice(candidate.catalogue.user_ids, SPEED_REQUESTS)
        checks.append(check_speed(*time_requests(models, users), *([] if live else [None])))
    except Exception as e:
        checks.append(result("speed", False, f"requests failed: {type(e).__name__}: {e}"[:200]))
    if live:
        checks.append(check_shadow(con, name, live_name, online.prefix))
    return {"version": name, "against": live_name, "rules": RULES, "passed": all(c["passed"] for c in checks), "checks": checks}


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    registry, name = Registry(), sys.argv[1]
    try:
        report = run(registry, name)
    except ValueError as e:
        raise SystemExit(f"Refused: {e}")
    registry.check_file(name).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{name} against {report['against'] or 'nothing (first model)'}")
    for c in report["checks"]:
        print(f"  {'PASS' if c['passed'] else 'FAIL'}  {c['name']}: {c['detail']}")
    print("PASSED: safe to promote" if report["passed"] else "BLOCKED")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
