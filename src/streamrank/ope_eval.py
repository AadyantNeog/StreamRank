"""Estimate the value of the M3 rankers from KuaiRand's random impressions.

  python -m streamrank.ope_eval tune     develop on the tuning slice
  python -m streamrank.ope_eval test     follow-up on the test slice, which M3 has already used

Add a number to use models from another training run, e.g. `test 1`. The default is 0.

  python -m streamrank.ope_eval summary  average the test slice over training runs 0, 1 and 2

Each random slot was filled evenly from the videos that were still in the pool, had a duration
(others are left out everywhere) and had not been shown to the user before. So the chance of a
logged video is 1 / (number of such videos), and new policies may only pick from the same set.

A policy "top k" picks evenly from the k eligible videos its model scores highest. The value of
a policy is the average reward per random slot if it had filled that slot instead.

Decided on the tuning slice, before running the test slice: SNDR is the main estimate, and IPS is
shown as a lower bound. The average weight is 0.88 to 0.97 instead of 1, so the app must have
skipped some of the best matches for a reason we cannot see (docs/M5_RESULTS.md).
"""

import json
import sys
from dataclasses import dataclass, replace

import numpy as np
import torch

from streamrank.baselines import PopularityModel
from streamrank.checks import connect
from streamrank.data import create_all_events, load_eval
from streamrank.metrics import fit_logistic
from streamrank.ope import ESTIMATORS, Estimate, Evaluator, effective_rows, usable
from streamrank.rank_eval import CHOICES, RANKERS
from streamrank.ranker import MAIN_FEED, Ranker, train_ranker
from streamrank.two_tower import Config, VectorModel, train

TOP = (10, 50, 200)
MAIN = "SNDR"
OUTCOMES = ("long_view", "click", "watch_s")
MULTI = "Multi-task, shared layer"
POLICIES = ("Popularity", "Two-tower", "Click ranker", "Multi-task ranker", "Two-tower + multi-task")
PAIRS = (("Two-tower", "Popularity"), ("Two-tower + multi-task", "Popularity"),
         ("Two-tower + multi-task", "Two-tower"), ("Multi-task ranker", "Click ranker"))


@dataclass
class Rows:
    """One entry per usable random impression."""

    user_id: np.ndarray
    video_row: np.ndarray
    date: np.ndarray
    rewards: dict[str, np.ndarray]
    eligible: np.ndarray  # number of videos the slot could have been filled with
    weight: dict[tuple[str, int], np.ndarray]
    predicted: dict[str, np.ndarray]  # reward model for the logged video
    policy_predicted: dict[tuple[str, int, str], np.ndarray]
    dropped: int  # rows whose video was not eligible by our own rules


class RewardModel:
    """Expected reward from the ranker's outputs, the two-tower score and popularity.

    It is fitted on random impressions from the tuning slice. When that is also the slice being
    evaluated, users are split in two, and each half uses a fit from the other half.
    """

    def __init__(self, con, same_slice: bool, ranker: Ranker, towers: VectorModel, popularity: PopularityModel):
        t = load_eval(con, "tune")
        p, half = ranker.predict(t.user_id, t.video_id), t.user_id % 2
        logit = lambda q: np.log(q / (1 - q))
        x = np.stack(self.features(
            logit(p["long_view"]), logit(p["click"]), p["watch"], towers.score(t.user_id, t.video_id),
            np.log1p(popularity.score(t.user_id, t.video_id)), np.exp,
        ), 1).astype(float)
        self.center, self.scale = x.mean(0), np.where(x.std(0) > 0, x.std(0), 1)
        x = np.c_[(x - self.center) / self.scale, np.ones(len(x))]
        self.fits = {}
        for part in (0, 1):
            use = half != part if same_slice else np.ones(len(half), bool)
            start = np.zeros(x.shape[1])
            self.fits[part] = {
                "long_view": fit_logistic(x[use], t.long_view[use], start),
                "click": fit_logistic(x[use], t.click[use], start),
                "watch_s": np.linalg.lstsq(x[use], t.watch_s[use], rcond=None)[0],
            }

    @staticmethod
    def features(long_view, click, watch, tower, log_popularity, exp) -> list:
        return [long_view, click, watch, tower, log_popularity, exp(watch)]

    def __call__(self, outcome: str, features: list[torch.Tensor], user_ids: np.ndarray) -> torch.Tensor:
        """Each feature has one row per user and one column per video."""
        fits = np.stack([self.fits[int(u) % 2][outcome] for u in user_ids])
        fits = torch.tensor(fits, dtype=torch.float32, device=features[0].device)[:, :, None]
        total = fits[:, -1].expand_as(features[0]).clone()
        for i, x in enumerate(features):
            total += fits[:, i] * (x - self.center[i]) / self.scale[i]
        return total if outcome == "watch_s" else total.sigmoid()


@torch.no_grad()
def all_outputs(ranker: Ranker, user_rows: np.ndarray, video_rows: torch.Tensor) -> dict[str, torch.Tensor]:
    """Raw network outputs for every pair of these users and videos."""
    store, device, n = ranker.store, ranker.store.device, len(video_rows)
    ranker.network.eval()
    history = torch.tensor(store.history_rows(user_rows, None), device=device)
    u = torch.tensor(user_rows, device=device).repeat_interleave(n)
    v, h = video_rows.repeat(len(user_rows)), history.repeat_interleave(n, 0)
    day, tab = torch.full_like(u, len(store.dates) - 1), torch.full_like(u, MAIN_FEED)
    parts = [ranker.network(*store.inputs(u[i], v[i], day[i], tab[i], h[i]))
             for i in torch.arange(len(u), device=device).split(262_144)]
    return {t: torch.cat(c).view(len(user_rows), n) for t, c in zip(ranker.tasks, zip(*parts))}


def collect(con, slice_name: str, seed: int = 0, users_per_batch: int = 32) -> Rows:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    choices, lists = json.loads(CHOICES.read_text()), load_eval(con, slice_name)
    towers = train(con, Config(seed=seed))
    rankers = {n: train_ranker(con, replace(RANKERS[n], seed=seed, epochs=choices[n]["epochs"]))
               for n in ("Click only", MULTI)}
    multi, mix = rankers[MULTI], choices[MULTI]["two_tower_mix"]
    popularity = PopularityModel(con, "count")
    model = RewardModel(con, slice_name == "tune", multi, towers, popularity)

    # The pool: videos with a duration, until the last day they were shown at random.
    pool = con.execute("""
        SELECT video_id, max(date) AS last_date FROM log_random WHERE duration_ms > 0
        GROUP BY 1 ORDER BY 1""").fetchnumpy()
    all_rows = np.searchsorted(multi.store.video_ids, pool["video_id"])
    video_rows = torch.tensor(all_rows, device=device)
    last_date = torch.tensor(pool["last_date"], device=device)
    popular = torch.tensor(popularity.score(None, pool["video_id"]), device=device).float()
    tower_videos = torch.tensor(towers.video_vecs[all_rows], device=device)
    # When each user was first shown each pool video, in any log.
    first = con.execute(f"""
        SELECT user_id, video_id, min(time_ms) AS t FROM {create_all_events(con)}
        WHERE video_id IN (SELECT video_id FROM log_random WHERE duration_ms > 0) GROUP BY 1, 2 ORDER BY 1""").fetchnumpy()
    first_video = np.searchsorted(pool["video_id"], first["video_id"])

    n = len(lists.user_id)
    action = torch.tensor(np.searchsorted(pool["video_id"], lists.video_id), device=device)
    dates, times = torch.tensor(lists.date, device=device), torch.tensor(lists.time_ms, device=device)
    zeros = lambda: torch.zeros(n, device=device)
    weight = {(p, k): zeros() for p in POLICIES for k in TOP}
    policy_predicted = {(p, k, o): zeros() for p in POLICIES for k in TOP for o in OUTCOMES}
    predicted, eligible, allowed = {o: zeros() for o in OUTCOMES}, zeros(), zeros()

    users, starts = np.unique(lists.user_id, return_index=True)
    ends = np.r_[starts[1:], n]
    for b in range(0, len(users), users_per_batch):
        batch = users[b:b + users_per_batch]
        user_rows = np.searchsorted(multi.store.user_ids, batch)
        seen_at = torch.full((len(batch), len(all_rows)), torch.iinfo(torch.int64).max, device=device)
        lo, hi = np.searchsorted(first["user_id"], batch[0]), np.searchsorted(first["user_id"], batch[-1], "right")
        mine = lo + np.flatnonzero(np.isin(first["user_id"][lo:hi], batch))
        seen_at[torch.tensor(np.searchsorted(batch, first["user_id"][mine]), device=device),
                torch.tensor(first_video[mine], device=device)] = torch.tensor(first["t"][mine], device=device)

        out = all_outputs(multi, user_rows, video_rows)
        tower = torch.tensor(towers.user_vecs[user_rows], device=device) @ tower_videos.T
        scores = dict(zip(POLICIES, (
            popular.expand(len(batch), -1), tower, all_outputs(rankers["Click only"], user_rows, video_rows)["click"],
            out["long_view"], tower + mix * out["long_view"],
        )))
        features = model.features(
            out["long_view"], out["click"], out["watch"] * multi.watch_std + multi.watch_mean, tower,
            popular.log1p().expand(len(batch), -1), torch.exp)
        reward = {o: model(o, features, batch) for o in OUTCOMES}

        first_row, last_row = starts[b], ends[min(b + users_per_batch, len(users)) - 1]
        owner = torch.tensor(np.searchsorted(batch, lists.user_id[first_row:last_row]), device=device)
        for part in torch.arange(first_row, last_row, device=device).split(1024):
            u, a = owner[part - first_row], action[part]
            can = (last_date[None] >= dates[part, None]) & (seen_at[u] >= times[part, None])
            count = can.sum(1).float()
            eligible[part], allowed[part] = count, can.gather(1, a[:, None])[:, 0].float()
            for o in OUTCOMES:
                predicted[o][part] = reward[o][u, a]
            for p, s in scores.items():
                best = s[u].masked_fill(~can, -torch.inf).topk(max(TOP), 1).indices
                for k in TOP:
                    weight[p, k][part] = (best[:, :k] == a[:, None]).any(1) * count / k
                    for o in OUTCOMES:
                        policy_predicted[p, k, o][part] = reward[o][u[:, None], best[:, :k]].mean(1)

    keep = allowed.bool().cpu().numpy()
    take = lambda x: x.cpu().numpy()[keep].astype(np.float64)
    return Rows(
        lists.user_id[keep], action.cpu().numpy()[keep], lists.date[keep],
        {o: getattr(lists, o)[keep].astype(np.float64) for o in OUTCOMES}, take(eligible),
        {k: take(x) for k, x in weight.items()}, {k: take(x) for k, x in predicted.items()},
        {k: take(x) for k, x in policy_predicted.items()}, int((~keep).sum()),
    )


def show(e, scale: float, sign: str = "") -> str:
    return f"{scale * e.value:{sign}.2f} [{scale * e.low:{sign}.2f}, {scale * e.high:{sign}.2f}]"


def report(slice_name: str, seed: int = 0) -> None:
    con = connect()
    rows = collect(con, slice_name, seed)
    ev = Evaluator(rows.user_id)
    print(f"{slice_name} slice, training run {seed}: {ev.rows:,} random impressions, {ev.users:,} users. Left out {rows.dropped} whose video "
          f"we believed could not be shown. Eligible videos per slot: median {np.median(rows.eligible):,.0f}")
    print("Average reward of a random video: " + ", ".join(f"{o} {r.mean():.4f}" for o, r in rows.rewards.items()))

    results = {}
    print("\nLong views per 100 videos picked [95% interval]\n")
    print("| Policy | Matched rows | Effective rows | Mean weight | " + " | ".join(ESTIMATORS) + " | Usable |")
    print("|" + "---|" * (5 + len(ESTIMATORS)))
    for k in TOP:
        for p in POLICIES:
            w = rows.weight[p, k]
            for o in OUTCOMES:
                results[p, k, o] = ev.estimate(w, rows.rewards[o], rows.predicted[o], rows.policy_predicted[p, k, o])
            r = results[p, k, "long_view"]
            print(f"| {p}, top {k} | {(w > 0).sum():,} | {effective_rows(w):,.0f} | {w.mean():.3f} | "
                  + " | ".join(show(r[e], 100) for e in ESTIMATORS)
                  + f" | {'yes' if usable(r[MAIN], w) else 'no'} |")

    print(f"\nOther outcomes, {MAIN}\n\n| Policy | Clicks per 100 | usable | Watch seconds | usable |\n|---|---|---|---|---|")
    for k in TOP:
        for p in POLICIES:
            c, s, w = results[p, k, "click"][MAIN], results[p, k, "watch_s"][MAIN], rows.weight[p, k]
            print(f"| {p}, top {k} | {show(c, 100)} | {'yes' if usable(c, w) else 'no'} | {show(s, 1)} | "
                  f"{'yes' if usable(s, w) else 'no'} |")

    print(f"\nDifferences, {MAIN} (long views and clicks per 100, watch in seconds)\n")
    print("| Comparison | Long views | Clicks | Watch |\n|---|---|---|---|")
    for k in TOP:
        for a, b in PAIRS:
            d = {o: results[a, k, o][MAIN].minus(results[b, k, o][MAIN]) for o in OUTCOMES}
            print(f"| {a} - {b}, top {k} | {show(d['long_view'], 100, '+')} | {show(d['click'], 100, '+')} | "
                  f"{show(d['watch_s'], 1, '+')} |")
    np.savez_compressed(CHOICES.parents[1] / "data" / "models" / f"ope_{slice_name}_{seed}.npz",
                        user_id=rows.user_id, video_row=rows.video_row, date=rows.date, eligible=rows.eligible,
                        **{f"r|{o}": x for o, x in rows.rewards.items()},
                        **{f"q|{o}": x for o, x in rows.predicted.items()},
                        **{f"w|{p}|{k}": x for (p, k), x in rows.weight.items()},
                        **{f"d|{p}|{k}|{o}": x for (p, k, o), x in rows.policy_predicted.items()})


def summary(slice_name: str = "test", seeds=(0, 1, 2)) -> None:
    """Averages over training runs. Every run is resampled with the same users, so intervals stay valid."""
    con = connect()
    lengths = con.execute("""SELECT max(duration_ms) / 1000 AS s FROM log_random WHERE duration_ms > 0
                             GROUP BY video_id ORDER BY video_id""").fetchnumpy()["s"]
    runs = [np.load(CHOICES.parents[1] / "data" / "models" / f"ope_{slice_name}_{s}.npz") for s in seeds]
    ev, values = Evaluator(runs[0]["user_id"]), {}
    if any((r["video_row"] != runs[0]["video_row"]).any() for r in runs):
        raise ValueError("the runs do not cover the same impressions")
    print(f"{slice_name} slice, {len(seeds)} training runs, {MAIN}\n")
    print("| Policy | Long views per 100 | Lower bound (IPS) | Clicks per 100 | Watch seconds | Mean weight | 18s or shorter |")
    print("|---|---|---|---|---|---|---|")
    for k in TOP:
        for p in POLICIES:
            weights = [r[f"w|{p}|{k}"] for r in runs]
            low = []
            for o in OUTCOMES:
                each = [ev.estimate(w, r[f"r|{o}"], r[f"q|{o}"], r[f"d|{p}|{k}|{o}"]) for w, r in zip(weights, runs)]
                values[p, k, o] = each
                if o == "long_view":
                    low = mean_of([e["IPS"] for e in each])
            main = {o: mean_of([e[MAIN] for e in values[p, k, o]]) for o in OUTCOMES}
            short = np.mean([np.average(lengths[r["video_row"]] <= 18, weights=w) for w, r in zip(weights, runs)])
            print(f"| {p}, top {k} | {show(main['long_view'], 100)} | {100 * low.value:.2f} | {show(main['click'], 100)} | "
                  f"{show(main['watch_s'], 1)} | {np.mean([w.mean() for w in weights]):.3f} | {100 * short:.0f}% |")
    print("\n| Difference | Long views | each run | Clicks | each run | Watch | each run |\n|---|---|---|---|---|---|---|")
    for k in TOP:
        for a, b in PAIRS:
            cells = []
            for o, scale in zip(OUTCOMES, (100, 100, 1)):
                each = [x[MAIN].minus(y[MAIN]) for x, y in zip(values[a, k, o], values[b, k, o])]
                cells += [show(mean_of(each), scale, "+"), ", ".join(f"{scale * e.value:+.1f}" for e in each)]
            print(f"| {a} - {b}, top {k} | " + " | ".join(cells) + " |")


def mean_of(estimates: list[Estimate]) -> Estimate:
    draws = np.mean([e.draws for e in estimates], axis=0)
    low, high = np.quantile(draws, [0.025, 0.975])
    return Estimate(float(np.mean([e.value for e in estimates])), float(low), float(high), draws)


if __name__ == "__main__":
    if sys.argv[1:] == ["summary"]:
        summary()
        raise SystemExit
    if len(sys.argv) not in (2, 3) or sys.argv[1] not in ("tune", "test"):
        raise SystemExit(__doc__)
    report(sys.argv[1], int(sys.argv[2]) if len(sys.argv) == 3 else 0)
