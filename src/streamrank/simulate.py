"""Experiments with simulated viewers. All results are simulated.

  python -m streamrank.simulate realism      compare simulated values with the estimates from M5
  python -m streamrank.simulate bandits      which way of exploring earns most?
  python -m streamrank.simulate diversity    what does a more varied list cost or gain?

Every method starts from the same models and the same five rounds of data collected by the M3
system, and each run uses the same simulated people for every method.
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from streamrank.bandit import SHORTLIST, Learner, explore, mmr
from streamrank.bundle import Bundle
from streamrank.checks import connect
from streamrank.world import Knowledge, Settings, World

USERS, ROUNDS, WARM_UP, K = 1000, 50, 5, 10
SEEDS = range(8)
WORLDS = {
    "Base": Settings(),
    "No boredom": Settings(boredom=0),
    "Strong boredom": Settings(boredom=1),
    "Sharper tastes": Settings(sharpness=1.5),
    "30% new videos": Settings(new_share=0.3),
    "Changing appeal": Settings(drift=0.1),
}
METHODS = {
    "M3 system, no learning": ("fixed", 0.0), "Greedy": ("greedy", 0.0), "Epsilon 5%": ("greedy", 0.05),
    "Epsilon 20%": ("greedy", 0.20), "Thompson": ("thompson", 0.0), "Knows true tastes": ("oracle", 0.0),  # ranks by true average reward, but ignores boredom
}


def run(world: World, kind: str, epsilon: float = 0.0, relevance: float = 1.0, seed: int = 0) -> dict:
    """Simulate every round. Returns reward per request and other measures, one value per round."""
    rng = torch.Generator(world.device).manual_seed(10_000 + seed)
    learner = Learner(world.features)
    n, rows = len(world.user_rows), torch.arange(len(world.user_rows), device=world.device)
    seen = torch.zeros_like(world.logits, dtype=torch.bool)
    out = {name: [] for name in ("reward", "watched", "topics", "tried")}
    for round_ in range(WARM_UP + ROUNDS):
        if round_ < WARM_UP or kind == "fixed":
            scores = world.m3_score
        elif kind == "oracle":
            scores = world.expected()
        else:
            scores = learner.expected()
        scores = scores.masked_fill(seen, -torch.inf)
        if kind == "thompson" and round_ >= WARM_UP:
            best = scores.topk(SHORTLIST, 1).indices
            scores = torch.full_like(scores, -torch.inf).scatter(1, best, learner.sampled(rng).gather(1, best))
        if round_ >= WARM_UP and relevance < 1:
            slate = mmr(scores, world.vectors, K, relevance)
        else:
            slate = explore(scores, K, epsilon if round_ >= WARM_UP else 0.0, rng)
        watched, reward = world.react(slate)
        u, v = rows[:, None].expand(-1, K)[watched], slate[watched]
        seen[u, v] = True
        if kind in ("greedy", "thompson"):
            learner.update(u, v, reward[watched])
        world.next_round()
        if round_ >= WARM_UP:
            topics = world.topic[slate].sort(1).values
            out["reward"].append(float(reward.sum() / n))
            out["watched"].append(float(watched.sum() / n))
            out["topics"].append(float(1 + (topics[:, 1:] != topics[:, :-1]).sum(1).float().mean()))
            out["tried"].append(float(seen.any(0).float().mean()))
    return {name: np.array(values) for name, values in out.items()}


def interval(x: np.ndarray) -> str:
    """Mean over seeds with a 95% t-interval (8 seeds: 2.365 standard errors)."""
    half = 2.365 * x.std(ddof=1) / np.sqrt(len(x))
    return f"{x.mean():+.3f} [{x.mean() - half:+.3f}, {x.mean() + half:+.3f}]"


def setup() -> Knowledge:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return Knowledge(connect(), Bundle(device=device))


def realism() -> None:
    knowledge = setup()
    world = World(knowledge, Settings(boredom=0), 4000, 0)
    p = world.logits.sigmoid()
    popular = knowledge.popularity.expand_as(p)
    tower = torch.tensor(knowledge.bundle.towers.user_vecs[world.user_rows], device=world.device) @ knowledge.vectors.T
    ranker = (world.m3_score - tower) / knowledge.bundle.mix
    # M5 averages over random impressions, so users with more of them count for more. Do the same.
    counts = connect().execute("SELECT user_id, count(*) AS n FROM log_random GROUP BY 1 ORDER BY 1").fetchnumpy()
    n = counts["n"][np.searchsorted(counts["user_id"], knowledge.bundle.catalogue.user_ids[world.user_rows])]
    n = torch.tensor(n / n.sum(), device=world.device).float()
    print("Long views per 100 picks, simulated people\n\n| Policy | Top 10 | Top 50 | Top 200 |\n|---|---|---|---|")
    print(f"| Random | {100 * n @ p.mean(1):.1f} | | |")
    for name, s in (("Popularity", popular), ("Two-tower", tower), ("Multi-task ranker", ranker),
                    ("Two-tower + multi-task", world.m3_score)):
        print(f"| {name} | " + " | ".join(f"{100 * n @ p.gather(1, s.topk(k, 1).indices).mean(1):.1f}" for k in (10, 50, 200)) + " |")


PROCESSES = 2  # each needs up to about 2.5GB of GPU memory


def run_all(world_name: str, versions: dict) -> dict:
    """Every version with every seed. Each version is the arguments for `run` after the world."""
    knowledge, out = setup(), {version: [] for version in versions}
    for seed in SEEDS:
        for version, args in versions.items():
            out[version].append(run(World(knowledge, WORLDS[world_name], USERS, seed), *args, seed=seed))
        torch.cuda.empty_cache()
    return out


def bandit_world(name: str) -> dict:
    return run_all(name, METHODS)


def bandits() -> None:
    print(f"Minutes watched per request, {ROUNDS} rounds of {USERS} requests, mean of {len(SEEDS)} runs\n")
    print("| World | Method | Minutes | Minus greedy [95% interval] | Last 10 rounds | Minus greedy [95% interval] | Videos watched | Catalogue tried |")
    print("|---|---|---|---|---|---|---|---|")
    with ProcessPoolExecutor(max_workers=PROCESSES) as pool:
        results = dict(zip(WORLDS, pool.map(bandit_world, WORLDS)))
    for world_name, runs in results.items():
        reward = {m: np.array([r["reward"].mean() for r in rs]) for m, rs in runs.items()}
        last = {m: np.array([r["reward"][-10:].mean() for r in rs]) for m, rs in runs.items()}
        for m, rs in runs.items():
            gap = lambda x: "" if m == "Greedy" else interval(x[m] - x["Greedy"])
            print(f"| {world_name} | {m} | {reward[m].mean():.3f} | {gap(reward)} | {last[m].mean():.3f} | {gap(last)} | "
                  f"{np.mean([r['watched'].mean() for r in rs]):.2f} | {100 * np.mean([r['tried'][-1] for r in rs]):.0f}% |", flush=True)


RELEVANCE = (1.0, 0.9, 0.7, 0.5, 0.3)


def diversity_world(name: str) -> dict:
    return run_all(name, {w: ("greedy", 0.0, w) for w in RELEVANCE})


def diversity() -> None:
    print(f"Greedy learner with MMR, mean of {len(SEEDS)} runs\n")
    print("| World | Relevance weight | Minutes | Minus plain ranking [95% interval] | Topics per list | Videos watched |\n|---|---|---|---|---|---|")
    names = ("No boredom", "Base", "Strong boredom")
    with ProcessPoolExecutor(max_workers=PROCESSES) as pool:
        results = dict(zip(names, pool.map(diversity_world, names)))
    for world_name, runs in results.items():
        base = np.array([r["reward"].mean() for r in runs[1.0]])
        for relevance, rs in runs.items():
            reward = np.array([r["reward"].mean() for r in rs])
            print(f"| {world_name} | {relevance} | {reward.mean():.3f} | {'' if relevance == 1 else interval(reward - base)} | "
                  f"{np.mean([r['topics'].mean() for r in rs]):.2f} | {np.mean([r['watched'].mean() for r in rs]):.2f} |", flush=True)


if __name__ == "__main__":
    steps = {"realism": realism, "bandits": bandits, "diversity": diversity}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    steps[sys.argv[1]]()
