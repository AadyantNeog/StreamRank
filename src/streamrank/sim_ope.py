"""Do M5's estimators give the right answer? In a simulator we can check.

Run with: python -m streamrank.sim_ope
Each repeat simulates a log the size of the real tuning slice, estimates several policies from it,
and compares the estimates with their exact simulated values. All results are simulated.
"""

import numpy as np
import torch

from streamrank.checks import connect
from streamrank.metrics import fit_logistic
from streamrank.ope import ESTIMATORS, MIN_EFFECTIVE_ROWS, Evaluator, effective_rows
from streamrank.simulate import setup
from streamrank.world import Settings, World

PEOPLE, USERS, ROWS, REPEATS = 4000, 18_700, 276_000, 200
HIDDEN, HIDDEN_AMONG = 0.11, 200  # M5: about 11% of the best matches could not be shown


class LogMaker:
    """Random impressions of simulated people, with the same spread of impressions per person as real ones."""

    def __init__(self, world: World, counts: np.ndarray, seed: int):
        self.world, self.rng, self.counts = world, np.random.default_rng(seed), counts
        self.chance, self.videos = world.logits.sigmoid(), world.logits.shape[1]

    def draw(self, hidden: torch.Tensor | None = None):
        """Person index, a unique id per drawn user, video, and whether it was a long view."""
        person = self.rng.integers(0, len(self.counts), USERS)
        n = self.counts[person]
        user = np.repeat(np.arange(USERS), n)
        p = torch.tensor(np.repeat(person, n), device=self.world.device)
        roll = lambda: torch.rand(len(p), device=p.device, generator=self.world.rng)
        v = (roll() * self.videos).long().clamp(max=self.videos - 1)
        while hidden is not None and (bad := hidden[p, v]).any():  # hidden videos are replaced by another draw
            v = torch.where(bad, (roll() * self.videos).long().clamp(max=self.videos - 1), v)
        return p, user, v, (roll() < self.chance[p, v]).double()


def main() -> None:
    knowledge = setup()
    world = World(knowledge, Settings(boredom=0), PEOPLE, 0)
    real = connect().execute(
        "SELECT user_id, count(*) AS n FROM log_random WHERE date <= 20220428 GROUP BY 1 ORDER BY 1").fetchnumpy()["n"]
    counts = np.random.default_rng(1).choice(real, PEOPLE)
    counts = np.maximum(1, np.round(counts * ROWS / USERS / counts.mean())).astype(int)
    maker, share = LogMaker(world, counts, 2), torch.tensor(counts / counts.sum(), device=world.device)

    # A reward model of realistic quality: fitted on one separate simulated log, from the M3 models' outputs.
    p, _, v, y = maker.draw()
    x = world.features[p, v].double().cpu().numpy()
    w = torch.tensor(fit_logistic(x, y.cpu().numpy(), np.zeros(x.shape[1])), device=world.device).float()
    model = (world.features @ w).sigmoid()

    scores = {"Popularity": knowledge.popularity.expand_as(world.logits), "M3 system": world.m3_score}
    policies = {(n, k): s.topk(k, 1).indices for n, s in scores.items() for k in (10, 50)}
    best = world.m3_score.topk(HIDDEN_AMONG, 1).indices
    hidden = torch.zeros_like(world.logits, dtype=torch.bool).scatter(
        1, best, torch.rand(best.shape, device=world.device, generator=world.rng) < HIDDEN)

    print(f"Simulated logs of {counts.mean() * USERS:,.0f} random impressions, {REPEATS} repeats. Long views per 100 picks\n")
    print("| Situation | Policy | True value | Effective rows | " + " | ".join(
        f"{e}: average error, typical error, truth inside" for e in ESTIMATORS) + " |\n|" + "---|" * (4 + len(ESTIMATORS)))
    for situation, mask in (("Chances are right", None), ("App skips some best matches", hidden)):
        errors = {key: {e: [] for e in ESTIMATORS} for key in policies}
        inside, rows = {key: {e: 0 for e in ESTIMATORS} for key in policies}, {key: [] for key in policies}
        member = {key: torch.zeros_like(hidden).scatter(1, top, True) for key, top in policies.items()}
        truth = {key: float(share @ world.logits.sigmoid().gather(1, top).mean(1).double()) for key, top in policies.items()}
        expected = {key: model.gather(1, top).mean(1).double() for key, top in policies.items()}
        for r in range(REPEATS):
            p, user, v, y = maker.draw(mask)
            evaluator, y = Evaluator(user, reps=200, seed=r), y.cpu().numpy()
            guess = model[p, v].double().cpu().numpy()
            for key in policies:
                weight = (member[key][p, v].double() * maker.videos / key[1]).cpu().numpy()
                rows[key].append(effective_rows(weight))
                for e, est in evaluator.estimate(weight, y, guess, expected[key][p].cpu().numpy()).items():
                    errors[key][e].append(100 * (est.value - truth[key]))
                    inside[key][e] += est.low <= truth[key] <= est.high
        for key in policies:
            cells = [f"{np.mean(x):+.2f}, {np.sqrt(np.mean(np.square(x))):.2f}, {100 * inside[key][e] / REPEATS:.0f}%"
                     for e, x in errors[key].items()]
            print(f"| {situation} | {key[0]}, top {key[1]} | {100 * truth[key]:.2f} | {np.mean(rows[key]):,.0f} | "
                  + " | ".join(cells) + " |", flush=True)

    print("\nSingle-video estimates against whole lists: long views per 100 videos watched\n")
    print("| Boredom | Estimated from single videos | Really happens in a list of 10 |\n|---|---|---|")
    slate = world.m3_score.topk(10, 1).indices
    single = 100 * float(world.logits.sigmoid().gather(1, slate).mean())
    for boredom in (0.0, 0.3, 1.0):
        world.settings = Settings(boredom=boredom)
        topics, logits = world.topic[slate], world.logits.gather(1, slate)
        # Everyone sees all ten here, so that only boredom differs.
        repeats = torch.stack([(topics[:, :i] == topics[:, i:i + 1]).sum(1) for i in range(10)], 1)
        print(f"| {boredom} | {single:.2f} | {100 * float((logits - boredom * repeats).sigmoid().mean()):.2f} |")

    print("\nHow far do the live API's logs go? It explores only the last of 10 slots, 10% of the time, among 491 videos.\n")
    print("| Policy to evaluate for that slot | Requests for 500 effective rows |\n|---|---|")
    for k in (1, 10, 50):  # evenly from k of the 491, not counting the API's own pick
        print(f"| {'Always one other video' if k == 1 else f'Evenly from {k} other videos'} | "
              f"{MIN_EFFECTIVE_ROWS / (0.1 * k / 491):,.0f} |")


if __name__ == "__main__":
    main()
