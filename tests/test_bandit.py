import numpy as np
import pytest
import torch

from streamrank.bandit import SHORTLIST, Learner, explore, mmr
from streamrank.world import LEAVE, Settings, World


def generator(seed=0):
    return torch.Generator().manual_seed(seed)


def problem(users=80, videos=60, seed=0):
    g = generator(seed)
    x = torch.randn(users, videos, 3, generator=g)
    x[:, :, 2] = 1
    weight, offset = torch.tensor([0.2, -0.1, 0.5]), 0.15 * torch.randn(videos, generator=g)
    return x, weight, offset, x @ weight + offset, g


def test_learner_recovers_weights_and_video_offsets():
    x, weight, offset, truth, g = problem()
    learner = Learner(x)
    for _ in range(10):
        u, v = torch.randint(80, (1500,), generator=g), torch.randint(60, (1500,), generator=g)
        learner.update(u, v, truth[u, v] + 0.3 * torch.randn(1500, generator=g))
    assert learner.weight[:2] == pytest.approx(weight[:2], abs=0.02)
    assert np.corrcoef(learner.offset, offset)[0, 1] > 0.98
    assert learner.noise == pytest.approx(0.09, rel=0.1)
    assert learner.spread**0.5 == pytest.approx(0.15, rel=0.25)


def test_uncertainty_matches_real_errors_and_shrinks_with_data():
    """About 95% of true offsets should be within 2 standard deviations, and rarely shown videos stay uncertain."""
    inside = []
    for seed in range(10):
        x, _, offset, truth, g = problem(seed=seed)
        learner = Learner(x)
        v = torch.randint(60, (3000,), generator=g)
        v = torch.where(v < 20, v, v % 5)  # videos 20 and up are never shown
        u = torch.randint(80, (3000,), generator=g)
        learner.update(u, v, truth[u, v] + 0.3 * torch.randn(3000, generator=g), sweeps=20)
        centred = offset - (offset[:20] - learner.offset[:20]).mean()  # the constant feature can absorb a shift
        inside.append(((learner.offset[:20] - centred[:20]).abs() < 2 * learner.offset_var[:20].sqrt()).float().mean())
        assert learner.offset_var[20:].min() > 5 * learner.offset_var[:5].max()
    assert 0.85 < np.mean(inside) <= 1


def test_thompson_draws_have_the_right_centre_and_spread():
    x, _, _, truth, g = problem()
    learner = Learner(x)
    u, v = torch.randint(80, (500,), generator=g), torch.randint(60, (500,), generator=g)
    learner.update(u, v, truth[u, v])
    draws = torch.stack([learner.sampled(g) for _ in range(3000)])
    spread = ((x @ learner.weight_cov * x).sum(2) + learner.offset_var).sqrt()
    assert draws.mean(0) == pytest.approx(learner.expected(), abs=0.02)
    assert (draws.std(0) / spread).mean() == pytest.approx(1, abs=0.02)


def test_explore_swaps_the_right_share_and_never_repeats():
    scores = torch.rand(400, 2000, generator=generator())
    best = scores.topk(10, 1).indices
    assert (explore(scores, 10, 0.0, generator()) == best).all()
    slate = explore(scores, 10, 0.3, generator(1))
    assert (slate != best).float().mean() == pytest.approx(0.3, abs=0.03)
    assert all(len(set(s)) == 10 for s in slate.tolist())
    assert (scores.gather(1, slate) >= scores.topk(SHORTLIST, 1).values[:, -1:]).all()


def test_mmr_trades_score_for_variety():
    vectors = torch.zeros(200, 2)
    vectors[:, 0], vectors[100:, 0], vectors[100:, 1] = 1, 0, 1  # two groups of identical videos
    scores = torch.linspace(1, 0, 200)[None]  # group one always scores higher
    scores[0, 100:110] = 0.9
    assert mmr(scores, vectors, 4, 1.0).tolist() == [[0, 1, 2, 3]]
    mixed = mmr(scores, vectors, 4, 0.5)[0].tolist()
    assert mixed[0] == 0 and 100 <= mixed[1] < 110 and len(set(mixed)) == 4


class Tiny(World):
    """A world with chosen numbers instead of real data."""

    def __init__(self, chance, settings=Settings(), users=20_000):
        self.settings, self.device, self.rng = settings, "cpu", generator()
        self.logits = torch.logit(torch.tensor(chance)).expand(users, -1).clone()
        self.topic = torch.tensor([1, 1, 2])
        self.watch = torch.tensor([[0.0, 0.0], [0.5, 1.0]]).expand(3, 2, 2)  # a long view earns 0.75 on average
        self.mean_reward = self.watch.mean(2)


def test_reactions_match_the_expected_reward():
    world = Tiny([0.2, 0.4, 0.8], Settings(boredom=0))
    slate = torch.tensor([[2, 0, 1]]).expand(20_000, -1)
    watched, reward = world.react(slate)
    assert watched[:, 0].all() and (reward[~watched] == 0).all()
    assert reward[:, 0].mean() == pytest.approx(world.expected()[0, 2].item(), abs=0.01)
    assert (watched[:, 1:].int().diff(dim=1) <= 0).all()  # nobody comes back after leaving
    assert watched[:, 1].float().mean() == pytest.approx(1 - LEAVE * (1 - 0.8 * 0.75), abs=0.01)


def test_boredom_only_lowers_repeated_topics():
    slate = torch.tensor([[0, 1, 2]]).expand(20_000, -1)
    means = {}
    for boredom in (0.0, 2.0):
        watched, reward = Tiny([0.5, 0.5, 0.5], Settings(boredom=boredom)).react(slate)
        means[boredom] = [reward[watched[:, i], i].mean().item() for i in range(3)]
    assert means[2.0][1] < 0.4 * means[0.0][1]
    assert means[2.0][0] == pytest.approx(means[0.0][0], abs=0.02)
    assert means[2.0][2] == pytest.approx(means[0.0][2], abs=0.02)
