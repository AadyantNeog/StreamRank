"""Simulated viewers who react to recommendations.

Everything here is made up from a model of real data (`taste.py`) plus assumptions. Results show
how methods behave under those assumptions, not how real people would react.

One request goes like this. The viewer watches the list from the top. Each video is a long view or
not, by the taste model's chance, and the watch time is drawn from real watch times for videos of
that length. The reward is minutes watched, counting at most one minute per video. After each video
the viewer may leave, less likely after a good one. Repeating a topic within a list is boring.
"""

from dataclasses import dataclass

import numpy as np
import torch

from streamrank.baselines import PopularityModel
from streamrank.bundle import Bundle
from streamrank.ope_eval import all_outputs
from streamrank.ranker import FeatureStore, Ranker
from streamrank.taste import PATH as TASTE_PATH

CAP_SECONDS = 60
LEAVE = 0.12  # chance of leaving after a video that earned nothing; falls to 0 after a full minute


@dataclass(frozen=True)
class Settings:
    boredom: float = 0.3  # log-odds lost for each video on the same topic already watched in this list
    sharpness: float = 1.0  # how much more (or less) people's likes differ than the taste model says
    new_share: float = 0.0  # share of videos the ranker has never seen
    drift: float = 0.0  # how much each video's appeal wanders per round, in log-odds


class Knowledge:
    """What the recommender knows about every user and video before the simulation starts."""

    def __init__(self, con, bundle: Bundle):
        device = bundle.device
        self.bundle, self.last = bundle, (None, None)
        self.ranker = Ranker(bundle.network, FeatureStore(con, bundle.config, device, bundle.catalogue),
                             bundle.config.tasks, 0.0, 1.0)
        rows = con.execute("""SELECT video_id, max(duration_ms) / 1000 AS s FROM log_random WHERE duration_ms > 0
                              GROUP BY 1 ORDER BY 1""").fetchnumpy()
        self.video_rows = np.searchsorted(bundle.catalogue.video_ids, rows["video_id"])
        self.length = torch.tensor(rows["s"], device=device).float()
        self.popularity = torch.tensor(PopularityModel(con, "count").score(None, rows["video_id"]), device=device).float()
        self.vectors = torch.tensor(bundle.towers.video_vecs[self.video_rows], device=device)
        self.topic = bundle.catalogue.tags[torch.tensor(self.video_rows, device=device), 0]

    def features(self, user_rows: np.ndarray, new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Learner features [user, video, feature], and the M3 score. `new` marks videos nobody has data on."""
        c, videos = self.bundle.catalogue, torch.tensor(self.video_rows, device=self.bundle.device)
        codes = c.v_code
        c.v_code = codes.clone()
        c.v_code[videos[new]] = 0  # the network's code for "unknown video"
        stats = self.ranker.store.stats
        self.ranker.store.stats = stats[-1:].clone()
        self.ranker.store.stats[0, videos[new]] = 0
        dates, self.ranker.store.dates = self.ranker.store.dates, self.ranker.store.dates[-1:]
        try:
            out = all_outputs(self.ranker, user_rows, videos)
        finally:
            c.v_code, self.ranker.store.stats, self.ranker.store.dates = codes, stats, dates
        tower = torch.tensor(self.bundle.towers.user_vecs[user_rows], device=self.bundle.device) @ self.vectors.T
        tower = torch.where(new, tower[:, ~new].mean(1, keepdim=True), tower)
        popularity = torch.where(new, 0, self.popularity).log1p().expand_as(tower)
        length = self.length.log().expand_as(tower)
        columns = [out["long_view"], out["click"], out["watch"], tower, popularity, length, (self.length <= 18).float().expand_as(tower)]
        x = torch.stack([(f - f.mean()) / f.std() for f in columns] + [torch.ones_like(tower)], 2)
        return x, tower + self.bundle.mix * out["long_view"]


class World:
    def __init__(self, knowledge: Knowledge, settings: Settings, users: int, seed: int):
        device = knowledge.bundle.device
        self.settings, self.device = settings, device
        self.rng = torch.Generator(device).manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.user_rows = np.sort(rng.choice(len(knowledge.bundle.catalogue.user_ids), users, replace=False))
        t = torch.load(TASTE_PATH, map_location=device, weights_only=True)
        videos, u = torch.tensor(knowledge.video_rows, device=device), torch.tensor(self.user_rows, device=device)
        logits = t["base"] + t["user_effect"][u, None] + t["video_effect"][videos] + t["user_trait"][u] @ t["video_trait"][videos].T
        habit = t["user_habit"][u] @ t["video_habit"][videos].T
        logits = logits + torch.stack([habit, habit.clamp(min=0) ** 2, habit.clamp(min=0) ** 0.5], -1) @ t["habit_weight"]
        middle = logits.mean(1, keepdim=True)
        self.logits = middle + settings.sharpness * (logits - middle)
        self.topic = knowledge.topic
        group = torch.searchsorted(t["edges"].float().contiguous(), knowledge.length.contiguous(), right=True)
        self.watch = (t["watch"].float().clamp(max=CAP_SECONDS) / CAP_SECONDS)[group]  # [video, long view, point]
        self.mean_reward = self.watch.mean(2)  # [video, long view]
        self.new = torch.tensor(rng.random(len(videos)) < settings.new_share, device=device)
        # The same people and new videos give the same features, whatever method is being tested.
        key = (seed, users, settings.new_share)
        if knowledge.last[0] != key:
            knowledge.last = (None, None)  # free the old ones first
            knowledge.last = (key, knowledge.features(self.user_rows, self.new))
        self.features, self.m3_score = knowledge.last[1]
        self.vectors = knowledge.vectors

    def expected(self) -> torch.Tensor:
        """True average reward for every user and video, before boredom."""
        p = self.logits.sigmoid()
        return p * self.mean_reward[:, 1] + (1 - p) * self.mean_reward[:, 0]

    def react(self, slate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Which videos of each list were watched, and the reward of each."""
        n, k = slate.shape
        rows, draw = torch.arange(n, device=self.device), lambda: torch.rand(n, device=self.device, generator=self.rng)
        topics = self.topic[slate]
        here = torch.ones(n, dtype=torch.bool, device=self.device)
        watched, rewards = torch.zeros(n, k, dtype=torch.bool, device=self.device), torch.zeros(n, k, device=self.device)
        for i in range(k):
            v = slate[:, i]
            repeats = ((topics[:, :i] == topics[:, i:i + 1]) & watched[:, :i]).sum(1)
            liked = draw() < (self.logits[rows, v] - self.settings.boredom * repeats).sigmoid()
            point = (draw() * self.watch.shape[2]).long().clamp(max=self.watch.shape[2] - 1)
            reward = self.watch[v, liked.long(), point]
            watched[:, i], rewards[:, i] = here, torch.where(here, reward, 0)
            here = here & (draw() >= LEAVE * (1 - reward))
        return watched, rewards

    def next_round(self) -> None:
        if self.settings.drift:
            step = torch.randn(self.logits.shape[1], device=self.device, generator=self.rng)
            self.logits = self.logits + self.settings.drift * step
