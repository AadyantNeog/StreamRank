import numpy as np
import pytest

from streamrank.ann import exact_top, recall
from streamrank.two_tower import VectorModel


def test_recall_accepts_equally_good_answers():
    best = np.array([3.0, 2.0, 1.0])
    assert recall(np.array([3.0, 2.0, 1.0]), best) == 1
    assert recall(np.array([3.0, 1.0, 0.5]), best) == pytest.approx(2 / 3)
    assert recall(np.array([3.0]), best) == pytest.approx(1 / 3)  # too few results counts against it


def test_exact_top_matches_sorting():
    rng = np.random.default_rng(0)
    model = VectorModel(np.arange(60), rng.normal(size=(60, 8)).astype(np.float32),
                        np.arange(500), rng.normal(size=(500, 8)).astype(np.float32))
    want = -np.sort(-(model.user_vecs @ model.video_vecs.T), axis=1)[:, :7]
    assert exact_top(model, 7) == pytest.approx(want, rel=1e-4)
