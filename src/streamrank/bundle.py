"""Everything the live service needs, saved as one versioned file.

  python -m streamrank.bundle [SEED]    train both stages on data up to 21 April and save them

Then add the file to the registry (streamrank.registry), which also loads its videos into Qdrant.
"""

import hashlib
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from streamrank.checks import connect
from streamrank.data import load_eval
from streamrank.metrics import fit_platt
from streamrank.prepare import ROOT
from streamrank.rank_eval import CHOICES, RANKERS
from streamrank.ranker import Catalogue, Network, RankConfig, train_ranker
from streamrank.two_tower import Config, VectorModel, train

PATH = ROOT / "data" / "models" / "service_pure.pt"
RANKER = "Multi-task, shared layer"  # as good as MMoE in M3, and simpler
CATALOGUE_FIELDS = ("user_ids", "video_ids", "u_code", "v_code", "u_feat", "v_feat", "tags", "sizes", "n_tags")


def build(path: Path = PATH, seed: int = 0) -> None:
    con = connect()
    tower = train(con, Config(seed=seed))
    cfg = replace(RANKERS[RANKER], seed=seed, epochs=json.loads(CHOICES.read_text())[RANKER]["epochs"])
    ranker = train_ranker(con, cfg)
    tuning = load_eval(con, "tune")
    p = ranker.predict(tuning.user_id, tuning.video_id)
    catalogue = {f: getattr(ranker.store.catalogue, f) for f in CATALOGUE_FIELDS}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "config": asdict(cfg),
        "network": {k: v.cpu() for k, v in ranker.network.state_dict().items()},
        "catalogue": {k: v.cpu() if torch.is_tensor(v) else torch.tensor(v) if isinstance(v, np.ndarray) else v
                      for k, v in catalogue.items()},
        "two_tower_mix": json.loads(CHOICES.read_text())[RANKER]["two_tower_mix"],
        "platt": {t: fit_platt(p[t], getattr(tuning, t)) for t in ("click", "long_view")},
        "user_vecs": torch.tensor(tower.user_vecs), "video_vecs": torch.tensor(tower.video_vecs),
    }, path)
    print(f"saved {path}, version {version(path)}")


def version(path: Path = PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:10]


class Bundle:
    def __init__(self, path: Path = PATH, device: str = "cpu"):
        data = torch.load(path, map_location=device, weights_only=True)
        self.version, self.device = version(path), device
        self.config = RankConfig(**(data["config"] | {"tasks": tuple(data["config"]["tasks"])}))
        self.catalogue = Catalogue.__new__(Catalogue)
        self.catalogue.__dict__.update(data["catalogue"])
        c = self.catalogue
        c.user_ids, c.video_ids = c.user_ids.cpu().numpy(), c.video_ids.cpu().numpy()
        weights = data["network"]
        self.network = Network(
            self.config, len(weights["user_emb.weight"]), len(weights["video_emb.weight"]), c.sizes, c.n_tags,
            n_tabs=len(weights["tab_emb.weight"]),
        ).to(device)
        self.network.load_state_dict(weights)
        self.network.eval()
        self.mix, self.platt = data["two_tower_mix"], data["platt"]
        self.towers = VectorModel(c.user_ids, data["user_vecs"].cpu().numpy(), c.video_ids, data["video_vecs"].cpu().numpy())

    @torch.inference_mode()
    def long_view_logits(self, user_row: int, video_rows: np.ndarray, history: np.ndarray, stats: np.ndarray) -> np.ndarray:
        """Ranker scores for one user and many videos. `history` holds video rows, newest first."""
        from streamrank.ranker import MAIN_FEED

        n, c = len(video_rows), self.catalogue
        codes = torch.zeros(self.config.history, dtype=torch.long, device=self.device)
        codes[:len(history)] = c.v_code[torch.as_tensor(history, dtype=torch.long, device=self.device)]
        inputs = c.inputs(
            torch.full((n,), user_row, device=self.device), torch.as_tensor(video_rows, device=self.device),
            torch.full((n,), MAIN_FEED, device=self.device), codes.expand(n, -1),
            torch.as_tensor(stats, device=self.device),
        )
        return self.network(*inputs)[self.config.tasks.index("long_view")].cpu().numpy()


def index(path: Path = PATH) -> None:
    from qdrant_client import QdrantClient, models

    bundle = Bundle(path)
    db, name, vectors = QdrantClient("127.0.0.1", grpc_port=6334, prefer_grpc=True), collection(bundle), bundle.towers
    if db.collection_exists(name):
        if db.count(name).count == len(vectors.video_ids):
            return  # versions never change, so the videos are already right
        db.delete_collection(name)
    db.create_collection(name, vectors_config=models.VectorParams(
        size=vectors.video_vecs.shape[1], distance=models.Distance.DOT))
    db.upload_collection(name, vectors=vectors.video_vecs, ids=vectors.video_ids.tolist(), wait=True)


def collection(bundle: Bundle) -> str:
    """Each model version has its own collection, so vectors from different models never mix."""
    return f"videos_{bundle.version}"


if __name__ == "__main__":
    if len(sys.argv) > 2 or not all(a.isdigit() for a in sys.argv[1:]):
        raise SystemExit(__doc__)
    build(seed=int(sys.argv[1]) if len(sys.argv) == 2 else 0)
