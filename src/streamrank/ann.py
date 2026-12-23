"""Compare Qdrant's approximate search with exact search on KuaiRand-1K's 4.37M videos.

Start Qdrant with `docker compose up -d`, then run the steps in order:
  python -m streamrank.ann vectors    train on 1K and save one vector per user and video
  python -m streamrank.ann load       load the video vectors and build the index
  python -m streamrank.ann bench      measure recall and latency
  python -m streamrank.ann chart      draw docs/images/m2_recall_latency.png (needs matplotlib)
"""

import json
import sys
import time

import numpy as np
from qdrant_client import QdrantClient, models

from streamrank.checks import connect
from streamrank.prepare import OUT_1K, ROOT
from streamrank.two_tower import VectorModel

VECTORS = ROOT / "data" / "models" / "two_tower_1k.npz"
RESULTS = ROOT / "data" / "models" / "ann_bench.json"
COLLECTION = "videos_1k"
M, EF_CONSTRUCT = 16, 100
# hnsw_ef is how many candidates Qdrant keeps while searching. Below k it has no effect.
SETTINGS = {100: (100, 150, 200, 400, 800), 500: (500, 750, 1000, 2000)}


def client() -> QdrantClient:
    return QdrantClient("127.0.0.1", grpc_port=6334, prefer_grpc=True, timeout=120)


def make_vectors() -> None:
    from streamrank.two_tower import train

    train(connect(OUT_1K), log=print).save(VECTORS)


def load() -> None:
    model, db = VectorModel.load(VECTORS), client()
    n, dim = model.video_vecs.shape
    if db.collection_exists(COLLECTION):
        db.delete_collection(COLLECTION)
    # Build the index after loading (threshold 0 = off), which is faster than updating it as rows arrive.
    db.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(size=dim, distance=models.Distance.DOT),
        hnsw_config=models.HnswConfigDiff(m=M, ef_construct=EF_CONSTRUCT),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),
    )
    start = time.perf_counter()
    db.upload_collection(COLLECTION, vectors=model.video_vecs, ids=model.video_ids.tolist(), batch_size=5000, parallel=1)
    print(f"loaded {db.count(COLLECTION).count:,} vectors in {time.perf_counter() - start:.0f}s", flush=True)

    start = time.perf_counter()
    db.update_collection(COLLECTION, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10_000))
    while True:
        time.sleep(3)
        info = db.get_collection(COLLECTION)
        if info.status == models.CollectionStatus.GREEN and info.indexed_vectors_count >= 0.99 * n:
            break
    print(f"indexed {info.indexed_vectors_count:,} in {time.perf_counter() - start:.0f}s, {info.segments_count} segments")


def exact_top(model: VectorModel, k: int) -> np.ndarray:
    """The k best scores for every user, best first, by scoring every video."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    videos = torch.tensor(model.video_vecs, device=device)
    parts = [(u.to(device) @ videos.T).topk(k).values.cpu() for u in torch.tensor(model.user_vecs).split(50)]
    return torch.cat(parts).numpy()


def recall(found: np.ndarray, best: np.ndarray, tolerance: float = 1e-4) -> float:
    """Share of the k results that are as good as the k-th best video.

    Comparing scores instead of ids matters because videos with identical
    features have identical vectors, so several answers can be equally right.
    """
    return float((found >= best[-1] - tolerance).sum() / len(best))


def bench() -> None:
    model, db = VectorModel.load(VECTORS), client()
    n = len(model.video_ids)
    row = {v: i for i, v in enumerate(model.video_ids.tolist())} if (np.diff(model.video_ids) != 1).any() else None
    order = np.random.default_rng(0).permutation(len(model.user_ids))
    out = {"videos": n, "dim": model.video_vecs.shape[1], "users": len(order), "m": M, "ef_construct": EF_CONSTRUCT,
           "rows": []}

    def record(k, name, ef, times, recalls):
        ms = np.array(times) * 1000
        r = {"k": k, "search": name, "ef": ef, "queries": len(ms), "recall": float(np.mean(recalls)),
             "recall_p5": float(np.quantile(recalls, 0.05)), "p50": float(np.quantile(ms, 0.5)),
             "p99": float(np.quantile(ms, 0.99))}
        out["rows"].append(r)
        print(f"k={k:<4} {name:<14} ef={ef!s:<5} recall {r['recall']:.4f} (5th pct {r['recall_p5']:.3f}) "
              f"p50 {r['p50']:.1f}ms p99 {r['p99']:.1f}ms", flush=True)

    best_all = exact_top(model, max(SETTINGS))
    for k, efs in SETTINGS.items():
        best = best_all[:, :k]
        variants = [("Qdrant HNSW", ef, models.SearchParams(hnsw_ef=ef), order) for ef in efs]
        variants.append(("Qdrant exact", None, models.SearchParams(exact=True), order[:100]))
        for name, ef, params, users in variants:
            queries = [(u, model.user_vecs[u].tolist()) for u in users]
            for _, q in queries[:50]:  # warm up
                db.query_points(COLLECTION, query=q, limit=k, search_params=params, with_payload=False)
            times, recalls = [], []
            for u, q in queries:
                start = time.perf_counter()
                points = db.query_points(COLLECTION, query=q, limit=k, search_params=params, with_payload=False).points
                times.append(time.perf_counter() - start)
                ids = np.array([p.id for p in points])
                rows = ids - model.video_ids[0] if row is None else np.array([row[i] for i in ids.tolist()])
                # Score again here, so both sides use the same arithmetic.
                recalls.append(recall(model.video_vecs[rows] @ model.user_vecs[u], best[u]))
            record(k, name, ef, times, recalls)

        times = []
        for u in order[:100]:
            start = time.perf_counter()
            scores = model.video_vecs @ model.user_vecs[u]
            top = np.argpartition(-scores, k)[:k]
            top[np.argsort(-scores[top])]
            times.append(time.perf_counter() - start)
        record(k, "NumPy exact", None, times, [1.0])
    RESULTS.write_text(json.dumps(out, indent=1))


def chart() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    result = json.loads(RESULTS.read_text())
    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "text.color": ink})
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=160)
    for k, color in ((100, "#257de0"), (500, "#f47230")):
        rows = [r for r in result["rows"] if r["k"] == k and r["search"] == "Qdrant HNSW"]
        x, y = [r["p99"] for r in rows], [100 * r["recall"] for r in rows]
        ax.plot(x, y, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=f"Top {k} videos")
        for i in (0, -1):
            ax.annotate(f"ef {rows[i]['ef']}", (x[i], y[i]), xytext=(8, -14), textcoords="offset points",
                        color=muted, fontsize=9)
    ax.set_xlim(left=0)
    ax.margins(x=0.12, y=0.12)
    ax.set_xlabel("Slowest 1% of searches take at least this long (p99, ms)", color=muted)
    ax.set_ylabel("Recall vs exact search (%)", color=muted)
    ax.grid(color=grid, lw=1)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=muted, length=0)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title(f"Recall and latency of approximate search over {result['videos'] / 1e6:.2f}M videos",
                 loc="left", fontsize=13, fontweight="semibold", pad=12)
    path = ROOT / "docs" / "images" / "m2_recall_latency.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    print(path)


if __name__ == "__main__":
    steps = {"vectors": make_vectors, "load": load, "bench": bench, "chart": chart}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    steps[sys.argv[1]]()
