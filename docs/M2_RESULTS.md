# M2 results: better retrieval

**Result:** correcting for popularity in training (logQ) moves the two-tower model from level with popularity to clearly ahead of it. Nothing else we added helped. With 4.37M videos, Qdrant finds a 500-video shortlist in 12ms (p99) with 99.9% recall.

## What each change added

Measured on the tuning slice, averaged over three training seeds. Reproduce with `python -m streamrank.ablate` (about 80 seconds). **The final test slice has not been used.**

| Version | NDCG@10 | AUC | Long view@5 | Watch time@5 |
|---|---|---|---|---|
| Popularity (long-view count) | 0.489 | 0.603 | 11.8% | 8.7s |
| M1 model | 0.485 | 0.617 | 11.5% | 8.7s |
| + video bias | 0.485 | 0.617 | 11.5% | 8.7s |
| **+ logQ (new default)** | **0.528** | **0.647** | **13.3%** | **9.6s** |
| + logQ, bias | 0.528 | 0.648 | 13.3% | 9.7s |
| + logQ, bias, history | 0.527 | 0.649 | 13.3% | 9.6s |
| + logQ, bias, statistics | 0.529 | 0.649 | 13.3% | 9.6s |
| + all | 0.527 | 0.643 | 13.3% | 9.6s |

New default compared with popularity, same users:

| Metric | Difference | 95% interval |
|---|---|---|
| NDCG@10 | +0.038 | +0.033 to +0.043 |
| AUC | +0.045 | +0.039 to +0.051 |
| Long view@5 | +1.5 points | +1.2 to +1.7 points |
| Watch time@5 | +1.0s | +0.8s to +1.1s |

- **logQ:** popular videos turn up more often as wrong answers during training. Subtracting the log of that chance from each score removes the penalty.
- **Video bias:** a score that lifts a video for everyone. It adds nothing measurable, with or without logQ.
- **History:** the user's last 20 long views, using only views strictly before each training example. No measurable change.
- **Statistics:** each video's past views and long-view rate, as known at the start of each day. No measurable change.
- **All together:** AUC is slightly worse than logQ and bias alone (-0.005, interval -0.009 to -0.001).

History and statistics are off by default but stay available. A likely reason they don't help is that user and video ids already carry this information. Features are also frozen at the end of training, so this does not test whether *fresh* history helps. That question belongs with streaming in M4.

## Approximate vs exact search

![Recall and latency of approximate search over 4.37M videos](images/m2_recall_latency.png)

Recall here means the share of results that are as good as exact search's results. It says nothing about whether users like them.

| Shortlist | Search | ef | Recall | p50 | p99 |
|---|---|---|---|---|---|
| 100 | Qdrant HNSW | 100 | 99.1% | 2.6ms | 3.2ms |
| 100 | Qdrant HNSW | 150 | 99.7% | 2.8ms | 4.1ms |
| 100 | Qdrant HNSW | 200 | 99.8% | 3.0ms | 4.2ms |
| 100 | Qdrant HNSW | 400 | 99.98% | 3.6ms | 4.5ms |
| 100 | Qdrant HNSW | 800 | 100.0% | 4.5ms | 6.2ms |
| 100 | Qdrant exact | | 100% | 43ms | 47ms |
| 100 | NumPy exact | | 100% | 72ms | 96ms |
| 500 | Qdrant HNSW | 500 | 99.9% | 9.0ms | 11.6ms |
| 500 | Qdrant HNSW | 750 | 99.95% | 9.7ms | 12.6ms |
| 500 | Qdrant HNSW | 1000 | 99.98% | 10.2ms | 12.8ms |
| 500 | Qdrant HNSW | 2000 | 100.0% | 11.9ms | 15.3ms |
| 500 | Qdrant exact | | 100% | 50ms | 55ms |
| 500 | NumPy exact | | 100% | 74ms | 101ms |

**Choice for serving:** 500 videos with ef 500. That takes 12ms of the 30ms budget. A shortlist of 100 takes about 3 to 4ms if ranking needs the time.

**Conditions:**

- 4,371,868 videos with 64 dimensions, HNSW with m 16 and ef_construct 100, in 8 segments.
- Qdrant 1.21.0 in Docker on a laptop with 16 logical CPUs and 7.6GB given to Docker. Loading took 76 seconds and indexing 24.
- One request at a time over a local connection. Approximate searches use all 1,000 users in 1K, so each p99 rests on about 10 slow searches. Exact searches use 100 users, so their p99 is close to the maximum.
- Vectors come from a two-tower model trained on 1K. Most videos there have no long views, so their vectors come from features alone. About 3.3M of the 4.37M vectors are distinct, but scores within the top 500 are almost all different, so duplicates don't inflate recall.
- The ranking quality of the 1K model was not measured.

Reproduce it with the steps at the top of `src/streamrank/ann.py`.
