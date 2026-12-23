# StreamRank

A short-video recommendation system that runs the full loop: retrieve, rank, explore, log, evaluate and retrain.

**Main question:** does ranking for deeper engagement (watch time, long views) beat ranking for clicks, when measured on randomly shown videos instead of biased logs?

**Answer:** it gets more long views, at the cost of clicks, but it does not clearly increase watch time.

- Re-ordering short lists of random videos, the effect is small: long views +1.2%, clicks -1.0% ([M3](docs/M3_RESULTS.md)).
- Choosing 50 videos from about 7,000, it is larger: an estimated 28.5 long views per 100 instead of 25.5, and 38.5 clicks instead of 41.3 ([M5](docs/M5_RESULTS.md)).
- Watch time stays about the same, partly because the engagement ranker prefers short videos, which are easier to finish.

**Status:** M0 to M6 are complete. On the final test data, retrieval plus ranking reaches NDCG@10 of 0.446, against 0.398 for popularity. The live API answers in 27ms at p99 with 150 requests per second and 7,583 videos, and its features match the training ones exactly ([M4 results](docs/M4_RESULTS.md)). In a simulator, learning from feedback raises minutes watched by 11% over the fixed system ([M6 results](docs/M6_RESULTS.md), simulated only). M7, safe releases and the final write-up, is next. See [the milestone plan](docs/MILESTONES.md) and [the data report](docs/DATA_REPORT.md).

## Setup

From the repository root, in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

On Windows this installs a CPU-only PyTorch. For a GPU, install PyTorch first using the command from [pytorch.org](https://pytorch.org/get-started/locally/).

Download [KuaiRand-Pure.tar.gz](https://zenodo.org/records/10439422) (47MB, MD5 `0820331067a3784d9691136f772b35a7`) into `data/archives/`, then:

```powershell
mkdir data\raw\kuairand-pure
tar -xzf data\archives\KuaiRand-Pure.tar.gz -C data\raw\kuairand-pure --strip-components=1
.venv\Scripts\python -m streamrank.prepare
.venv\Scripts\python -m streamrank.checks
.venv\Scripts\python -m pytest
```

Train and compare the models, then get 10 videos for user 17:

```powershell
.venv\Scripts\python -m streamrank.evaluate
.venv\Scripts\python -m streamrank.recommend 17
```

KuaiRand-1K is only needed for the return analysis and, from M2, large-catalogue tests. Download `KuaiRand-1K.tar.gz` (1.14GB, MD5 `6b0b9c8222d67fcd4c676218edca3f1f`) from the same page, then:

```powershell
mkdir data\raw\kuairand-1k
tar -xzf data\archives\KuaiRand-1K.tar.gz -C data\raw\kuairand-1k --strip-components=1 --exclude "*video_features_statistic*"
.venv\Scripts\python -m streamrank.prepare 1k
.venv\Scripts\python -m streamrank.returns
```

The search benchmark needs 1K and Docker:

```powershell
docker compose up -d
.venv\Scripts\python -m streamrank.ann vectors
.venv\Scripts\python -m streamrank.ann load
.venv\Scripts\python -m streamrank.ann bench
```

To run the live system, follow the steps in [the M4 results](docs/M4_RESULTS.md#run-it).

## How it works

```
        ┌───────────────── SERVE (milliseconds) ─────────────────┐
        │ request → features → retrieve → rank → re-rank → top 10│
        └──────▲──────────────────────────────────────┬──────────┘
     new model │                                      │ impressions, actions,
               │                                      ▼ probabilities
        ┌──────┴───────────┐    history     ┌───────────────────┐
        │ IMPROVE          │◄───────────────│ REMEMBER (seconds)│
        │ train → evaluate │                │ stream → features │
        │ → shadow → launch│                └─────────┬─────────┘
        └──────────────────┘                          │
                                    fresh features go back to SERVE
```

| Part | Design | Baseline it must beat |
|---|---|---|
| Features | Redpanda → Redis (online), Parquet + DuckDB (offline), shared definitions | n/a |
| Retrieval | Two-tower model + Qdrant | Popularity |
| Ranking | DCN-v2 + MMoE: click, watch time, long view | Click-only ranker with the same inputs |
| Re-ranking | Contextual bandit + MMR diversity | Ranker order with no exploration |
| Evaluation | Metrics on random exposures, plus IPS and Doubly Robust | n/a |
| Serving | FastAPI, shadow mode, promotion check | n/a |

## Data

[KuaiRand](https://github.com/chongminggao/KuaiRand) contains logs from the Kuaishou video app, 8 April to 8 May 2022. A small share of recommendations was replaced with videos drawn at random from a fixed pool. Those rows are far less affected by the original recommender's choices.

| Version | Users | Videos | Standard rows | Random rows | Used for |
|---|---|---|---|---|---|
| Pure | 27,285 | 7,583 | 1.4M | 1.19M | Main modelling and evaluation |
| 1K | 1,000 | 4.37M | 11.7M | 43K | Full user sequences, streaming replay, large-catalogue latency |
| 27K | 27,285 | 32M | 322M | 1.19M | Stretch goal (46GB) |

**Split:** train on standard logs from 8 to 21 April. Tune on random logs from 22 to 28 April, and keep those from 29 April to 8 May as the final test set.

### Data traps

- **Leaky statistics.** `video_features_statistic` holds averages over the whole month, including the test period. Do not use it as a model input. Compute point-in-time statistics from the logs instead.
- **"Click" has two meanings.** In the single-column interface, `is_click` means the video played past a threshold. Include `tab` as a feature and report results by tab.
- **Watch time favours long videos.** Report it alongside `long_view` and account for duration.
- **Pure has incomplete histories.** It keeps only videos in the random pool, so session and return labels must come from 1K or 27K.
- **All Pure videos were uploaded on 9 to 11 April.** Avoid upload date and raw age as features, because test ages mostly never appear in training.
- **Some videos have no duration.** Exclude those 239 from long-view training and evaluation.
- **IDs are re-indexed.** Check how IDs map before joining versions or the supplementary caption file.

## Evaluation

1. **Ranking quality on random exposures (primary).** For each user, rank the pool videos they were randomly shown (median 18 in the final test set). Report NDCG@5, NDCG@10, AUC within each user, and the watch time and long-view rate of the top-ranked videos.
2. **Policy value (secondary).** Use IPS and Doubly Robust to estimate reward per recommendation. The draw is close to uniform over videos still in the pool that the user hasn't seen. With up to 7,583 videos, a policy that always picks one video matches only about 156 of the 1.19M random rows. Estimates will be noisy, so evaluate randomised policies, report effective sample size, and consider grouping videos into categories.
3. **Simulator (separate).** Used for closed-loop bandit experiments and to check IPS and DR against a known true value. Simulator results are never presented as evidence about real users.

All comparisons include confidence intervals, bootstrapped by user.

## Success criteria

- Each model is compared with its baseline, and the result is reported whether or not it wins.
- The main question gets an answer covering clicks, watch time and long views.
- In the simulator, IPS and DR confidence intervals contain the true value at close to their stated rate.
- Online and offline feature values agree within a set tolerance in automated tests.
- p99 latency is under 30ms, reported with catalogue size, request rate and hardware.

## Limits

- There are no real users. A true A/B test is out of scope; the traffic splitter can only be demonstrated on replayed or simulated traffic.
- Random exposures test individual videos, not whole lists, so claims about list quality rely on the simulator.
- Return probability is not modelled. In KuaiRand-1K, 98.7% of sessions are followed by another within 24 hours, and returning is almost unrelated to how the session went.
- Results on the random pool may not carry over to the full catalogue.

## Stretch goals

- Cold start using multilingual text embeddings of KuaiRand's captions, which are mostly Chinese
- Image embeddings, using a dataset that includes images
- Slate RL in the simulator
- Training on KuaiRand-27K

## Data licence

The KuaiRand repository lists a CC BY-SA 4.0 licence. Cite Gao et al., *KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos*, CIKM 2022. Raw data should not be committed to this repository.
