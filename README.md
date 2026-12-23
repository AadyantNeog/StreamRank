# StreamRank

A short-video recommendation system that runs the full loop: retrieve, rank, explore, log, evaluate and retrain.

**Main question:** does ranking for deeper engagement (watch time, long views) beat ranking for clicks, when measured on randomly shown videos instead of biased logs?

**Status:** planning. Nothing is built yet. See [the milestone plan](docs/MILESTONES.md).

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

**Split:** train on standard logs from 8 to 21 April. Evaluate on random logs from 22 April to 8 May, with an early slice reserved for tuning and the rest kept as the final test set.

### Data traps

- **Leaky statistics.** `video_features_statistic` holds averages over the whole month, including the test period. Do not use it as a model input. Compute point-in-time statistics from the logs instead.
- **"Click" has two meanings.** In the single-column interface, `is_click` means the video played past a threshold. Include `tab` as a feature and report results by tab.
- **Watch time favours long videos.** Report it alongside `long_view` and account for duration.
- **Pure has incomplete histories.** It keeps only videos in the random pool, so session and return labels must come from 1K or 27K.
- **IDs are re-indexed.** Check how IDs map before joining versions or the supplementary caption file.

## Evaluation

1. **Ranking quality on random exposures (primary).** For each user, rank the pool videos they were randomly shown, about 43 on average in Pure. Report NDCG@10 and the watch time and long-view rate of the top-ranked videos.
2. **Policy value (secondary).** Use IPS and Doubly Robust to estimate reward per recommendation. With a uniform draw from 7,583 videos, a policy that always picks one video matches only about 156 of the 1.19M random rows. Estimates will be noisy, so evaluate randomised policies, report effective sample size, and consider grouping videos into categories.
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
- Return probability is exploratory. One random video has a tiny effect on whether someone returns, and a one-month window hides later returns.
- Results on the random pool may not carry over to the full catalogue.

## Stretch goals

- Cold start using multilingual text embeddings of KuaiRand's captions, which are mostly Chinese
- Image embeddings, using a dataset that includes images
- Slate RL in the simulator
- Training on KuaiRand-27K

## Data licence

The KuaiRand repository lists a CC BY-SA 4.0 licence. Cite Gao et al., *KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos*, CIKM 2022. Raw data should not be committed to this repository.
