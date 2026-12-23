# M1 results: first working loop

**Result:** the basic two-tower model does not clearly beat popularity. It has learned personal taste, but in-batch training makes it ignore how popular a video is. M2's logQ correction targets exactly this.

These numbers are from the M1 commit (`5c9ac79`). The default model has since improved, so `python -m streamrank.evaluate` now gives the [M2](M2_RESULTS.md) model. `python -m streamrank.ablate` still includes the M1 version, with small differences because data loading changed.

## Setup

- **Data:** the tuning slice (random main-feed videos, 22-28 April), without videos that have no duration: 276,117 impressions from 18,721 users. **The final test slice has not been used.**
- **Counted users:** NDCG and AUC need a user with both long views and non-long views (6,738 users). Top-5 averages need more than 5 videos (9,743 users).
- **Intervals:** 95%, from resampling users 1,000 times.
- **Two-tower:** 64 dimensions, 5 epochs, trained on long views from 8-21 April. The settings were fixed before seeing any results and have not been tuned.

## Results

| Model | NDCG@5 | NDCG@10 | AUC | Click@5 | Long view@5 | Watch time@5 |
|---|---|---|---|---|---|---|
| Random | 0.323 | 0.396 | 0.497 | 16.9% | 8.3% | 6.8s |
| Popularity (long-view rate) | 0.375 | 0.443 | 0.550 | 18.2% | 10.3% | 7.7s |
| **Popularity (long-view count)** | **0.428** | **0.489** | 0.603 | 21.0% | **11.8%** | 8.7s |
| Two-tower (3 seeds) | 0.418-0.420 | 0.483-0.485 | 0.614-0.616 | 21.4-21.5% | 11.4-11.5% | 8.6-8.7s |

Two-tower (seed 0) compared with popularity by count, same users:

| Metric | Difference | 95% interval |
|---|---|---|
| NDCG@10 | -0.006 | -0.013 to +0.002 |
| AUC | +0.011 | +0.003 to +0.021 |
| Long view@5 | -0.3 points | -0.7 to -0.05 points |
| Watch time@5 | +0.03s | -0.17s to +0.22s |

It is slightly better on AUC, slightly worse on long views in the top 5, and level on the rest. All three seeds agree.

Random scoring lands at AUC 0.50, as it should, which is a useful check on the evaluation code.

## Why it only ties

These one-off checks use the seed 0 model on the same slice:

| Version | NDCG@10 | AUC |
|---|---|---|
| Two-tower | 0.483 | 0.614 |
| Two-tower using another random user's vector | 0.413 | 0.524 |
| Two-tower with popularity added back | **0.531** | **0.652** |
| Popularity (long-view count) | 0.489 | 0.603 |

- **It is personal.** Giving each user someone else's vector removes most of the benefit.
- **It ignores popularity.** Its scores have almost no correlation with log popularity (-0.07). Popular videos appear as wrong answers in many batches, so training pushes their scores down.
- **The two signals add up.** Adding log popularity back to the scores beats popularity by 0.042 NDCG@10 (interval 0.036 to 0.047).

The last row is a diagnosis, not a new model. M2 will apply the correction during training and measure it properly.

## Limits

- User lists here are short (median 6 videos), so this slice is noisier than the final test slice.
- User features come from a snapshot with no date, so some may reflect the test period. `user_active_degree` is excluded for this reason.
- Random exposures cover only the 7,583-video pool, so this measures ranking within the pool, not finding videos in a huge catalogue.
