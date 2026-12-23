# M3 results: clicks vs engagement

**Does ranking for deeper engagement beat ranking for clicks? Yes, but only slightly, and it costs some clicks.**

On the final test slice, the multi-task ranker compared with the click ranker:

| Top 5 videos | Click ranker | Multi-task ranker | Difference | 95% interval | Relative |
|---|---|---|---|---|---|
| Long views | 14.96% | 15.14% | +0.18 points | +0.12 to +0.25 | +1.2% |
| Watch time | 10.62s | 10.67s | +0.06s | +0.01 to +0.10 | +0.5% |
| Clicks | 26.37% | 26.10% | -0.27 points | -0.35 to -0.19 | -1.0% |

- **Long views: solid.** All three training runs agree (+0.24, +0.20, +0.10 points).
- **Watch time: weak.** The runs gave +0.03s, +0.14s and +0.00s. The interval covers differences between users, not between training runs, so it makes this look more certain than it is.
- **Clicks: a real cost.** All three runs agree.

Whether that trade is worthwhile is a product decision. The effect is far smaller than the gain from using a model at all: popularity gets 13.5% long views.

**Update from M5:** when rankers choose from the whole pool instead of about 18 videos per user, the trade is larger: more long views, fewer clicks, and no gain in watch time, partly because the engagement ranker prefers short videos. See [the M5 results](M5_RESULTS.md#clicks-vs-engagement-revisited).

## How the comparison was kept fair

- Both rankers use the same inputs, training rows and layers. Only the outcomes they are trained on differ.
- Each was tuned for its own goal on the tuning slice: NDCG@10 on clicks for the click ranker, and on long views for the others. All of them peaked at 5 epochs out of 10.
- The main comparison and its metrics were written into `rank_eval.py`, and the settings saved to [m3_choices.json](m3_choices.json), before the test slice was opened.
- **The final test slice was scored once**, on 865,276 random impressions from 26,628 users. The full output is in [m3_final_test.txt](m3_final_test.txt). It has now been used, so later choices must not be based on it.

## All models on the final test slice

Averages over three training runs.

| Model | NDCG@10 | AUC | Click@5 | Long view@5 | Watch time@5 |
|---|---|---|---|---|---|
| Popularity (long-view count) | 0.398 | 0.605 | 23.6% | 13.5% | 9.5s |
| Two-tower | 0.436 | 0.646 | 26.1% | 15.1% | 10.7s |
| Click ranker | 0.434 | 0.644 | 26.4% | 15.0% | 10.6s |
| Long-view ranker | 0.437 | 0.643 | 25.9% | 15.1% | 10.6s |
| Multi-task, shared layer | 0.439 | 0.648 | 26.2% | 15.2% | 10.7s |
| Multi-task, MMoE | 0.438 | 0.646 | 26.1% | 15.1% | 10.7s |
| Two-tower + click ranker | 0.445 | 0.652 | **26.6%** | 15.4% | 10.9s |
| Two-tower + long-view ranker | 0.446 | 0.652 | 26.4% | 15.4% | 10.9s |
| **Two-tower + multi-task, shared layer** | **0.446** | **0.655** | 26.6% | **15.5%** | **10.9s** |
| Two-tower + multi-task, MMoE | 0.446 | 0.654 | 26.5% | 15.4% | 10.9s |

NDCG@10 is lower here than on the tuning slice because lists are longer. Compare models within a slice, not across slices.

- **M2's result holds on new data.** The two-tower model beats popularity by 0.038 NDCG@10, the same as on the tuning slice.
- **Use both stages.** Adding the ranker to the two-tower score gains about 0.009 NDCG@10 (MMoE interval +0.008 to +0.011) and 0.2s of watch time. Neither is as good alone.
- **With retrieval added to both, the choice of goal matters less.** The multi-task advantage shrinks to +0.07 points of long views and +0.04s. The two-tower model is itself trained on long views, so it already brings an engagement signal to both sides.
- **MMoE was not worth it.** One shared layer does at least as well. MMoE helps when goals conflict, and here clicks, long views and watch time mostly agree.
- **Extra goals helped through training, not scoring.** Tuning chose to rank by the long-view prediction alone. Even so, training on clicks and watch time too beats training on long views only: that version lost watch time (-0.06s) against the click ranker.

## The ranker first lost to popularity

Trained only on videos the app chose to show, the rankers scored about 0.44 NDCG@10 on the tuning slice, below popularity's 0.489. They worked well on normal traffic (AUC 0.71), but had never learned from what the app decided not to show.

| Long-view head on the tuning slice, one run, 2 epochs | NDCG@10 |
|---|---|
| Shown videos only | 0.443 |
| Plus one random video per impression, labelled as not watched | 0.515 |
| Plus four | 0.514 |

This is selection bias. A normal test on the app's own logs would have hidden it, because the biased ranker looks better there (AUC 0.71 vs 0.68).

## Calibration

| MMoE ranker, final test | Observed | Predicted | Error | Predicted after correction | Error |
|---|---|---|---|---|---|
| Click | 18.3% | 8.7% | 12.5 points | 17.2% | 2.2 points |
| Long view | 8.9% | 6.1% | 6.4 points | 8.3% | 1.6 points |

Raw predictions are too low on average, because half the training rows are added negatives. Do not treat them as probabilities. A two-number correction (Platt scaling) fitted on the tuning slice fixes most of it without changing the order of videos. M5 and M6 should use corrected values.

## Limits

- Results cover single random videos from a 7,583-video pool, not whole lists chosen by the ranker.
- "Click" in the main feed means playing past about 7 seconds, so it is already a mild engagement signal. The gap might be larger where a click is a tap on a thumbnail.
- Only long views and watch time are tested. Nothing here shows an effect on long-term satisfaction.
- Added negatives assume an unseen random video would not have been watched. About 9% would have been.

## Reproduce

```powershell
.venv\Scripts\python -m streamrank.rank_eval tune
.venv\Scripts\python -m streamrank.rank_eval check
```

`tune` takes about 10 minutes and `check` prints the full report on the tuning slice. `rank_eval test` repeats the final test, with small differences between runs on a GPU.
