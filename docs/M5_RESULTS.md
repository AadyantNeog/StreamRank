# M5 results: off-policy evaluation

**Result:** the estimators recover known answers, and on real data they are precise enough for policies that pick from their top 10, 50 or 200 videos. Retrieval plus ranking gets about 30 long views per 100 picks from its top 50, against 25 for popularity and 9 for random videos.

They also sharpen the M3 answer: **choosing from thousands of videos, ranking for engagement gains many more long views than M3 suggested, but it does so partly by picking short videos, and watch time does not improve.**

## What is being estimated

KuaiRand filled some slots with random videos. We know the chance of each video, so we can ask what the average reward would have been if one of our models had filled those slots.

- **Policy "top k":** pick evenly from the k allowed videos a model scores highest. Always picking the single best would match almost no logged rows.
- **Chance of a logged video:** 1 / (videos still in the pool, with a duration, that this user has not been shown). The median is 1 in 6,982 on the test slice. Policies may pick only from the same videos.
- **Left out:** 589 of 865,276 test rows, whose video our rules said could not have been shown.

| Estimator | Idea |
|---|---|
| IPS | Weight each logged reward by how much more often the new policy would pick that video |
| SNIPS | IPS divided by the average weight |
| DM | Trust a model's predicted reward |
| DR | DM, plus an IPS correction for the model's errors |
| **SNDR (main)** | DR, with the correction divided by the average weight |

## Do the estimators work?

`tests/test_ope.py` uses made-up problems where the true value is known exactly:

- With the right chances and a bad reward model, IPS and DR are still right on average.
- With wrong chances and a good reward model, DR is still right and IPS is not.
- 95% intervals contain the truth about 95% of the time.
- If the app secretly skips some of the policy's best picks, IPS and DR come out too low, while SNIPS and SNDR stay close.

## The data has a hidden rule

If our chances were right, the average weight would be 1. For personalised policies it is 0.89 to 0.98. So the app showed people fewer of their best matches than an even draw would, by about 11% for the two-tower top 10.

- It happens every day and for every group of users large enough to measure.
- The small popularity gap found in M0 explains all of it for the popularity policy, but only part of it for the personalised ones.
- A likely cause is an extra filter, such as videos seen in ways these logs don't record. The data cannot confirm this.

**What we do about it:** SNDR assumes the missing picks would have earned as much as the others. IPS in effect counts them as earning nothing, so it serves as a rough lower bound. Correcting for the popularity gap changes SNDR by less than 0.1 long views per 100.

This was found on the tuning slice, and SNDR was chosen as the main estimate before the test slice was run.

## Estimates on the test slice

Averages over three training runs, with 95% intervals. Random videos earn 8.9 long views and 18.3 clicks per 100, and 7.1 seconds.

| Policy | Long views per 100 | Lower bound | Clicks per 100 | Watch seconds | 18s or shorter |
|---|---|---|---|---|---|
| Popularity, top 10 | 30.1 (27.6 to 32.7) | 29.7 | 41.8 | 12.9 | 21% |
| Two-tower, top 10 | 31.0 (28.9 to 33.2) | 27.5 | 43.5 | 17.1 | 17% |
| Click ranker, top 10 | 28.3 (26.2 to 30.3) | 26.1 | 45.1 | 15.7 | 10% |
| Multi-task ranker, top 10 | 33.7 (31.6 to 36.0) | 32.7 | 41.0 | 13.2 | 41% |
| **Two-tower + multi-task, top 10** | **35.3 (33.1 to 37.7)** | 31.7 | **46.4** | 16.6 | 24% |
| Popularity, top 50 | 24.7 (23.7 to 25.9) | 23.6 | 35.4 | 13.9 | 18% |
| Two-tower, top 50 | 28.1 (27.1 to 29.1) | 26.0 | 40.3 | 17.1 | 15% |
| Click ranker, top 50 | 25.5 (24.5 to 26.5) | 24.0 | 41.3 | 15.0 | 13% |
| Multi-task ranker, top 50 | 28.5 (27.5 to 29.5) | 27.1 | 38.5 | 14.9 | 23% |
| **Two-tower + multi-task, top 50** | **29.9 (28.7 to 31.0)** | 27.7 | **41.5** | **17.3** | 16% |

Top 200 gives the same picture with smaller differences. Run `python -m streamrank.ope_eval summary` for every number.

### Are they precise enough?

The rule was set in advance: at least 500 effective rows, and an interval within 10% of the estimate.

| | Tuning slice | Test slice |
|---|---|---|
| Top 10 | **Not usable:** about 340 to 370 effective rows | Usable for long views and clicks. About 1,070 to 1,240 effective rows. Two-tower watch time just fails |
| Top 50 | Usable | Usable |
| Top 200 | Usable | Usable |

This table is for training run 0.

## Clicks vs engagement, revisited

Multi-task ranker minus click ranker, on the test slice:

| Picks | Long views per 100 | Clicks per 100 | Watch seconds |
|---|---|---|---|
| Top 10 | +5.5 (+3.3 to +7.7) | -4.0 (-6.4 to -1.6) | -2.5 (-3.5 to -1.6) |
| Top 50 | +3.0 (+2.3 to +3.8) | -2.8 (-3.7 to -1.9) | -0.1 (-0.5 to +0.4) |
| Top 200 | +0.8 (+0.5 to +1.1) | -1.3 (-1.6 to -0.9) | +0.3 (+0.1 to +0.4) |

- **The long-view gain is much larger than in M3** (+12% for the top 50, against +1.2%). M3 re-ordered about 18 random videos per user, which leaves little room to choose. Here each policy picks from about 7,000.
- **Watch time does not follow.** A long view means 18 seconds, or the whole video if it is shorter, so short videos earn one more easily. In the top 10, 41% of the multi-task ranker's picks are 18 seconds or shorter, against 10% for the click ranker.
- **It is not only video length.** In training run 0, the multi-task ranker's top 10 also earned more long views on longer videos (29.2 against 25.5 per 100).
- **The watch-time loss in the top 10 is uncertain.** The three runs gave -3.7, 0.0 and -3.8 seconds.

**Lesson:** "long view" is a flawed goal by itself. Before using this ranker for real, add watch time to its score, or define long views relative to length.

**The full pipeline avoids most of this.** Adding the two-tower score beats popularity on long views, clicks and watch time at every k, and beats the two-tower model alone on long views and clicks.

## Limits

- **M3 already used the test slice.** These results are a follow-up, not new independent evidence. All choices here were made on the tuning slice, except repeating the evaluation with two more training runs, which was decided after seeing the first.
- Each estimate is for one slot filled in an otherwise normal feed. It says nothing about whole lists, or how people would adapt.
- Results cover a pool of 7,583 videos and nine days.
- "Lower bound" is approximate, because the number of allowed videos is estimated too.
- The live API randomises only its last slot, so its logs support this kind of evaluation for that slot only.

## Reproduce

```powershell
.venv\Scripts\python -m streamrank.ope_eval tune
.venv\Scripts\python -m streamrank.ope_eval test 0
.venv\Scripts\python -m streamrank.ope_eval test 1
.venv\Scripts\python -m streamrank.ope_eval test 2
.venv\Scripts\python -m streamrank.ope_eval summary
```

Each run takes about 3 to 5 minutes on an RTX 4060 laptop GPU.
