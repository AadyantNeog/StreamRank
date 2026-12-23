# M0 data report: KuaiRand

**Verdict:** the data supports the main question (ranking for clicks vs deeper engagement). Random exposure is close to uniform once two rules are respected. Return prediction is dropped from the ranker, because the label barely varies and shows almost no link to how a session went.

Everything below is about KuaiRand-Pure unless it says 1K.

Reproduce the main tables with `python -m streamrank.checks`, and the return tables with `python -m streamrank.returns`. Figures marked † came from one-off queries made before duplicates were removed.

## Integrity

- The archive's MD5 matches the published value, and all row counts match the published table.
- Some log events repeat the same user, video and timestamp. Conversion keeps one of each, removing 16,580 early standard rows, 6,893 late standard rows and 10 random rows.
- Every logged user and video has a feature row.
- All training logs come before the first random log.

## Is random exposure really random?

**Nearly, within the eligible pool.** Dispersion (variance divided by mean of shows per video) should be about 1 for a uniform draw. Each day it is between 1.01 and 1.13. Two rules matter:

1. **The pool shrinks.** It falls from 7,583 videos on 22 April to 7,214 on 8 May. The reason is not documented. Pool membership is inferred from each video's last random show, so it is approximate.
2. **Videos already seen are almost never shown again.** Only 624 random shows were of videos the user had seen in training; about 7,440 would be expected without such a rule. This is inferred from the data.

**Exposure probability to use:** for a randomly filled slot,

`1 / (videos still in the pool that day - videos this user has already seen)`

Candidate policies must be restricted to the same eligible videos.

**What remains unexplained:** the most popular tenth of videos got about 145 random shows each. Uniform exposure with a shrinking pool predicts about 154, and also removing seen videos predicts about 149†. That leaves a gap of roughly 3%, so M5 should test how sensitive its estimates are to it.

## Labels (main feed, tab 1)

| | Random | Standard, training period |
|---|---|---|
| Rows | 1,178,025 | 834,874 |
| Click | 17.7% | 53.0% |
| Long view | 8.5% | 38.6% |
| Like | 0.5% | 2.2% |
| Mean / median watch time | 7.0s / 2.1s | 27.0s / 7.5s |

The normal feed performs far better, most likely because it was already choosing videos people wanted to watch. A model trained on it will probably predict rates that are too high for random videos, so check calibration as well as ranking.

Definitions:

- **Click:** `is_click`. In tab 1 it closely follows the documented rule of playing past 7 seconds, or to the end for shorter videos†. It is closer to "didn't skip" than to a tap.
- **Long view:** `long_view`, meaning 18 seconds or the whole video if shorter. This is the main engagement label.
- **Watch time:** `play_time_ms`. It is very skewed, so use a log or a cap for training. Choose the cap from training data.

239 videos have no duration, and their long-view rate is only 2%, so the label looks unreliable. Exclude them from long-view training and evaluation.

## Evaluation slices (random logs, tab 1)

| | Tuning, 22-28 April | Final test, 29 April-8 May |
|---|---|---|
| Rows | 285,129 | 892,896 |
| Users | 18,829 | 26,637 |
| Median videos per user | 6 | 18 |
| Long views | 23,161 | 77,381 |
| Users with both long views and non-long views | 36% | 63% |

- NDCG@10 is undefined for users with no positive label. Report how many users are included.
- Many lists are short, so also report NDCG@5 and AUC within each user.
- Keep to tab 1, which holds 99% of random rows.

## Other findings that affect modelling

- **Videos are all about the same age.** Every video was uploaded between 9 and 11 April, so they are new during training and 11 to 29 days old in the random logs. Avoid upload date and raw age as features: the test ages mostly never appear in training.
- **Training traffic is front-loaded.** It peaks at 275,901 rows on 11 April and falls to 19,710 by 21 April.
- **Real cold start is too small to study here.** Only 45 random videos and 1,075 users have no training rows. Withhold videos from training instead.
- **Popularity is a real baseline.** Random click rate rises from 14% for the least popular tenth of videos to 26% for the most popular.
- **The late standard log overlaps the test period.** Leave it out of training for the main comparison.

## Return behaviour (KuaiRand-1K)

**Decision: no return-prediction head in the ranker.**

A session ends after 30 minutes without activity, and "returned" means another session starts within the time limit. This covers 147,989 sessions from 1,000 users. Sessions too close to the end of the logs are dropped, because their outcome is unknown.

| Returned within | Rate | Within-user correlation with long-view rate | With session length (log) |
|---|---|---|---|
| 1 hour | 29.7% | 0.005 | -0.015 |
| 4 hours | 70.3% | 0.004 | -0.069 |
| 12 hours | 92.9% | 0.006 | -0.015 |
| 24 hours | 98.7% | 0.011 | 0.016 |
| 48 hours | 99.5% | 0.011 | 0.012 |

- **Longer time limits hardly vary.** These are very active users: the median user was active on all 31 days. There are too few people leaving to learn from.
- **Shorter time limits vary, but mostly not because of the videos.** The 4-hour rate runs from 32% after midnight to 85% in the late afternoon, which looks like people going to sleep. It is almost unrelated to how much of the session the user watched properly.
- **It depends on who the user is.** Each user's own average return rate predicts their returns moderately well (AUC 0.67 at 4 hours, 0.88 at 24 hours). A trait of the user can't help order videos for that user.

Splitting sessions at 60 minutes gives the same picture. At 10 minutes, the correlation with long views reaches 0.07 for 1-hour returns, which is still weak and may only reflect short breaks.

These are correlations, not proof that recommendations never affect return. They show that this dataset can't support a useful return label. Long-term effects can still be explored in the simulator.

### 1K integrity

- The MD5 matches, and log and user counts match the published table.
- The published video count (4,369,953) covers the standard logs only. The video table has 4,371,868 rows, because 1,915 videos appear only in the random log. Both counts were confirmed.
- Removing repeated events drops 101,209 standard rows and 1 random row.
