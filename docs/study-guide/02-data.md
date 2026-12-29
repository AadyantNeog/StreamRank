# 2. The data and its traps

## What KuaiRand is

Logs from the Kuaishou short-video app, April and May 2022. Each row is an **impression**: this person was shown this video, and did this.

What makes it special: in a small share of slots, the app replaced its own pick with a **video drawn at random** from a pool of 7,583. Nobody chose those videos for a reason, so people's reactions to them are far less biased.

| File | Period | Rows after cleaning | Used for |
|---|---|---|---|
| Standard, early | 8-21 April | 1,124,532 | Training |
| Random | 22-28 April | 285,129 in the main feed | Tuning |
| Random | 29 April-8 May | 892,896 in the main feed | Final test |
| Standard, late | 22 April-8 May | 288,604 | Live replay, history, simulator |

(27,285 people. The larger KuaiRand-1K, with 4.37M videos but only 1,000 people, was used for search speed and for studying sessions.)

## Why random impressions matter

Suppose the app shows cat videos only to cat lovers. In the logs, cat videos look universally adored. A model trained and *tested* on those logs would happily recommend cats to everyone, and score well doing it.

This is **selection bias** (or exposure bias): the data was selected by a process related to the outcome. You can see its size directly:

| Main feed | Normal recommendations | Random videos |
|---|---|---|
| Click rate | 53.0% | 17.7% |
| Long-view rate | 38.6% | 8.5% |
| Median watch time | 7.5s | 2.1s |

Random impressions work like a small randomised trial inside the app. The price is that random recommendations are worse for people, which is why companies collect so few.

## Labels

| Label | Definition | Watch out |
|---|---|---|
| Click | In the main feed: played past 7 seconds, or to the end if shorter | Closer to "didn't skip" than to a tap |
| Long view | Played 18 seconds, or the whole video if shorter | Short videos earn it easily. This came back to bite in M5 |
| Watch time | Seconds played | Extremely skewed, so it is capped and modelled as `log(1 + seconds)` |

## The traps

### 1. Statistics from the future

KuaiRand supplies a file of video statistics averaged over the **whole month**. Used as a feature for predicting 25 April, it would contain 8 May. The model would look brilliant offline and fail live. This is **data leakage**.

The project never loads that file, and a test enforces it. Statistics are rebuilt from the logs, day by day, using only earlier days.

> **Rule:** for every feature, ask "could I have known this at the moment of the prediction?"

### 2. Repeated events

16,580 training events appeared twice. Left in, those views would have counted double. Cleaning keeps one row per (person, video, timestamp).

### 3. Video age

Every video in the pool was uploaded between 9 and 11 April. In training they are days old, and in testing they are weeks old. A model using "age" would face values it has never seen, so upload date is not a feature.

### 4. Suspicious snapshots

`user_active_degree` describes how active a person is, with no date. It may summarise the test period, so it was left out.

### 5. Missing durations

239 videos have no length, and their long-view label looks wrong (2% instead of 9%). They are excluded wherever that label matters.

## Is the randomness really random?

"The documentation says so" isn't evidence. If videos are drawn evenly, counts per video should follow a **Poisson** distribution, whose variance equals its mean. So variance divided by mean should be about 1.

- **Over the whole period it was about 6.** Not even!
- **Why:** some videos left the pool, dropping from 7,583 to 7,214. Judged day by day, among videos still in the pool, the ratio is 1.01 to 1.13.
- **A second rule:** people were almost never shown a video they had already seen. 624 cases were found where about 7,440 would be expected.
- **What stayed unexplained:** the most popular videos were still shown about 3% too rarely. M5 later found a bigger version of this.

This matters because off-policy evaluation divides by the chance of each impression:

```
chance = 1 / (videos still in the pool that day - videos this person has already seen)
```

Get it wrong, and every M5 estimate is wrong.

## The idea that died: predicting return

The original plan included predicting whether someone comes back. A check on 147,989 sessions killed it:

- 98.7% of sessions are followed by another within 24 hours. There is almost nothing to predict.
- Within 4 hours it varies (70%), but that mostly tracks the time of day.
- The link with how a session went was a correlation of about 0.004.

Dropping it early saved building a useless part of the ranker. **Checking whether a label carries information is cheaper than training a model on it.**

## Splitting by time

A random split would let the model train on Tuesday and be tested on Monday. In real use, the future is never available. So:

```
8 April ───── train ───── 21 | 22 ── tune ── 28 | 29 ── final test ── 8 May
```

`check_training_window` raises an error if any training row is as late as the first random impression.

## Check yourself

1. Why is a 53% click rate on normal recommendations not evidence of a good model?
2. The variance-to-mean ratio was 6. Name two different explanations, and how to tell them apart.
3. Someone suggests adding "total likes of the video" from the statistics file. What do you ask?

<details><summary>Answers</summary>

1. The videos were chosen because those people were likely to click. It measures the match, not the quality of the video or of a new model.
2. The draw is uneven, or the pool changes over time. Compute the ratio per day among videos still in the pool. If it falls to about 1, it was the pool.
3. "Likes up to when?" If the total includes days after the prediction, it leaks.
</details>
