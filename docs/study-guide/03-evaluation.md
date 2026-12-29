# 3. Measuring quality

## What is being measured

For each person, take the random videos they were shown (a median of 18 in the test slice). Ask the model to put them in order. Then look at what the person really did: did the good ones end up on top?

Because the videos were random, no model gets credit for repeating the app's old choices.

## NDCG: is the good stuff near the top?

**Discounted cumulative gain** gives each relevant item credit that shrinks with position:

```
DCG = sum over positions i (starting at 1) of  relevance_i / log2(i + 1)
```

Position 1 is worth 1.00, position 2 is worth 0.63, position 3 is worth 0.50, position 5 is worth 0.39.

**Worked example.** Four videos, two long views, and the model puts them at positions 1 and 3:

```
DCG   = 1.00 + 0.50 = 1.50
Ideal = 1.00 + 0.63 = 1.63     (both at the top)
NDCG  = 1.50 / 1.63 = 0.92
```

"@10" means only the top 10 count. Dividing by the ideal puts every person on the same 0 to 1 scale.

**Quirks worth knowing**
- It is undefined for people with no long views (or only long views). They are left out, and the count is reported.
- Random ordering doesn't score 0. On the tuning slice it scored 0.396. Always show the random baseline.
- It depends on list length. Tuning lists are shorter, so tuning scores are higher. Never compare across slices.

## AUC: does a good video beat a bad one?

The chance that a randomly picked long view is scored above a randomly picked non-long view. 0.5 is guessing, 1.0 is perfect.

**Worked example.** Long views score 0.9 and 0.4. Others score 0.5 and 0.2. Of the four pairs, three are the right way round (0.4 loses to 0.5), so AUC = 0.75.

We compute it **within each person**, then average. A single AUC over everyone would reward knowing *who* watches a lot, which doesn't help anyone choose a video.

| | NDCG@10 | AUC |
|---|---|---|
| Cares about | The top of the list | Every pair equally |
| Good for | What people see | Overall ordering ability |

In M1 the two disagreed: the two-tower model won on AUC and lost slightly on top-5 long views. That is information, not a nuisance.

## Top-5 averages: speaking human

"NDCG rose by 0.005" means nothing to a product manager. "Long views in the top 5 rose from 14.96% to 15.14%" does. So the project also reports the click rate, long-view rate and watch time of each person's top 5.

## Uncertainty: resampling people

One number without a range is a rumour. We use the **bootstrap**:

1. Draw as many people as we have, *with replacement*.
2. Compute the metric.
3. Repeat 1,000 times.
4. The middle 95% of results is the interval.

**Why people, and not rows?** One person's rows are related to each other. Treating 865,276 rows as independent would give falsely narrow intervals. This is a *cluster* bootstrap.

**Why compare on the same people?** Both models are scored on every person, and the *difference* is resampled. Some people are easy and others hard, and that noise cancels. In M3 each model's long-view rate was uncertain by about ±0.23 points, but their difference only by ±0.07.

**What the interval doesn't cover:** luck in training. Neural networks change with the random seed. So models were trained three times, and results from each run are reported. In M3, watch time looked solid by its interval, yet one of the three runs showed nothing.

## Test discipline

Every time you look at the test set and then change something, some of its luck leaks into your choices. Do it often enough and the score becomes fiction.

How it was handled here:

| Rule | How |
|---|---|
| Choose on the tuning slice only | `evaluate.py` uses it unless told otherwise |
| Decide the deciding metric first | It is written in the docstring of `rank_eval.py` |
| Freeze settings before the test | Saved to `docs/m3_choices.json` |
| Do a dry run on tuning data | It caught a broken calibration step before the test was spent |
| Score the test once | Output kept in `docs/m3_final_test.txt` |
| Admit reuse | M5 used the slice again and says it is a follow-up |

## Baselines

- **Random** checks the *ruler*. If its AUC isn't about 0.5, the evaluation code is broken.
- **Popularity** checks the *model*. It is personal to nobody and trivial to build, yet it tied with our first two-tower model and beat our first rankers.
- Two popularity versions were tried. Counting long views (0.489) beat the long-view *rate* (0.443), because the count also contains how often the app chose to show the video, which is itself a sign of quality.

## Calibration

A model is **calibrated** if, among videos it gives 20%, about 20% are watched. Ranking only needs the right *order*. Calibration matters when you use the number itself: comparing with a threshold, adding goals together, or estimating rewards in M5.

**Calibration error** here: sort predictions, cut them into 10 equal groups, and average the gap between predicted and observed rates.

**Platt scaling** repairs it with two numbers: `new log-odds = a × old log-odds + b`. As long as `a` is positive, the order can't change.

For the live ranker's long-view output, `a = 0.16` and `b = -1.60`. The small `a` says the raw model is badly **overconfident**: it spreads its predictions about six times too wide in log-odds.

## Check yourself

1. A model has AUC 0.65 and random has 0.50, but NDCG@10 is 0.44 and random is 0.40. Is that suspicious?
2. Why resample people instead of impressions?
3. Two models' intervals overlap. Can one still be reliably better?

<details><summary>Answers</summary>

1. No. NDCG has a high floor that depends on list length and on how common long views are. Compare each metric with its own baseline.
2. Impressions from the same person are correlated, so treating them as independent makes intervals too narrow.
3. Yes. What matters is the interval of the *difference*, measured on the same people.
</details>
