# 6. Off-policy evaluation

**The question:** what *would* have happened if our model had been choosing, using only logs from a different system?

M3 could only judge how a model re-orders videos that were already shown. This chapter estimates what happens when it may pick freely.

## Vocabulary

| Word | Meaning | Here |
|---|---|---|
| Policy | A rule for choosing | "Pick evenly from the model's top 50" |
| Logging policy | The one that made the data | KuaiRand's random slots |
| Target policy | The one we want to judge | Our rankers |
| Propensity | The chance the logging policy picked this video | About 1 in 7,000 |
| Reward | What we count | Long view, click, seconds |

## IPS: inverse propensity scoring

**Idea:** use the rows where the logs happen to agree with our policy, and count each one more, to make up for how rarely that happens.

```
weight = chance our policy picks it / chance the logs picked it
IPS    = average of (weight × reward)
```

**Example.** Our policy picks evenly from its top 50, and about 7,000 videos were possible. If a logged video is in the top 50:

```
weight = (1/50) / (1/7000) = 140
```

Otherwise the weight is 0. So about 1 row in 140 counts, 140 times over.

**Why it works.** A video that our policy likes and the logs rarely show appears rarely and gets a big weight. The two cancel exactly, so on average IPS is right, *if the propensities are right*.

**Its weakness is noise.** Few rows carry all the weight.

## Effective sample size

```
ESS = (sum of weights)² / (sum of squared weights)
```

"How many equally weighted rows is this worth?" For our test slice:

| Policy | Rows | Effective rows |
|---|---|---|
| Top 200 | 864,687 | about 23,800 |
| Top 50 | 864,687 | about 5,900 |
| Top 10 | 864,687 | about 1,150 |

A policy that always picks its single best video would be left with roughly 120. This is why the project evaluates "top k" policies.

The rule for "usable" was set in advance: at least 500 effective rows, and an interval within 10% of the estimate.

## Five estimators on one tiny example

Five logged rows. Four videos were possible, each with a 1/4 chance. Our policy always picks one, so a match has weight 4. A reward model predicts 0.55 for our policy's pick each time.

| Row | Match? | Weight | Reward | Model's guess for the logged video |
|---|---|---|---|---|
| 1 | Yes | 4 | 1 | 0.5 |
| 2 | No | 0 | 0 | 0.1 |
| 3 | Yes | 4 | 0 | 0.6 |
| 4 | No | 0 | 1 | 0.3 |
| 5 | No | 0 | 1 | 0.4 |

| Estimator | Calculation | Result |
|---|---|---|
| **IPS** | (4×1 + 4×0) / 5 | 0.80 |
| **SNIPS** | (4×1 + 4×0) / (4+4) | 0.50 |
| **DM** | Trust the model | 0.55 |
| **DR** | 0.55 + [4×(1-0.5) + 4×(0-0.6)] / 5 | 0.47 |
| **SNDR** | 0.55 + [4×(1-0.5) + 4×(0-0.6)] / 8 | 0.50 |

By luck, two of five rows matched instead of one in four. IPS doesn't notice, and overshoots. **SNIPS** divides by the weights that actually turned up.

## Doubly Robust

DR starts from the model's guess (steady, possibly wrong) and corrects it with the weighted *errors* of that model on real rows.

- **If the model is right,** errors average zero, and bad propensities do no harm.
- **If the propensities are right,** the correction fixes any model error.

You need only one of the two to be right, hence the name. It is also usually less noisy than IPS, because errors are smaller than rewards.

**Never use DM alone.** In our simulator it was wrong in every one of 200 repeats, by 3 to 8 points, while giving a tiny interval. *Precise and wrong is the worst combination.*

## The hidden rule

If the propensities are right, **the average weight must be 1**. That is a free test of your assumptions.

We found 0.89 to 0.98 for personalised policies. So the app showed people *fewer* of their best matches than an even draw would. We checked:

- It happens every day, and for all large groups of people. So it isn't a glitch.
- The popularity gap from M0 explains it for the popularity policy, but not for personal ones.
- The likely cause is an extra filter, such as videos seen elsewhere. The data can't prove it.

**What to do when an assumption fails?** Don't hide it, and don't give up:

| Estimator | What it assumes about the missing picks |
|---|---|
| IPS | They would have earned **nothing**, so it is a rough lower bound |
| SNIPS, SNDR | They would have earned **the same as the others** |

SNDR became the main estimate, *decided on the tuning slice*, with IPS shown as a lower bound.

**Then we tested that choice.** In the simulator we planted the same kind of hidden rule. IPS was off by about 3 points, and its 95% interval held the truth only 33% of the time for the top 50. SNDR stayed right 96% of the time.

## What we learned

| Top 50, final test | Long views /100 | Clicks /100 | Watch time |
|---|---|---|---|
| Random video | 8.9 | 18.3 | 7.1s |
| Popularity | 24.7 | 35.4 | 13.9s |
| Click ranker | 25.5 | 41.3 | 15.0s |
| Engagement ranker | 28.5 | 38.5 | 14.9s |
| **Two-tower + engagement** | **29.9** | **41.5** | **17.3s** |

In the top 10, 41% of the engagement ranker's picks were 18 seconds or shorter, against 10% for the click ranker.

## Limits

1. **One slot, not a list.** In the simulator, the top 10 was estimated at 30 long views per 100, but a whole list of them gave about 25, because people get bored. Off-policy estimates of single videos can't see that.
2. **No free lunch.** If the logs never show something, nothing can tell you how it would do. This is the *support* or *overlap* condition.
3. **The test slice was reused** after M3.

## Why logging probabilities matters

KuaiRand never stated its propensities, so we had to work them out, and got them slightly wrong. Our own API logs the exact chance with every impression. **It costs nothing at serving time and can't be recovered later.**

## Check yourself

1. The average weight is 0.9. What does that tell you?
2. Why not evaluate "always show the best video"?
3. DR and IPS disagree. Which do you believe?
4. Could these methods be used on KuaiRand's *normal* recommendations?

<details><summary>Answers</summary>

1. The propensities are off, or some picks were impossible in the logs. IPS will be too low.
2. About one row in 7,000 would match, leaving far too little data.
3. Look at the average weight, the effective rows and the reward model's errors first. If the weights average 1 and there is plenty of data they should agree, so a disagreement is a symptom to investigate.
4. Not directly. Their propensities are unknown, and many videos had practically no chance of being shown.
</details>
