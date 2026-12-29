# 5. Ranking

**Job:** put about 500 videos in the right order, using everything we know about the person *and* the video together.

## The network

```
person id, video id, 24 features, topics, feed, last 20 long views, 3 video statistics
                              │
                    x0: 282 numbers
                              │
              3 cross layers (DCN-v2)         learns combinations
                              │
                    deep layer of 256          learns everything else
                              │
              shared layer of 128 (or MMoE)
                    │         │         │
                  click   long view   watch time
```

About 1.7 million parameters, of which 1.46 million are embeddings. That is typical: recommenders are mostly lookup tables with a small network on top.

## DCN-v2: learning combinations

Some signals only matter together. "Short video" and "late evening" mean little alone, and more in combination. An ordinary network can learn such products, but inefficiently. A **cross layer** builds them in:

```python
x_next = x0 * (W @ x + b) + x
```

- `W @ x` mixes the current features.
- Multiplying by `x0` creates products with the original inputs. One layer gives pairs, two give triples, and so on.
- `+ x` keeps what was already learned (a residual connection).

**Low rank.** A full `W` would need 282 × 282 = 79,524 numbers per layer. We split it into two thin matrices through 64 numbers: 282 × 64 × 2 = 36,096. Less memory, less overfitting.

## Multi-task learning

One network predicts three things. Reasons to do that:

- **Regularisation.** Clicks are common (47% of training rows) and long views rarer (34%). The common signal helps shape the shared layers.
- **Cost.** One pass gives all three.
- **Flexibility.** You can re-weight goals without retraining.

**The risk is negative transfer:** if the tasks conflict, they pull shared layers in different directions and all get worse.

### MMoE, and why we dropped it

**Multi-gate mixture-of-experts** gives each task its own blend of several shared layers ("experts"). The gate is a softmax: "for this input, 70% expert 1, 30% expert 3".

It fixes negative transfer. We measured it against one shared layer:

| Final test | NDCG@10 | Long view@5 |
|---|---|---|
| Shared layer | 0.439 | 15.2% |
| MMoE | 0.438 | 15.1% |

No gain, so the simpler one is live. Our three tasks mostly agree, so there was no conflict to fix. **A cure is only useful if you have the disease.**

### What the extra tasks did

Tuning chose to rank by the long-view output *alone* (weights 0, 1, 0). Yet training on all three goals still beat training on long views only. The extra tasks helped by improving the shared layers, not by adding to the score.

## The big mistake: rankers that lost to popularity

The most important lesson in the project.

**What happened.** The first rankers scored about 0.44, below popularity's 0.489. On normal traffic they looked fine (AUC 0.71).

**Why.** They were trained on videos the app *chose to show*. They learned: "given that the app picked this for you, will you like it?" They were then asked: "out of all videos, which will you like?" That is a different question.

Among shown videos, all were reasonable matches, so *being a match* never varied, and the model couldn't learn that it matters. The information "the app didn't show you this" was missing entirely. This is **sample selection bias**.

**The fix.** For each training impression, add one random video for the same person, labelled "not clicked, not watched".

| Trained on | NDCG@10 | AUC on normal traffic |
|---|---|---|
| Shown videos only | 0.443 | **0.71** |
| Plus one random video each | **0.515** | 0.68 |
| Plus four | 0.514 | 0.65 |

**Look at the last column.** By the usual test, the fix made things *worse*. A team without random data would have rejected it.

> **Interview gold:** "Our offline metric went down when the model got better, and only randomised data told us."

**Is it honest to label unseen videos as "not watched"?** Not entirely: about 9% would have been long views. It works because it is right far more often than wrong, and equally wrong for everyone. The cost is that probabilities come out too low, which brings us to calibration.

## Calibration after negative sampling

Half the training rows are now guaranteed "no". So the model predicts 8.7% clicks where the truth is 18.3%.

The order is unaffected, but the numbers can't be used as probabilities. **Platt scaling**, fitted on the tuning slice, brings the average to 17.2% and cuts the typical error from 12.5 to 2.2 points.

## Clicks vs engagement: a fair comparison

How do you compare two *goals* and not two *models*?

| Kept identical | Changed |
|---|---|
| Inputs, rows, layers, random seeds | Which outcomes the network is trained on |

- Each ranker was tuned for **its own** goal, so neither was handicapped. All peaked at 5 epochs.
- A long-view-only ranker served as a **control**: is any gain due to multi-tasking, or just to a better target?

**Result, final test:** long views +0.18 points (+1.2%), clicks -0.27 points (-1.0%), watch time +0.06s (+0.5%, shaky).

**Why so small?** Re-ordering about 18 random videos leaves little room to differ. With 7,000 to choose from, M5 found +12% and -7%. **The size of an effect depends on how much freedom the model has.**

## Combining the stages

Adding the two scores beats either alone: 0.446, against 0.436 for retrieval and 0.439 for ranking. They are trained differently (one compares videos within a batch, the other judges single impressions), so they make different mistakes.

## Check yourself

1. A colleague's ranker has a great AUC on logged traffic. What do you ask?
2. Why did adding *wrong-ish* labels make the model better?
3. When would MMoE have been worth it?
4. Predicted click rate is half the real one. Is the ranking broken?

<details><summary>Answers</summary>

1. How does it do on videos the old system wouldn't have shown? Is there any randomised data? Does it beat popularity?
2. They gave the model contrast between matches and non-matches, which shown videos lack. The noise was small next to that.
3. If the tasks conflicted, for example clicks on misleading thumbnails against satisfaction ratings.
4. Not necessarily. Any increasing distortion keeps the order. It breaks anything that uses the number as a probability.
</details>
