# 12. Interview prep

## Pitches

### 30 seconds

> I built a short-video recommender on real app logs, from event streaming to a live API with automatic release checks. What makes it interesting is the evaluation: the data contains randomly shown videos, so I could measure models fairly. That exposed something important. My first rankers looked good by the usual test but actually lost to a simple popularity list, because they'd only learned from videos the app chose to show.

### 2 minutes

Add, in this order:
1. **The question:** clicks or engagement? Long views rose 12% and clicks fell 7% with free choice, but watch time didn't move, because the ranker favoured short videos.
2. **The system:** two stages, 27ms p99 at 150 requests a second on a laptop, and live features that match training exactly, even after a crash.
3. **The release check:** I broke models on purpose. One got through, and that taught me what was missing.

**Then stop.** Let them choose where to dig.

## Four stories

Use **situation → what I expected → what happened → how I found out → what changed.**

### 1. The ranker that lost to popularity
- **Expected:** a neural ranker easily beats a popularity list.
- **Happened:** 0.44 against 0.489, with a healthy AUC of 0.71 on normal traffic.
- **Found out:** trained on shown videos only, it never saw what the app rejected. I tested the idea by adding random videos as negatives.
- **Changed:** 0.51. The usual metric went *down* while the model got better.

### 2. The data that broke its own rule
- **Expected:** weights that average 1.
- **Happened:** as low as 0.89.
- **Found out:** checked by day, person type and rank. The app was skipping some best matches.
- **Changed:** a sturdier estimator and a lower bound, then a test of that choice in a simulator with the same flaw planted.

### 3. The release check that failed
- **Expected:** quality, parity and speed checks catch a broken model.
- **Happened:** a model with two outputs swapped passed and went live.
- **Found out:** I was attacking my own check.
- **Changed:** a check on meaning, tested on a break it hadn't seen.

### 4. The two-second mystery
- **Expected:** steady latency.
- **Happened:** a rare 2,041ms request.
- **Found out:** timed `localhost` (2,052ms) against `127.0.0.1` (15ms). Windows tries IPv6 first.
- **Changed:** the address, and connections opened at start-up.

## Questions and strong answers

### About the project

**Why does it only beat popularity by 0.05 NDCG?**
Popularity is strong here: it already contains the app's own judgement. In more tangible terms, that gap is an estimated 21% more long views per pick (29.9 against 24.7).

**What is the weakest part?**
There are no real users. I can show the system is correct and the estimates are careful, but not that people would be happier. After that, the goal: long views favour short videos.

**Is it production-ready?**
Production-*style*. It has versioning, checks, rollback and crash-safe streaming. It lacks redundancy, monitoring, access control, privacy handling and real traffic.

**Did you use AI tools?**
Answer truthfully, then show understanding: explain why each choice was made, and what you'd change.

### Machine learning

**Explain logQ.**
In-batch negatives come from what people watched, so popular videos appear as wrong answers more often and get pushed down. Subtracting the log of that chance during training cancels it. Not when serving.

**Why not just use logged skips as negatives?**
They *are* in the training data. But they're skips among videos the app thought suitable. The model also needs contrast with everything the app never showed.

**Isn't labelling unseen videos as "not watched" wrong?**
About 9% of the time, yes. It is still a strong net signal, and the probability shift is corrected afterwards. I checked on random impressions, which don't share that assumption.

**When would MMoE help?**
When goals conflict. Mine mostly agreed.

**Why does your ranker need calibration if ranking only needs order?**
For off-policy estimates, for comparing with thresholds, and because the "meaning" release check relies on it.

**How would you handle new videos?**
Now: their author, length and topics, plus an "unknown id" embedding. Better: embeddings of their captions. And exploration, so they get a chance to be seen.

### Evaluation

**IPS in one sentence?**
Weight each logged reward by how much more often the new policy would make that choice.

**When does it fail?**
When propensities are wrong, when the logs never show what you'd pick, or when a few rows carry all the weight. I check the average weight and the effective sample size.

**You used the test set twice.**
Yes. M3's comparison was planned and run once. M5 was a follow-up on the same slice, and I label it that way. Choices were made on the tuning slice, except adding two more training runs.

**How do you know +1.2% isn't noise?**
The interval on the paired difference excludes zero, and all three training runs agree. For watch time they didn't, so I call that weak.

### Systems

**How do you guarantee exactly-once?**
I don't guarantee exactly-once *delivery*. I accept repeats and make processing idempotent, which gives the same final state. I tested that by killing the consumer.

**Why Redis *and* Parquet?**
Different questions. Redis answers "what is true now?" for one person in under a millisecond. Parquet answers "what happened?" across everyone.

**How would you serve 100 times more traffic?**
More stateless API machines behind a load balancer. Batch the ranker on GPUs. Split Redis by person, and replicate Qdrant. The first limit was Python processes, each needing 1.7GB.

**And 1,000 times more videos?**
At 4.37M, retrieval of 500 took 11.6ms. Beyond that: split the index across machines, compress the vectors, and accept slightly lower recall.

**What would you monitor?**
Speed and errors, but also the average predicted against real rates, how much lists change, the share of new videos, feature freshness, and live against offline features on a sample.

### Traps

**"So engagement ranking is better?"**
Better at long views. Worse at clicks, and no better on watch time. Which matters is a product decision.

**"Your bandit improves watch time by 11%!"**
In a simulator I built. It shows learning can work under those assumptions, not that people would watch more.

**"Why not deep reinforcement learning?"**
It needs long-term feedback, which this data lacks. In a simulator it would learn my assumptions.

## If you don't know

"I haven't tested that. My guess is X because Y, and I'd check by Z." That is a better answer than bluffing, and it is how this project was built.

## Questions to ask them

- How do you know your offline metrics predict online results?
- Do you log propensities or run any randomised traffic?
- What was the last model you rolled back, and how did you notice?
