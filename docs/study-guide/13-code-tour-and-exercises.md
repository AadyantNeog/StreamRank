# 13. Code tour and exercises

All code is in `src/streamrank/`. Run commands from the project folder.

## A reading order

About 4,200 lines. Read these ten files first, in this order:

| # | File | Look for |
|---|---|---|
| 1 | [data.py](../../src/streamrank/data.py) | `check_training_window`, `past_rows`, `video_stats` |
| 2 | [metrics.py](../../src/streamrank/metrics.py) | `user_metrics`: every person's list at once, without a loop |
| 3 | [two_tower.py](../../src/streamrank/two_tower.py) | `in_batch_loss`: the heart of M2 in ten lines |
| 4 | [ranker.py](../../src/streamrank/ranker.py) | `CrossLayer`, then `negatives` in `train_ranker` |
| 5 | [rank_eval.py](../../src/streamrank/rank_eval.py) | How `tune` and `test` are kept apart |
| 6 | [ope.py](../../src/streamrank/ope.py) | `Evaluator.estimate`: five estimators in a few lines |
| 7 | [online.py](../../src/streamrank/online.py) | The Lua script `APPLY_EVENT` |
| 8 | [stream.py](../../src/streamrank/stream.py) | `finish_batch`: the order of writing and committing |
| 9 | [service.py](../../src/streamrank/service.py) | `choose`, `rank`, `Shadow` |
| 10 | [release_check.py](../../src/streamrank/release_check.py) | `check_quality`, `check_meaning` |

**The tests are documentation too.** `tests/test_ope.py` shows what "doubly robust" means better than any text.

## Which command does what

| Question | Command | Needs |
|---|---|---|
| Does the whole thing work? | `python -m streamrank.demo` | Docker |
| How good is each retrieval idea? | `python -m streamrank.ablate` | GPU helps |
| Clicks or engagement? (tuning slice) | `python -m streamrank.rank_eval check` | GPU helps |
| Do live and offline features match? | `python -m streamrank.parity` | Docker, after a replay |
| How fast is it? | `python -m streamrank.loadtest` | The API running |
| Which bandit wins? | `python -m streamrank.simulate bandits` | GPU, about 6 minutes |
| Do the estimators work? | `python -m streamrank.sim_ope` | GPU |
| Is this model safe? | `python -m streamrank.release_check VERSION` | Docker |

Put `.venv\Scripts\` before `python`.

## Exercises

Try each before looking anything up. Use the **tuning slice** only.

### Warm-up: by hand

1. Relevant items are at positions 2 and 5, and there are two in total. Compute NDCG@10.
2. Weights are 0, 0, 10, 0, 10, 0, 0, 0, 0, 0. What are the average weight and the effective rows?
3. A policy picks evenly from 200 of 7,000 videos. What weight does a match get? What share of rows match?

<details><summary>Answers</summary>

1. (0.63 + 0.39) / 1.63 = 0.62
2. Average 2, effective rows 20² / 200 = 2
3. 7,000 / 200 = 35, and 200 / 7,000 = 2.9% of rows
</details>

### Rebuild the core

Write each from memory in an empty file, then compare.

4. `in_batch_loss`, with the logQ correction and the mask for repeated videos.
5. NDCG@k for one list.
6. IPS, SNIPS and DR for arrays of weights and rewards.
7. A cross layer.
8. An epsilon-greedy choice that also returns the probability of each slot.

### Break it and watch

Predict the result first. Undo your change afterwards.

9. Set `logq=False` in `Config`, then run `python -m streamrank.evaluate`. What happens to NDCG@10?
10. Set `negatives=0` in `RankConfig`, then run `rank_eval check`. Which ranker suffers?
11. In `daily_video_stats`, change `+ 1  # a day's events count from the next day on` to `+ 0`. Which test catches the leak?
12. In `online.py`, remove the `SADD` line that spots repeats. Which test fails?
13. Run `python -m streamrank.break_model off-by-one`, then the release check on the version it prints. Which checks fail, and why those?

### Extend it

14. **Fix the goal.** Add a watch-time weight to the ranker's score. On the tuning slice, can you gain watch time without losing long views? (`blend` already supports weights.)
15. **A new release check.** Smaller mix-ups of people would probably get through. Design a check that compares each person's vector with their own history.
16. **Order matters.** Replace the plain average of the last 20 videos with one that weights recent ones more. Does it help?
17. **Captions.** KuaiRand offers video captions. Give the video tower a multilingual text embedding, hide some videos from training, and measure how well those are ranked.
18. **A longer simulation.** Raise `ROUNDS` in `simulate.py`. Does Thompson overtake epsilon in the "Changing appeal" world?

For each: write down the question, the deciding metric and your prediction **before** running it. That habit is worth more than the result.

## Further reading

| Topic | Paper |
|---|---|
| The data | Gao et al., *KuaiRand*, CIKM 2022 |
| Two towers and logQ | Yi et al., *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations*, RecSys 2019 |
| Two-stage recommenders | Covington et al., *Deep Neural Networks for YouTube Recommendations*, RecSys 2016 |
| DCN-v2 | Wang et al., *DCN V2*, WWW 2021 |
| MMoE | Ma et al., *Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts*, KDD 2018 |
| Training on the whole space | Ma et al., *Entire Space Multi-Task Model*, SIGIR 2018 |
| HNSW | Malkov and Yashunin, *Efficient and Robust Approximate Nearest Neighbor Search Using HNSW Graphs*, 2016 |
| Doubly Robust | Dudík et al., *Doubly Robust Policy Evaluation and Learning*, ICML 2011 |
| SNIPS | Swaminathan and Joachims, *The Self-Normalized Estimator for Counterfactual Learning*, NeurIPS 2015 |
| Thompson sampling | Chapelle and Li, *An Empirical Evaluation of Thompson Sampling*, NeurIPS 2011 |
| MMR | Carbonell and Goldstein, SIGIR 1998 |
| Slate RL | Ie et al., *SlateQ*, IJCAI 2019 |

These references are from memory, so search by title.
