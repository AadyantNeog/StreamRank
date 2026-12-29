# StreamRank study guide

Notes for understanding, explaining and extending this project.

## How to use it

| Your goal | Read |
|---|---|
| Understand the whole project | Chapters 1 to 10, in order |
| Interview tomorrow | This page, [11](11-design-decisions.md), then [12](12-interview-prep.md) |
| Look up a word | [13](13-glossary.md) |
| Learn by doing | [14](14-code-tour-and-exercises.md) |

Each chapter ends with questions. Answer them out loud before opening the answers. If you can't explain something without the page in front of you, you don't know it yet.

## Chapters

| # | Chapter | What you will be able to explain |
|---|---|---|
| 1 | [The big picture](01-big-picture.md) | What the system does, and why it is a loop |
| 2 | [The data and its traps](02-data.md) | Why random impressions matter, and what leaks |
| 3 | [Measuring quality](03-evaluation.md) | NDCG, AUC, intervals, and test discipline |
| 4 | [Retrieval](04-retrieval.md) | Two towers, in-batch negatives, logQ, HNSW |
| 5 | [Ranking](05-ranking.md) | DCN-v2, MMoE, selection bias, calibration |
| 6 | [Off-policy evaluation](06-off-policy-evaluation.md) | IPS, Doubly Robust, and when to distrust them |
| 7 | [Streaming and features](07-streaming-and-features.md) | Point-in-time features, parity, exactly-once effects |
| 8 | [Serving and speed](08-serving.md) | The 30ms budget, and where the time went |
| 9 | [Bandits and the simulator](09-bandits-and-simulator.md) | Exploration, Thompson sampling, MMR, and simulator honesty |
| 10 | [Safe releases](10-releases.md) | Shadow mode, checks, rollback |
| 11 | [Design decisions](11-design-decisions.md) | Every major choice, its alternatives and its price |
| 12 | [Interview prep](12-interview-prep.md) | Pitches, questions with answers, stories |
| 13 | [Glossary](13-glossary.md) | Every term in one line |
| 14 | [Code tour and exercises](14-code-tour-and-exercises.md) | Where things live, and what to try |

## The project in one minute

StreamRank recommends short videos using real logs from the Kuaishou app. A request takes four steps: look up what we know about the person, find about 500 promising videos, score them carefully, and show ten, with a little deliberate randomness. Every event flows back in, so the features stay fresh and the logs can be used to evaluate the next model. New models go through an automatic check before anyone sees them.

What makes it more than a pile of tools is a **question**: does ranking for deeper engagement beat ranking for clicks? And a **method** for answering it fairly: the data contains videos that were shown at random.

## Numbers to know by heart

| Number | Meaning |
|---|---|
| **0.446 vs 0.398** | NDCG@10 on the final test: retrieval plus ranking, against popularity |
| **+1.2% / -1.0%** | Long views and clicks, engagement ranker against click ranker, re-ordering short lists |
| **29.9 vs 24.7 vs 8.9** | Estimated long views per 100 picks: full system, popularity, random (top 50) |
| **0.485 → 0.528** | NDCG@10 of the two-tower model before and after logQ (tuning slice) |
| **0.44 → 0.51** | NDCG@10 of the rankers before and after adding never-shown videos (tuning slice) |
| **99.9% at 11.6ms** | Recall and p99 for the top 500 of 4.37M videos. Exact search took 55ms |
| **27ms p99 at 150/s** | API speed in M4. Later runs on a busier laptop were slower: 35ms at 100/s |
| **2,599,185** | Events streamed with live and offline features matching exactly |
| **7,583** | Videos in the random pool |

Slices differ, so never compare a tuning number with a test number.

## Five ideas that carry the whole project

1. **What gets logged depends on what was shown.** Almost every hard problem here is a version of this.
2. **A model is only as good as the test it faces.** A biased test would have hidden our biggest mistake.
3. **Know the chance of everything you show.** Without logged probabilities, past data can't fairly judge a new model.
4. **Compute a feature once, in one place.** Two implementations will drift apart.
5. **Say what didn't work.** The failures are the most convincing part.
