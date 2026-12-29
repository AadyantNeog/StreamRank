# 12. Glossary

| Term | Meaning | Chapter |
|---|---|---|
| **A/B test** | Show versions to random groups of people and compare | [10](10-releases.md) |
| **Ablation** | Adding or removing one part at a time to see what matters | [4](04-retrieval.md) |
| **ANN** | Approximate nearest neighbour search: fast, almost exact | [4](04-retrieval.md) |
| **At-least-once** | Every event arrives, and some arrive twice | [7](07-streaming-and-features.md) |
| **AUC** | Chance that a good item outscores a bad one | [3](03-evaluation.md) |
| **Bandit** | A system that learns from the results of its own choices | [9](09-bandits-and-simulator.md) |
| **Baseline** | The simple method a new one has to beat | [3](03-evaluation.md) |
| **Bootstrap** | Measuring uncertainty by resampling | [3](03-evaluation.md) |
| **Calibration** | Predicted chances match real rates | [3](03-evaluation.md) |
| **Canary** | Release to a few people first | [10](10-releases.md) |
| **Cold start** | A new person or video with no history | [4](04-retrieval.md) |
| **Coordinated omission** | A load tester that slows down with the server and hides delays | [8](08-serving.md) |
| **Data leakage** | Training on information that wouldn't be available in real use | [2](02-data.md) |
| **DCN-v2** | A network with layers that multiply features together | [5](05-ranking.md) |
| **DM** | Direct method: trust a reward model | [6](06-off-policy-evaluation.md) |
| **Doubly Robust** | Model guess plus weighted correction. Right if either half is | [6](06-off-policy-evaluation.md) |
| **ef** | How many candidates HNSW keeps while searching | [4](04-retrieval.md) |
| **Effective sample size** | How many equal rows the weighted rows are worth | [6](06-off-policy-evaluation.md) |
| **Embedding** | A learned list of numbers standing for something | [4](04-retrieval.md) |
| **Epsilon-greedy** | Usually the best, sometimes random | [9](09-bandits-and-simulator.md) |
| **Feature store** | Keeps features for live use and training, with the same meaning | [7](07-streaming-and-features.md) |
| **Feedback loop** | A system trained on data it caused | [1](01-big-picture.md) |
| **Goodhart's law** | A measure stops working once it becomes the target | [1](01-big-picture.md) |
| **HNSW** | A layered graph for nearest-neighbour search | [4](04-retrieval.md) |
| **Id dropout** | Hiding ids in training, so the model copes with unknown ones | [4](04-retrieval.md) |
| **Idempotent** | Doing it twice equals doing it once | [7](07-streaming-and-features.md) |
| **Impression** | One video shown to one person | [2](02-data.md) |
| **In-batch negatives** | Other people's items used as wrong answers | [4](04-retrieval.md) |
| **IPS** | Weighting logged rewards by the inverse of their chance | [6](06-off-policy-evaluation.md) |
| **Log-odds (logit)** | `log(p / (1-p))`: a chance on an unlimited scale | [3](03-evaluation.md) |
| **logQ** | Correction for popular items being sampled more often | [4](04-retrieval.md) |
| **Long view** | 18 seconds, or the whole video if shorter | [2](02-data.md) |
| **MMoE** | Several shared layers, mixed differently for each task | [5](05-ranking.md) |
| **MMR** | Building a list that trades score for variety | [9](09-bandits-and-simulator.md) |
| **NDCG** | Ranking quality, with more credit near the top | [3](03-evaluation.md) |
| **Negative transfer** | Tasks harming each other in a shared network | [5](05-ranking.md) |
| **Non-inferiority** | Being sure it isn't meaningfully worse | [10](10-releases.md) |
| **Offset** | A consumer's place in the event log | [7](07-streaming-and-features.md) |
| **Online / offline store** | Latest values, fast / full history, cheap | [7](07-streaming-and-features.md) |
| **Overlap (support)** | The logs must sometimes show what the new policy would pick | [6](06-off-policy-evaluation.md) |
| **p99** | 99% of requests are at least this fast | [8](08-serving.md) |
| **Parity** | Live and offline features being equal | [7](07-streaming-and-features.md) |
| **Platt scaling** | Two numbers that repair calibration | [3](03-evaluation.md) |
| **Point-in-time** | Using only what was known at that moment | [7](07-streaming-and-features.md) |
| **Policy** | A rule for choosing what to show | [6](06-off-policy-evaluation.md) |
| **Propensity** | The chance that something was shown | [6](06-off-policy-evaluation.md) |
| **Recall** | The share of the right items that were found | [4](04-retrieval.md) |
| **Regret** | What is lost compared with the best possible choice | [9](09-bandits-and-simulator.md) |
| **Selection bias** | Data chosen by a process related to the result | [2](02-data.md) |
| **Shadow mode** | A new model answers, and nobody sees it | [10](10-releases.md) |
| **Shrinkage** | Pulling estimates towards average when data is thin | [9](09-bandits-and-simulator.md) |
| **Slate** | A whole list shown together | [9](09-bandits-and-simulator.md) |
| **SNIPS, SNDR** | IPS and DR divided by the weights that turned up | [6](06-off-policy-evaluation.md) |
| **Temperature** | Stretches scores before a softmax | [4](04-retrieval.md) |
| **Thompson sampling** | Acting on a random draw from your uncertainty | [9](09-bandits-and-simulator.md) |
| **Train/serve skew** | A feature meaning different things in training and live | [7](07-streaming-and-features.md) |
| **Two-tower** | Separate networks for person and item, joined by a dot product | [4](04-retrieval.md) |
