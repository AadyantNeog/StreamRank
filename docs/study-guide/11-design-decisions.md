# 11. Design decisions

For each: what was chosen, what else was possible, why, and what it cost. Interviewers care more about the last column than the first.

## Scope and data

| Decision | Alternatives | Why | Price |
|---|---|---|---|
| **KuaiRand** | MovieLens, Open Bandit | It has random impressions *and* rich behaviour. MovieLens has no record of what was shown | No titles or pictures. One month only |
| **Pure version for models, 1K for scale** | The 46GB full version | Fast experiments on a laptop | Only part of each person's viewing is visible |
| **Time-based split** | Random split | Matches real use, no future leaks | Test videos are older than training ones |
| **Drop return prediction** | Keep it, as planned | 98.7% return within a day: nothing to learn | "Long-term satisfaction" is out of reach |
| **Rebuild statistics from logs** | Use the supplied file | The supplied one contains the future | More code |

## Models

| Decision | Alternatives | Why | Price |
|---|---|---|---|
| **Two stages** | One model over everything | A forward pass per video doesn't scale | Retrieval's misses are final |
| **Two-tower with in-batch negatives** | Matrix factorisation, sampled negatives | Handles features and new ids. Free negatives | Needs the logQ correction |
| **logQ correction** | A popularity bias, mixed negatives | Fixes the cause. The bias alone did nothing | None noticeable |
| **History and statistics off in retrieval** | Keep them on | No measurable gain | They might help elsewhere |
| **DCN-v2** | Plain network, transformer over history | Explicit feature combinations, small and fast | Ignores the order of recent videos |
| **Shared layer** | MMoE | Equal quality, simpler | Could suffer if goals conflict later |
| **One random negative per impression** | Four, or none | Fixes selection bias. Four gave no more | Probabilities need correcting |
| **Rank by long view + two-tower** | A weighted mix of all goals | The tuning slice chose it | Favours short videos (found later, in M5) |

## Evaluation

| Decision | Alternatives | Why | Price |
|---|---|---|---|
| **Judge on random impressions** | The app's normal logs | Normal logs reward copying the old system | Lists are short, and there is less data |
| **Bootstrap people** | Rows, or a formula | Rows from one person are related | Slower |
| **Average three training runs** | One run | Seeds change results | Three times the work |
| **Metric and settings fixed before the test** | Decide after | Prevents choosing the flattering number | No second chances |
| **"Top k" policies** | Always the best one | Keeps enough matching rows | Judges a slightly softer policy |
| **SNDR as the main estimate** | IPS, DR | The average weight was below 1 | Assumes missing picks are typical |

## Systems

| Decision | Alternatives | Why | Price |
|---|---|---|---|
| **Redpanda** | Kafka, a database queue | Kafka's interface in one small container | Smaller community |
| **Redis** | Postgres, a feature-store product | Sub-millisecond, and sorted sets fit exactly | Everything must fit in memory |
| **Parquet + DuckDB** | Postgres, Spark | No server, fast on one machine | Not for many writers at once |
| **Commit after writing, ignore repeats** | Transactions across systems | Simple, and survives crashes | Ids must be remembered (7 days) |
| **Lua script per event** | Several separate commands | All or nothing | Logic lives in a second language |
| **Qdrant** | FAISS, exact search | A server with filters, updates and storage | Overkill for 7,583 videos |
| **Read Qdrant's raw replies** | The friendly client | Halves the time | More fragile code |
| **One vector collection per model version** | Overwrite in place | Vectors from two models never mix, and rollback is instant | More storage |

## Exploration and releases

| Decision | Alternatives | Why | Price |
|---|---|---|---|
| **Epsilon 5% in every slot** | Thompson, last slot only | Nearly free, exact probabilities, five times more random data | About 1 video in 20 is a random shortlisted one |
| **Explore within the shortlist** | The whole catalogue | Random videos are at least plausible | Can't discover what retrieval always misses |
| **No slate RL** | Train one in the simulator | Results would only reflect our own assumptions | Not on the CV |
| **Non-inferiority check** | New must win | Routine retraining should pass | Small losses can add up |
| **Shadow on 20%** | Every request | Full shadowing slowed real answers | Slower to collect 500 |

## Decisions that changed

Being able to say "I changed my mind because..." is a strong signal.

| At first | Then | Because |
|---|---|---|
| Long-term satisfaction | Engagement within a video | The return label was useless |
| MMoE | Shared layer | It gave no gain |
| Train on shown videos | Add random ones | Lost to popularity |
| IPS / DR | SNDR | The hidden rule |
| Explore the last slot at 10% | Every slot at 5% | M6, and too little data for evaluation |
| Release check on quality and parity | Also on meaning | Swapped outputs got through |

## With more time or a real product

1. **Fix the goal.** Mix watch time into the score, or define long views relative to length.
2. **Captions for new videos.** M6 showed that is where the most is left to gain.
3. **Use the order of recent videos**, with attention or a small transformer, on complete histories.
4. **Real A/B tests**, with long-term measures and protection for creators and wellbeing.
5. **Automatic retraining**, with drift alarms.
