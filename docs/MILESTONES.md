# Milestones

Get a thin version of the loop working, then upgrade one part at a time. Finish each milestone's "done when" list before starting the next.

**Core:** M0 to M3. **Full project:** M0 to M7.

## M0: Check the data

Find out early whether the data can support the plan.

- [x] Set up the Python project, tests and a `.gitignore` that excludes data
- [x] Download KuaiRand-Pure, verify its checksum and convert it to Parquet
- [x] Check row counts against the published table
- [x] Check that random videos really are shown at roughly equal rates, overall and by day and tab
- [x] Measure click, watch time and long-view distributions, by tab and video duration
- [x] Using 1K, check whether return labels vary enough to be useful (they don't, so return prediction is dropped)

**Done when:** a short [data report](DATA_REPORT.md) states the exposure probability to use, the label definitions, and whether return prediction stays in.

## M1: Thin loop and evaluation code

- [x] Time-based split, with a test that no training row is later than the cutoff
- [x] Ranking metrics with confidence intervals bootstrapped by user
- [x] Random and popularity baselines
- [x] Basic two-tower model with in-batch negatives and exact search
- [x] A plain function that takes a user and returns 10 videos

**Results:** [M1 results](M1_RESULTS.md)

**Done when:** all three models go through the same evaluation code, and one command reproduces the results table.

## M2: Better retrieval

- [x] Point-in-time user history and video statistics
- [x] Add logQ correction and measure its effect
- [x] Add Qdrant and compare its recall and speed with exact search
- [x] Load-test the index with 1K's 4.37M videos (Pure is too small for ANN to matter)

**Results:** [M2 results](M2_RESULTS.md)

**Done when:** there is a recall vs latency chart, and an ablation showing what each change added.

## M3: Ranking and the main question

- [x] Click-only ranker
- [x] DCN-v2 ranker, then MMoE with click, watch-time and long-view heads
- [x] Check that predicted probabilities are calibrated
- [x] Choose score weights on the tuning slice only
- [x] Compare click-only and multi-task ranking once on the final test set

**Results:** [M3 results](M3_RESULTS.md)

**Done when:** the main question has a written answer with confidence intervals, including any trade-offs.

## M4: Streaming features and serving

- [x] Replay logs through Redpanda in time order
- [x] Update online features in Redis and write history to Parquet
- [x] Parity tests comparing online and offline values, including late and duplicate events
- [x] FastAPI service covering features, retrieval and ranking
- [x] Log every impression with its model version and selection probability
- [x] Load test with a latency breakdown by stage

**Results:** [M4 results](M4_RESULTS.md)

**Done when:** parity tests pass, and p99 is reported with catalogue size, request rate and hardware.

## M5: Off-policy evaluation

- [x] Implement IPS, self-normalised IPS and Doubly Robust
- [x] Test them on small synthetic problems with known answers
- [x] Report effective sample size with every estimate
- [x] Apply them to randomised versions of the M3 rankers

**Results:** [M5 results](M5_RESULTS.md)

**Done when:** estimators recover known values in tests, and real-data estimates state plainly whether they are precise enough to use.

## M6: Simulator and bandit

- [x] Build a user simulator, keeping its reward model separate from the ranker so the ranker isn't graded by itself
- [x] Compare greedy, epsilon-greedy and Thompson sampling
- [x] Add MMR and measure the diversity vs engagement trade-off
- [x] Check IPS and DR against the simulator's true values
- [x] Repeat with different simulator assumptions and random seeds

**Results:** [M6 results](M6_RESULTS.md)

**Done when:** the bandit's gain or loss is reported across several simulator settings, clearly labelled as simulated.

## M7: Safe releases and write-up

- [x] Model registry with versions and rollback
- [x] Shadow mode that compares a candidate with the live model without affecting responses
- [x] Automated promotion check covering quality, latency and feature parity
- [x] One-command local demo
- [x] Final write-up with results, failures and limits

**Results:** [M7 results](M7_RESULTS.md)

**Done when:** a deliberately broken model is blocked by the promotion check, and someone else can run the demo from the README.

## Stretch

- [ ] Caption embeddings for cold start, tested on videos withheld from training
- [ ] Image embeddings with a second dataset
- [ ] Slate RL in the simulator
- [ ] Scale training to KuaiRand-27K
