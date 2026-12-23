# M6 results: simulator, bandits and diversity

> **Everything here is simulated.** It shows how the methods behave under stated assumptions. It is not evidence about real people.

**Result:** a simple learner that always shows what looks best (greedy) beats the fixed M3 system by 11 to 28% in minutes watched, across every simulated world. Extra exploration pays off only when there is something new to discover, such as new videos or changing appeal. Thompson sampling did worse than simple random exploration in most worlds.

## The simulated viewers

- **Taste:** a factorisation machine fitted on 1.14M real random impressions, plus a matrix factorisation of what each person long-viewed in normal recommendations. It never uses the ranker or the two-tower model, so they are not graded by themselves.
- **Watching:** the viewer starts at the top of a list of 10. Watch times are drawn from real ones for videos of similar length.
- **Reward:** minutes watched, counting at most one minute per video. M5 showed that long views alone favour short videos.
- **Leaving:** after each video there is up to a 12% chance of leaving, less after a good one. This is an assumption.
- **Boredom:** each repeat of a topic within a list lowers interest. This is an assumption.

### Is it realistic?

On held-out random impressions its long-view predictions are off by 0.3 points on average, and it orders videos within a user with an AUC of 0.71. Compared with M5's estimates on real people, long views per 100 picks from the top 50:

| Policy | Real (M5) | Simulated |
|---|---|---|
| Popularity | 24.7 | 22.5 |
| Two-tower | 28.1 | 25.6 |
| Multi-task ranker | 28.5 | 24.3 |
| Two-tower + multi-task | 29.9 | 26.7 |

Simulated values are 9 to 15% too low, and the two-tower and multi-task models swap places. The same random impressions were used to build the simulator and for M5, so this is a check of consistency, not independent proof.

A first version without viewing history made the two-tower model *worse* than popularity. It was rejected for that reason, before running any bandit experiment in full.

## Which way of exploring earns most?

Each run has 1,000 people making 50 requests each, after 5 warm-up rounds with the M3 system. Learners start knowing nothing except the M3 models' outputs, and are refitted after every round. Values are averages of 8 runs.

- **Greedy:** always shows what looks best so far.
- **Epsilon:** greedy, but swaps each slot for a random shortlisted video 5% or 20% of the time.
- **Thompson:** gives videos it is unsure about a better chance.
- **Knows true tastes:** a reference that no real system could reach. It ignores boredom, so it is not the best possible.

Minutes watched per request:

| World | M3, no learning | Greedy | Epsilon 5% | Epsilon 20% | Thompson | Knows true tastes |
|---|---|---|---|---|---|---|
| Base | 0.928 | **1.031** | 1.029 | 1.016 | 0.994 | 1.126 |
| No boredom | 1.008 | **1.138** | 1.134 | 1.118 | 1.095 | 1.313 |
| Strong boredom | 0.831 | **0.939** | 0.938 | 0.928 | 0.902 | 0.936 |
| Sharper tastes | 1.217 | **1.402** | **1.402** | 1.381 | 1.348 | 1.591 |
| 30% new videos | 0.881 | 0.980 | **1.007** | 1.003 | 0.973 | 1.128 |
| Changing appeal | 0.957 | 1.222 | 1.237 | **1.241** | 1.235 | 1.515 |

Difference from greedy, with 95% intervals across runs:

| World | Epsilon 5% | Thompson | Thompson, last 10 rounds |
|---|---|---|---|
| Base | -0.002 (-0.004 to 0.000) | -0.036 (-0.039 to -0.034) | -0.031 (-0.039 to -0.023) |
| 30% new videos | +0.027 (+0.017 to +0.038) | -0.007 (-0.013 to -0.001) | +0.009 (-0.001 to +0.018) |
| Changing appeal | +0.015 (+0.006 to +0.024) | +0.013 (+0.003 to +0.023) | +0.111 (+0.068 to +0.153) |

- **Learning matters most.** Greedy beats the fixed system everywhere, by 11% in the base world. Part of this is that the learner optimises minutes, while the M3 system was built for long views.
- **When nothing changes, exploring is a cost.** People already produce varied feedback, so greedy learns enough by itself.
- **When videos are new, a little exploration pays:** +2.8% with epsilon 5%. Greedy tries only 37% of the catalogue there, and epsilon 55%.
- **Thompson explores too much for this setting.** It spends views on thousands of uncertain videos within only 50 rounds. It pays off late when appeal keeps changing: 9% above greedy in the last 10 rounds.

**Choice for this project:** epsilon 5%. It costs almost nothing when nothing changes, and gains when something does. It also has simple, known chances, which off-policy evaluation needs. If a catalogue changed quickly over a long period, Thompson would deserve another look.

## What does variety cost?

MMR picks videos one by one and avoids ones similar to those already chosen, using the two-tower vectors. Boredom depends on topic tags instead, so MMR is not told what bores people. Compared with a plain ranking:

| World | Topics per list, plain | Topics, strongest MMR | Minutes |
|---|---|---|---|
| No boredom | 5.02 | 5.43 | 0.000 (-0.004 to +0.004) |
| Base | 5.90 | 6.29 | +0.013 (+0.010 to +0.016) |
| Strong boredom | 6.82 | 7.17 | +0.025 (+0.021 to +0.029) |

**Variety was free or helpful in every world.** The gain, up to 2.7%, depends entirely on the boredom assumption. The strongest setting tried (relevance weight 0.3) was also the best, so the ideal one may be stronger still.

## Do M5's estimators give the right answer?

200 simulated logs, each about the size of the real tuning slice, compared with exact values. Errors are in long views per 100 picks.

| Situation | Policy | True value | IPS | DR | SNDR |
|---|---|---|---|---|---|
| Chances are right | M3 system, top 10 | 30.4 | +0.4 (94%) | +0.4 (94%) | +0.4 (94%) |
| Chances are right | M3 system, top 50 | 25.9 | 0.0 (96%) | 0.0 (96%) | 0.0 (96%) |
| App skips 11% of best matches | M3 system, top 10 | 30.4 | -3.4 (74%) | -1.0 (90%) | -0.1 (93%) |
| App skips 11% of best matches | M3 system, top 50 | 25.9 | -2.8 (33%) | -0.5 (93%) | +0.1 (96%) |

Each cell shows the average error, and how often the 95% interval contained the truth.

- **M5's choice holds up.** When the app secretly skips some of the best matches, as it seems to in KuaiRand, IPS is far too low and SNDR stays accurate.
- **This assumes skipped videos are like the others.** If the app skipped the very best ones on purpose, SNDR would be too low as well.
- **The reward model alone (DM) was wrong every time,** by 3 to 8 points. It should never be used without the correction.

### Two limits this exposes

**Single-video estimates don't transfer to lists.** For the M3 system's top 10 they predict 30.0 long views per 100. In a list of 10, people get bored:

| Boredom | What really happens |
|---|---|
| None | 30.0 |
| Base | 25.2 |
| Strong | 20.0 |

M5's values should therefore be read as "one slot in a normal feed", never as the value of a whole list.

**The live API explores too little to evaluate much.** It randomises one slot in ten, 10% of the time. Reaching 500 effective rows would take about 49,000 requests for a policy that picks evenly from 50 other videos, and about 2.5 million for one that always picks a single other video. Exploring 5% in every slot would collect about five times as many random picks, and the API does this since M7.

## Limits

- Leaving, boredom, drift and the share of new videos are assumptions. Only taste and watch times come from data.
- People never change their taste, and never decide whether to come back.
- All results use one trained copy of the M3 models. The intervals cover different simulated people and chance, not different training runs.
- The impressions used to build the simulator include M3's test slice. No model or setting was chosen with them for real use.

## Reproduce

```powershell
.venv\Scripts\python -m streamrank.taste
.venv\Scripts\python -m streamrank.simulate realism
.venv\Scripts\python -m streamrank.simulate bandits
.venv\Scripts\python -m streamrank.simulate diversity
.venv\Scripts\python -m streamrank.sim_ope
```

These need the service file from M4 (`python -m streamrank.bundle`). The bandit experiment takes about 6 minutes and 6GB of GPU memory. The others take a few minutes at most.
