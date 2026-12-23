# StreamRank

A short-video recommendation system that runs the whole loop: collect events, retrieve, rank, explore, log, evaluate and release. It is built on [KuaiRand](https://github.com/chongminggao/KuaiRand), real logs from the Kuaishou app that include 1.2 million *randomly* shown videos, which makes fair evaluation possible.

**The question:** does ranking for deeper engagement beat ranking for clicks?

**The answer:** it gets more long views, costs some clicks, and does not clearly increase watch time.

- Re-ordering short lists of random videos, the effect is small: long views +1.2%, clicks -1.0% ([M3](docs/M3_RESULTS.md)).
- Choosing 50 videos from about 7,000, it is larger: an estimated 28.5 long views per 100 instead of 25.5, and 38.5 clicks instead of 41.3 ([M5](docs/M5_RESULTS.md)).
- Watch time stays about the same, partly because the engagement ranker prefers short videos, which are easier to finish.

## Results

| What | Result | Where |
|---|---|---|
| Ranking quality, final test, random videos | NDCG@10 **0.446**, against 0.398 for popularity | [M3](docs/M3_RESULTS.md) |
| Estimated long views per 100 picks, top 50 | **29.9**, against 24.7 for popularity and 8.9 for random | [M5](docs/M5_RESULTS.md) |
| Search over 4.37M videos | 99.9% recall for the top 500 in 11.6ms at p99, against 55ms for exact search | [M2](docs/M2_RESULTS.md) |
| Live and training features | Identical over 2.6M events, with late and repeated events and after a crash | [M4](docs/M4_RESULTS.md) |
| API speed on a laptop | 27ms at p99 with 150 requests per second, 7,583 videos. Later runs on a busier laptop: 29ms at 50 per second, 35ms at 100 | [M4](docs/M4_RESULTS.md), [M7](docs/M7_RESULTS.md) |
| Learning from feedback, **simulated** | 11% more minutes watched than the fixed system | [M6](docs/M6_RESULTS.md) |
| Release check | Blocks 4 of 4 deliberately broken models and passes 2 of 2 healthy ones, after its first version let one through | [M7](docs/M7_RESULTS.md) |

## Try it

You need [Docker](https://docs.docker.com/get-docker/) (running), Python 3.11 or newer, several GB of free memory and a few GB of disk. The code also runs without a GPU, but the whole demo has only been tested with one (RTX 4060 laptop, about 5 minutes for the first run).

```powershell
git clone https://github.com/AadyantNeog/StreamRank.git
cd StreamRank
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m streamrank.demo
```

On macOS and Linux, use `.venv/bin/python` instead. On Windows, pip installs a CPU-only PyTorch. For a GPU, install PyTorch first with the command from [pytorch.org](https://pytorch.org/get-started/locally/).

The first run downloads the data (47MB), streams 2.6 million events, trains the models, checks them and opens a page where you can pick a person and see their recommendations. Later runs start in seconds.

## How it works

```
        ┌───────────────── SERVE (milliseconds) ─────────────────┐
        │ request → features → retrieve → rank → explore → top 10│
        └──────▲──────────────────────────────────────┬──────────┘
     new model │                                      │ impressions,
               │                                      ▼ with probabilities
        ┌──────┴───────────┐    history     ┌───────────────────┐
        │ IMPROVE          │◄───────────────│ REMEMBER (seconds)│
        │ train → evaluate │                │ stream → features │
        │ → shadow → check │                └─────────┬─────────┘
        └──────────────────┘                          │
                                    fresh features go back to SERVE
```

| Part | How | Code |
|---|---|---|
| Events and features | Redpanda → Redis (live) and Parquet (history), with shared definitions | [stream.py](src/streamrank/stream.py), [online.py](src/streamrank/online.py) |
| Retrieval | Two-tower model with logQ correction, searched with Qdrant | [two_tower.py](src/streamrank/two_tower.py) |
| Ranking | DCN-v2 predicting click, long view and watch time | [ranker.py](src/streamrank/ranker.py) |
| Serving | FastAPI, 5% exploration in every slot, every impression logged with its probability | [service.py](src/streamrank/service.py) |
| Evaluation | Metrics on random impressions, IPS, Doubly Robust and variants | [metrics.py](src/streamrank/metrics.py), [ope.py](src/streamrank/ope.py) |
| Releases | Versions, shadow mode, automatic check, rollback | [registry.py](src/streamrank/registry.py), [release_check.py](src/streamrank/release_check.py) |
| Simulator | Viewers fitted on real data, bandits and MMR | [world.py](src/streamrank/world.py), [bandit.py](src/streamrank/bandit.py) |

## What didn't work

These taught more than the parts that went smoothly.

- **The first two-tower model only tied with popularity.** Its training treated popular videos as wrong answers too often. The logQ correction fixed it ([M2](docs/M2_RESULTS.md)).
- **The first rankers lost to popularity.** They had only seen videos the app chose to show. Testing on the app's own logs would have hidden this. Adding random never-shown videos to training fixed it ([M3](docs/M3_RESULTS.md)).
- **"Long views" was a flawed goal.** It rewards short videos ([M5](docs/M5_RESULTS.md)).
- **The data broke its own rule.** The app showed people up to 11% fewer of their best matches than an even draw would. Plain IPS is then far too low, so a sturdier estimator is used ([M5](docs/M5_RESULTS.md)).
- **MMoE, recent history, live features and Thompson sampling brought no useful gain here** ([M2](docs/M2_RESULTS.md), [M3](docs/M3_RESULTS.md), [M4](docs/M4_RESULTS.md), [M6](docs/M6_RESULTS.md)).
- **Return prediction was dropped.** 98.7% of sessions are followed by another within a day, whatever people watched ([data report](docs/DATA_REPORT.md)).
- **The first simulator was too bland, and the first release check let a broken model through** ([M6](docs/M6_RESULTS.md), [M7](docs/M7_RESULTS.md)).

## Limits

- There are no real users. Nothing here is an A/B test, and the simulator's results say nothing about real people.
- Real-data results cover single videos from a 7,583-video pool in one month of 2022, not whole lists.
- The final test data was used once for M3's main comparison. M5 used it again as a follow-up, and says so.
- Speed was measured with everything on one laptop. The full service was not run with 4.37M videos.

## Going further

The [milestones](docs/MILESTONES.md) list what was built in order, and each has a results page with the commands to reproduce it. Run the tests with `.venv\Scripts\python -m pytest`. Tests that need Docker or the data are skipped without them.

## Data licence

The KuaiRand repository lists a CC BY-SA 4.0 licence. Please cite Gao et al., *KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos*, CIKM 2022. The data is downloaded, never stored in this repository.
