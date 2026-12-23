# M4 results: streaming features and serving

**Result:** live features match training features exactly, and the API answers in under 30ms at p99 for up to 150 requests per second on a laptop. Fresher features did not improve recommendations on this dataset.

```
logs → replay → Redpanda → consumer ─┬→ Redis (live features) ──→ API → 10 videos
                                     └→ Parquet (history)          │
                        ▲                                          │
                        └────────── impressions, with probabilities ┘
```

## Do live and training features match?

All 2,599,185 logged events were sent through Redpanda, with 1% delivered up to 10 minutes late and 25,900 (1%) sent twice. `python -m streamrank.parity` then compared the live values with offline ones computed from the original tables:

| Check | Compared | Result |
|---|---|---|
| History files | 2,599,185 events | None missing, none extra |
| User histories at the moment of an impression | 20,000 | All identical |
| Video statistics at the start of each day | 705,219 values over 31 days | All identical |
| Ranker probability from live vs offline features | 2,000 | Largest gap 0.00000014 |

- **Crash test:** a consumer was killed without warning after applying 984,221 events, of which 899,985 were marked as done. After a restart it repeated the rest, and every check above passed again.
- **Speed:** the consumer handled about 35,000 events per second.
- **Automated tests** cover in-order, late, fully shuffled and repeated events, tied timestamps and a month boundary.

Why it works: both sides call the same functions for statistics and network inputs. Redis keeps the *earliest* time of each long view and counts events on the day they happened, so arrival order doesn't matter. Repeated events are recognised and skipped, and events are marked as done only after they are stored.

**One limit:** repeats are recognised for 7 days.

## Do fresher features help?

M2 left this open. The M3 ranker (multi-task, shared layer) scored the tuning slice with user history and video statistics that were frozen on 21 April, refreshed daily, or live. Reproduce with `python -m streamrank.freshness`.

| Compared with frozen | NDCG@10 | AUC | Long view@5 |
|---|---|---|---|
| Daily refresh | -0.0007 (-0.0019 to +0.0004) | -0.0013 | -0.06 points |
| Live history and daily statistics | -0.0004 (-0.0016 to +0.0008) | -0.0017 | -0.09 points |
| Same, with the two-tower score added | +0.0008 (0.0000 to +0.0016) | -0.0008 | -0.01 points |

**No useful difference.** Likely reasons: history is a simple average of recent videos, Pure contains only a small part of what each person watched, and the model was trained on two weeks when these videos were new. A model that reads the order of recent videos, on complete histories, could still benefit.

## Latency

Measured with `python -m streamrank.loadtest`, 15 seconds per rate, no errors at any rate.

| Requests per second | p50 | p95 | p99 |
|---|---|---|---|
| 25 | 14.6ms | 17.4ms | 19.6ms |
| 50 | 14.1ms | 17.4ms | 21.3ms |
| 100 | 14.2ms | 17.0ms | 20.1ms |
| **150** | 17.0ms | 23.5ms | **27.4ms** |
| 200 | 1.6s | 18.6s | 21.5s |

At 200 per second requests arrive faster than they are answered and a queue builds up, so the limit is between 150 and 200. The stage times stay normal there, and the load tester shares the same machine, so part of that limit may be the tester itself.

Time inside the service at 100 requests per second:

| Stage | p50 | p99 |
|---|---|---|
| Live features (Redis) | 0.8ms | 1.9ms |
| Retrieval: 750 from Qdrant, minus seen videos | 4.8ms | 6.5ms |
| Ranking 500 videos | 3.7ms | 7.3ms |
| Choosing and logging | 0.2ms | 0.7ms |

**Conditions**

- Catalogue of 7,583 videos, 500 ranked per request, 10 returned.
- Two API workers sharing an RTX 4060 laptop GPU, on a 16-thread, 16GB Windows laptop. Redis, Qdrant and Redpanda run in Docker on the same machine.
- Requests start on a fixed schedule, and time is counted from the planned start, so waiting is included.

**With a large catalogue:** fetching the top 750 took 3.3ms at p99 from 7,583 videos, and between 4.6 and 8.4ms in two runs from 4.37M, one request at a time. That suggests the total would stay near or under 30ms, but the full service was not run at that size.

### What made it fast enough

The first version took 41 to 45ms at p99 at low load, and fell far behind at 100 requests per second.

| Problem | Fix |
|---|---|
| Qdrant's Python client spent over half its time building objects | Read the raw reply: 3.2ms instead of 6.8ms for 1,000 results |
| `localhost` tried IPv6 first, so a new Redis connection could stall for 2 seconds | Use `127.0.0.1`, and open connections before taking traffic |
| The load tester started requests up to 18ms late because of Windows timers | Sleep until just before, then wait in a loop |
| Four workers ran out of memory at start-up, at about 1.7GB each | Use two |

## Impression log

Every video shown is logged with the request, position, score, model version and its probability of being shown. After load testing, the files held all 180,315 impressions from 18,033 requests, with none repeated and no already-seen videos.

Slots 1 to 9 always hold the best videos, so their probability is 1. The last slot is explored: 10% of the time it is drawn evenly from the rest of the shortlist, and the exact probability is logged. Measured exploration was 10.2%, against 10.0% expected.

Only the last slot has randomness, so only that slot supports off-policy evaluation.

**Update from M7:** every slot is now explored 5% of the time instead, following the M6 results.

## Run it

```powershell
docker compose up -d
.venv\Scripts\python -m streamrank.stream replay
.venv\Scripts\python -m streamrank.stream consume --stop-when-idle
.venv\Scripts\python -m streamrank.bundle
.venv\Scripts\python -m streamrank.parity
.venv\Scripts\python -m streamrank.registry add
.venv\Scripts\python -m streamrank.release_check VERSION
.venv\Scripts\python -m streamrank.registry promote VERSION
.venv\Scripts\python -m uvicorn streamrank.service:app --port 8000 --workers 2 --no-access-log
```

Since M7, `python -m streamrank.demo` does all of this in one step. `registry add` prints the VERSION to use. Run the replay only once. Within 7 days a second replay changes nothing, but after that the repeats are no longer recognised and the video counts would double. To start over, run `docker compose down -v` (this also deletes the Qdrant data) and delete `data/stream`. Then open <http://127.0.0.1:8000/recommend?user_id=17>.
