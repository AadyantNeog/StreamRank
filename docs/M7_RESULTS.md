# M7 results: safe releases

**Result:** a new model reaches users only after an automatic check, can first run in shadow on real requests, and can be rolled back without a restart. The check blocks all four kinds of deliberately broken model and passes both healthy ones. **Its first version let one broken model through,** which led to a stricter one.

## How a model goes live

```
train → registry add → shadow → release check → promote → live
                                      │                    │
                                   blocked              rollback
```

1. **Registry.** Every version is kept under a name made from its contents, so a changed file is noticed.
2. **Shadow.** The new model also answers 20% of real requests, on another thread. Its answers are compared and logged, never returned. A slow or broken shadow model cannot hold up or fail a request.
3. **Check.** `release_check` compares the new model with the live one and saves its verdict.
4. **Promote.** Refused unless the check passed, under the current rules, against the model that is live now.
5. **Rollback.** Returns to the previous version.

The API notices a change by itself. In a test both workers had switched 6.6 seconds after a rollback. At 50 requests per second, two switches caused **no failed requests**, but some slow ones (p99 of 189ms). The new model now warms up more gently, and that change has not been load-tested.

## What the check looks at

| Check | Blocks a model if |
|---|---|
| Numbers | Any score is not a real number |
| Popularity | It is not clearly better than popularity |
| Quality | The 95% interval allows a loss over 0.006 NDCG@10, 0.4 points of long views or 0.25s of watch time |
| Meaning | Corrected click or long-view chances are typically more than 3.5 points off |
| Parity | Served scores differ from scores rebuilt from the raw tables |
| Speed | p99 is over 30ms, or it takes over 1.5 times as long as the live model |
| Shadow | It has under 500 shadow requests, or any error |

Quality and meaning use the tuning slice, never the final test slice. Watch time is included because M5 showed that long views can rise just by favouring short videos.

## Does it catch broken models?

| Model | What is wrong | First version | Final version | Caught by |
|---|---|---|---|---|
| Off by one | Every video has its neighbour's identity | Blocked | Blocked | Quality, parity |
| Bad number | One number for one video is not a number | Blocked | Blocked | Numbers, meaning, speed, shadow |
| **Crossed wires** | Long-view and watch-time outputs are swapped | **Passed** | Blocked | Meaning, quality |
| Mixed-up people | One person in five has someone else's vector | Not tried | Blocked | Quality |
| Healthy, seed 1 | Nothing | Passed | Passed | |
| Healthy, seed 2 | Nothing | Not tried | Passed | |

**What went wrong first.** The crossed-wires model ranks only slightly worse (NDCG@10 -0.005), and live and offline scores agree perfectly, because both have the same mistake. It passed and was promoted, then rolled back.

**What changed.** The new "meaning" check asks whether each output still predicts what its name says. The allowed quality losses were also tightened. Older passes stopped counting, so the model could not be promoted again on its old verdict.

**Was that fair?** The new rules were written knowing about crossed wires, so catching it proves little. Mixed-up people and the second healthy model were made afterwards, and the rules were not changed for them. Mixed-up people was caught narrowly, by the tighter quality limit alone (-0.0081 against a limit of -0.006). A smaller mix-up would probably pass.

In shadow mode, the bad-number model failed 2 of 567 requests. Real users would have seen those errors.

## Speed

| Requests per second | No shadow, p99 | Shadow on every request | Shadow on 20% |
|---|---|---|---|
| 50 | 29.0ms | 28.8ms | not measured |
| 100 | 34.9ms | 51.9ms | 34.9 to 43.8ms |

- **Shadowing is not free.** Both models share one machine, which is why only 20% of requests are sampled.
- **The laptop was slower than during M4.** The unchanged M6 code gave 27 to 28ms at p99 at 50 per second, against 21ms in M4. So the 30ms target was met at 50 per second in these runs, but not at 100.

## Exploration

Following M6, every slot now shows a random shortlisted video 5% of the time, instead of only the last slot 10% of the time. The exact chance is still logged for every video.

## Demo

`python -m streamrank.demo` does everything: starts the services, downloads the data, fills the live features, trains, checks, promotes and opens a page. In a test from an empty folder, with fresh databases, it took 282 seconds from start to a working page. That used an RTX 4060 and an existing PyTorch install.

The first attempt at that test failed: the data conversion step misread one of the demo's own options. It had never shown up before, because the data was already prepared on the development machine.

## Limits

- Blocking four known kinds of mistake doesn't mean every mistake is caught.
- Shadow results come from a load test with real people's data, not live visitors.
- The check compares with the live model only. Several small losses in a row could each pass.

## Commands

```powershell
.venv\Scripts\python -m streamrank.bundle 1
.venv\Scripts\python -m streamrank.registry add
.venv\Scripts\python -m streamrank.registry shadow VERSION
.venv\Scripts\python -m streamrank.loadtest
.venv\Scripts\python -m streamrank.stream consume --stop-when-idle
.venv\Scripts\python -m streamrank.release_check VERSION
.venv\Scripts\python -m streamrank.registry promote VERSION
.venv\Scripts\python -m streamrank.registry rollback
```

The API must be running for the shadow and load-test steps. To make a broken model, run `python -m streamrank.break_model crossed-wires`.
