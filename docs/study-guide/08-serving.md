# 8. Serving and speed

## Percentiles, not averages

**p99 = 27ms** means 99% of requests finish within 27ms. Averages hide pain: if 99 requests take 10ms and one takes 2 seconds, the average is a pleasant 30ms, and someone still waited 2 seconds.

It also adds up. A page that makes 10 calls hits at least one call slower than p99 about 10% of the time.

**A speed without its conditions means nothing.** Always give the catalogue size, request rate, hardware and what was included. Ours: 7,583 videos, 150 requests a second, a laptop with an RTX 4060, everything on one machine.

## The API

```
GET /recommend?user_id=17&k=10
```

- **Known person:** the full path.
- **Unknown person:** popular videos they haven't seen.
- **Redis or Qdrant down:** a clear 503 error.
- **Heavy viewer** who has seen most of the shortlist: Qdrant is asked again, leaving out what they've seen.

Every video shown is logged with the request, position, score, model version and **probability**.

## Making it fast

The first version took over 40ms at p99, and collapsed at 100 requests a second. The approach: **measure each suspicion before changing anything.**

| Suspicion | Measurement | Fix |
|---|---|---|
| Building Python objects from Qdrant's answers is slow | 6.8ms with them, 3.2ms reading the raw reply | Read the raw reply |
| Something stalls for 2 seconds now and then | `localhost`: 2,052ms. `127.0.0.1`: 15ms | Use the address, and open connections before traffic arrives |
| The load tester itself is late | Windows timers overshoot by up to 18ms | Sleep until just before, then wait in a loop |
| More workers will help | Each takes 1.7GB, and four left 0.1GB free | Use two |

**The `localhost` story** is worth telling. On Windows, the name tries IPv6 first. Redis listened only on IPv4, so each *new* connection could wait 2 seconds before falling back. It was invisible in averages, and only showed as one absurd p99.

## Load testing properly

**Open loop vs closed loop.** A naive tester sends a request, waits for the answer, then sends the next. When the server slows, the tester politely slows too and hides the problem. This is **coordinated omission**.

Ours sends on a fixed schedule, whatever happens, and counts from the *planned* start. Waiting in line is part of the time.

**Saturation is a cliff.** At 150 requests a second, p99 was 27ms. At 200, it was over 20 *seconds*. Once requests arrive faster than they are finished, the queue grows without limit.

## Why speed changed between milestones

In M7, p99 at 100/s was 35ms, not 20ms. Before blaming the new code, the *old* code was run again under the same conditions, and it was slower too. The laptop had changed, not the program.

> **Lesson:** never compare a benchmark from today with one from last week. Run both today, taking turns.

## Workers, threads and the GIL

Python runs one thread of Python code at a time per process (the **global interpreter lock**). Threads help while waiting for Redis or Qdrant, but not while computing. For that you need more processes, and each loads its own copy of PyTorch, which is why memory became the limit.

## Check yourself

1. Why can the average look fine while people suffer?
2. Your load test shows a flat 20ms at any load. Why be suspicious?
3. The budget is 30ms and retrieval takes 12. Name two ways to get time back.

<details><summary>Answers</summary>

1. A few very slow requests barely move the average. Look at p99 and the maximum.
2. It may be a closed loop, which slows down with the server, or it never came near the limit.
3. Shortlist 100 videos instead of 500 (3 to 4ms), or lower `ef` for a little less recall. Measure the effect on quality either way.
</details>
