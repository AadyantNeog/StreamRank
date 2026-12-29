# 7. Streaming and features

**Job:** remember what happened, within seconds, and make sure the live system and the training code agree on what it means.

## The pieces

```
events ─► Redpanda ─► consumer ─┬─► Redis     "what is true now"   (online store)
                                └─► Parquet   "what happened"      (offline store)
```

| Piece | Everyday comparison | Why this one |
|---|---|---|
| **Redpanda** | A conveyor belt that keeps a recording | Speaks Kafka's language, but is a single small program |
| **Redis** | A whiteboard: instant, small | Sub-millisecond reads, and data types that fit our features |
| **Parquet + DuckDB** | A filing cabinet | Cheap, compressed, and quick to analyse without a server |

**Why a log in the middle?** The app only has to drop events on the belt. Consumers can be slow, crash, or be added later, and replay from where they left off. Each partition remembers every consumer's position (its **offset**).

Events are partitioned **by person**, so one person's events stay in order.

## Two problems every feature system has

### 1. Training/serving skew

The training code (SQL over history) and the live code (Redis updates) compute "the same" feature in two ways. Slowly they drift: a different time zone, a different tie-break. The model gets inputs unlike those it learned from, and quality drops with no error message.

**Our defence:**
- **Shared code.** `video_stats()` and `Catalogue.inputs()` are called by both sides.
- **A parity check** that compares the results on real data.

### 2. Point-in-time correctness

To train on an event from 15 April, you need the features *as they were* on 15 April. Using today's values leaks the future.

- **History:** the person's long views *strictly before* the impression. "Strictly" matters: an event must not see itself.
- **Video statistics:** counts up to the *start of the day*.

## What is in Redis

| Key | Type | Holds | Why this type |
|---|---|---|---|
| `hist:{person}` | Sorted set | Long-viewed videos, scored by time | "Latest 20 before time t" is one command |
| `seen:{person}` | Set | Every video shown | Quick "seen or not" for 750 videos at once |
| `shown:{day}`, `good:{day}` | Hash | Counts per video | Late events go to the right day |
| `dedupe:{day}` | Set | Events already applied | Repeats do nothing |
| `stats` | Hash | All statistics as one block | One read instead of thousands |

## Surviving reality

Real streams deliver events late, twice, or out of order. The design goal: **the final state depends on which events happened, not on how they arrived.**

| Problem | Solution |
|---|---|
| **Repeated event** | Every event has an id (`person:video:time`). If it is already in the `dedupe` set, stop |
| **Late event** | History keeps the *earliest* time of each long view (`ZADD ... LT`). Counts go to the day the event *happened* |
| **Half-applied event** | All updates for one event run in one **Lua script**, which Redis runs without interruption |
| **Consumer crash** | Offsets are committed only *after* Redis and Parquet are written |

### "Exactly once"

Kafka-style systems usually give **at-least-once** delivery: after a crash, some events come again. Exactly-once *delivery* across several systems is very hard. Exactly-once *effect* is easier:

> **at-least-once delivery + idempotent processing = exactly-once effect**

*Idempotent* means doing it twice is the same as doing it once.

**Proof by crash.** We killed the consumer after it had applied 984,221 events, of which 899,985 were marked as done. After a restart, everything not marked as done came again, and what had already been applied was ignored. The result was identical to a run without a crash.

**Why commit after writing, and not before?** Commit first and crash, and those events are lost forever. Commit after and crash, and they are repeated, which is harmless here.

**The remaining gap:** event ids are kept for 7 days. A repeat after that would count twice.

## The parity result

2,599,185 events went through, with 1% late and 1% sent twice.

| Compared with the original tables | Different |
|---|---|
| 2,599,185 events in the history files | 0 |
| 20,000 histories at random moments | 0 |
| 705,219 video statistics | 0 |
| 2,000 model probabilities | Largest gap 0.00000014 |

## And yet: fresh features didn't help

With live history instead of history frozen on 21 April, NDCG@10 changed by less than 0.001.

Likely reasons: a plain average of recent videos is a weak feature, this dataset holds only a fraction of what each person watched, and person ids already capture stable taste.

**How to present this honestly:** "The pipeline is correct and fast. On this dataset, freshness wasn't worth it, and I measured that instead of assuming it." In a real app, with sessions, news and trends, freshness usually matters more.

## Check yourself

1. Why does the consumer commit offsets last?
2. Why store the *first* time of a long view, not the latest?
3. An event from yesterday arrives today. Which features change?
4. You find skew in production. What are your first three checks?

<details><summary>Answers</summary>

1. So a crash causes repeats, which are handled, and not losses, which can't be repaired.
2. To match training, which counts each video once, at its first long view. It also makes arrival order irrelevant.
3. Yesterday's counts, the person's history (in its proper place) and their seen set. Today's statistics change at the next refresh.
4. Compare the raw inputs for the same person and moment on both sides. Check time zones and "before" against "up to". Check how missing values are handled.
</details>
