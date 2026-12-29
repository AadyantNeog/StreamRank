# 10. Safe releases

**The danger:** a broken recommender doesn't crash. It answers quickly, with plausible, slightly worse lists. Nobody gets an error, and the numbers sink for weeks.

## The path to production

```
train → registry → shadow → release check → promote → live
                                  │                     │
                               blocked               rollback
```

| Step | Protects against |
|---|---|
| **Registry:** each version is named by a fingerprint of its contents | "Which model is live?" and files changed by hand |
| **Shadow:** answers real requests, unseen | Crashes and slowness on real inputs |
| **Release check** | Bad quality, wrong features, wrong meaning |
| **Promote** only with a fresh pass | Skipping the check, or using an old verdict |
| **Rollback** | Everything the above missed |

Rollback matters most. **You can't catch every mistake, so make mistakes cheap.** Here it takes one command and a few seconds.

### Related terms

| Term | People see the new model? | Question it answers |
|---|---|---|
| Shadow mode | No | Does it *work*? |
| Canary | A few per cent | Does anything *break*? |
| A/B test | A random half, say | Is it *better*? |

We have shadow mode only. Without real users, there is nothing to A/B test.

## How shadow mode stays harmless

- The answer is already sent before the shadow model starts.
- It has its own thread and a queue of at most 50. When full, requests are dropped, not delayed.
- Its errors are logged, never raised.
- Only 20% of requests are copied. At 100%, p99 rose from 35 to 52ms, because both share one machine. **Logical isolation isn't resource isolation.**

## Non-inferiority

The check doesn't demand that a new model is *better*. Regular retraining gives roughly equal models, and demanding a win each time would block them all. It asks: **are we sure it isn't meaningfully worse?**

```
pass if the bottom of the 95% interval of (new - live) is above -limit
```

This also punishes uncertainty: with little data, the interval is wide and the model fails.

**A known weakness:** many small losses in a row could each pass. A fix is to compare with a fixed reference version as well.

## The model that slipped through

We broke models on purpose to test the check. One had its **long-view and watch-time outputs swapped**, a realistic wiring bug. It passed everything and went live.

| Check | Why it missed it |
|---|---|
| Quality | Videos with long watch times are often long views too, so the order was only slightly worse |
| Parity | Live and offline agreed perfectly, because *both* had the same bug |
| Speed, shadow | It was fast and never crashed |

**What was missing:** does each output still *mean* what its name says? The long-view output predicted 14.4% where 8.3% was true. The new check compares corrected probabilities with real rates.

**And was it fair to test the new check on the same bug?** No. So a break it had never seen was made afterwards (one person in five gets someone else's vector), along with a fresh healthy model. It blocked the first and passed the second. But only narrowly, so smaller mix-ups would likely pass.

> **Interview gold:** "I tested my safety check by attacking it. It failed, and here is what I learned."

## Check yourself

1. Parity passes. Can the model still be wrong?
2. Why must a pass be tied to the version that was live at the time?
3. What would you add with real users?

<details><summary>Answers</summary>

1. Yes. Parity proves both sides agree, not that they are right.
2. The verdict was "not worse than *that* model". If something else is live now, it says nothing.
3. A canary with automatic rollback on key numbers, then an A/B test that includes long-term measures.
</details>
