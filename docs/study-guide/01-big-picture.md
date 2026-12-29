# 1. The big picture

## The problem

An app has thousands to millions of videos and a person who will look at perhaps ten. Which ten?

You can't ask people, so you learn from behaviour: what they watched, skipped, liked. That brings three difficulties that shape everything else:

1. **Scale.** You can't run a careful model on every video for every request.
2. **Bias.** You only see reactions to videos the app chose to show.
3. **Goals.** What is easy to measure (clicks) isn't what you want (people being glad they came).

## The system is a loop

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

The three parts run at different speeds, which is why they are separate systems:

| Part | Speed | If it stops |
|---|---|---|
| Serve | Milliseconds | People see nothing |
| Remember | Seconds | Recommendations go stale, but still work |
| Improve | Hours to days | The model ages slowly |

**The loop eats its own output.** Today's recommendations create tomorrow's training data. If you only show safe picks, you only learn about safe picks. This is called a *feedback loop*, and exploration ([chapter 9](09-bandits-and-simulator.md)) is the cure.

## One request, step by step

Someone opens the app. In our API, at 100 requests a second, the stages typically take this long (p50):

| Step | What happens | Time |
|---|---|---|
| 1. Features | Redis returns the person's 20 latest long views | 0.8ms |
| 2. Retrieval | Qdrant finds the 750 videos closest to the person's vector. Redis says which were already seen. Up to 500 remain | 4.8ms |
| 3. Ranking | A neural network predicts click, long view and watch time for each of the 500 | 3.7ms |
| 4. Choose and log | Take the best 10. Each slot has a 5% chance of showing a random shortlisted video instead. Log everything, with its probability | 0.2ms |

The final score is `two-tower score + 1.0 × long-view log-odds`. The 1.0 was chosen on the tuning slice.

## Why two stages?

Think of hiring. You skim 1,000 CVs quickly, then interview 10 people carefully. Interviewing everyone would be better in theory and impossible in practice.

| | Retrieval | Ranking |
|---|---|---|
| Input → output | Whole catalogue → 500 | 500 → 10 |
| Must not | Miss good videos (**recall**) | Put them in the wrong order (**precision**) |
| Can use | Only what can be computed in advance per video | Anything, including person-and-video combinations |
| Cost per video | Almost nothing | A forward pass |

The restriction on retrieval is the key: the person and the video may only meet in a **dot product** at the very end. That is what makes fast search possible, and what limits its intelligence.

**Mistakes add up differently.** If retrieval misses a video, ranking can never recover it. If ranking misorders two videos, both were at least considered.

## The question, and how it was answered

*Does ranking for engagement beat ranking for clicks?*

| Evidence | Finding |
|---|---|
| M3: re-ordering about 18 random videos per person | Long views +1.2%, clicks -1.0%. Watch time +0.5%, but shaky |
| M5: picking 50 from about 7,000 | Long views +12%, clicks -7%, watch time unchanged |
| Why watch time doesn't move | The engagement ranker prefers short videos, which are easier to "finish" |

So the honest answer is: **it gets more of what it was told to get, and that turned out to be an imperfect stand-in for engagement.** This is *Goodhart's law*: when a measure becomes a target, it stops being a good measure.

## The milestones as a story

| Milestone | Question it answered | Twist |
|---|---|---|
| M0 Data | Can this data support the question? | Return prediction was hopeless, so it was dropped |
| M1 First loop | Can we measure anything at all? | The neural model only tied with popularity |
| M2 Retrieval | Why did it tie, and does search scale? | One correction term fixed it. Three other ideas did nothing |
| M3 Ranking | Clicks or engagement? | The rankers first *lost* to popularity |
| M4 Live system | Can it run live, correctly and fast? | Live features matched exactly, and didn't help quality |
| M5 Off-policy | What would happen with free choice? | The data broke its own rule |
| M6 Simulator | Is exploring worth it? | The simplest method won |
| M7 Releases | Can we ship safely? | The first check let a broken model through |

## Check yourself

1. Why can't the ranker simply score every video?
2. What would happen if the system never explored?
3. Which stage limits the best possible result, and why?

<details><summary>Answers</summary>

1. Cost. 500 videos take about 4ms, so 4.37 million would take around 30 seconds at the same rate.
2. It would only collect feedback on videos it already believes in. A good video it wrongly dislikes would never get the chance to prove itself.
3. Retrieval. The ranker can only order what it is given.
</details>
