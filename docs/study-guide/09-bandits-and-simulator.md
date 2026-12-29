# 9. Bandits and the simulator

> Everything measured in this chapter is **simulated**. Always say so.

## Explore or exploit?

You know a restaurant you like. Do you go again (**exploit**) or try the new one (**explore**)? Always the same place, and you miss better ones. Always somewhere new, and you eat many bad dinners.

A **bandit** is a system that faces this repeatedly and learns from its own choices. It sees the outcome only of what it picked, never of what it didn't. A **contextual** bandit also sees the situation: who is asking.

## The learner

```
expected reward = weights · features  +  offset of this video  +  offset of this person
```

- **Features:** the M3 models' outputs, popularity, length.
- **Offsets** catch what features miss: "this video does better than it looks".
- It is **Bayesian**: besides a best guess, it keeps its *uncertainty* about each number.

**Shrinkage.** A video seen once with a great result shouldn't jump to the top. Each offset is pulled towards zero unless there is evidence. With typical settings (offset spread 0.05, noise 0.3):

| Views | Share of the observed effect believed |
|---|---|
| 1 | 3% |
| 10 | 22% |
| 100 | 74% |
| 1,000 | 97% |

## Three ways to explore

| Method | Rule | Strength | Weakness |
|---|---|---|---|
| **Greedy** | Always the best guess | Simple | Can miss things forever |
| **Epsilon** | Best guess, but sometimes random | Simple, with exact known probabilities | Explores blindly |
| **Thompson** | Draw plausible values from the uncertainty, act as if they were true | Explores where it is *unsure* | Probabilities are hard to compute, and it can over-explore |

**Thompson in one picture.** Video A is surely about 5. Video B is 4, give or take 3. Greedy always shows A. Thompson draws a value for each, and B sometimes draws 6, so it gets a chance. As evidence arrives, B's range narrows, and the experiments stop by themselves.

## The simulator

You can't test learning on logs, because logs don't react. So we built viewers who do.

| Part | Where it comes from |
|---|---|
| Taste: who likes what | **Data:** a model fitted on 1.14M random impressions and viewing history |
| Watch times | **Data:** drawn from real ones for similar lengths |
| Leaving early | **Assumption** |
| Getting bored of a topic | **Assumption** |
| Appeal changing over time | **Assumption** |

**Reward:** minutes watched, at most one per video. Not long views, because M5 showed where that leads.

### Staying honest

- **The ranker must not grade itself.** The taste model never uses the ranker or two-tower model.
- **Check against reality.** The first simulator said the two-tower model was *worse* than popularity, the reverse of M5's estimate. It was thrown out before the experiments were run.
- **Vary the assumptions.** Six worlds, eight runs each. A conclusion that holds in only one world is a conclusion about that world.
- **It still runs 9 to 15% low** against M5.

## Results

Minutes watched per request:

| World | No learning | Greedy | Epsilon 5% | Thompson |
|---|---|---|---|---|
| Base | 0.928 | **1.031** | 1.029 | 0.994 |
| 30% new videos | 0.881 | 0.980 | **1.007** | 0.973 |
| Appeal keeps changing | 0.957 | 1.222 | 1.237 | 1.235 |

1. **Learning beats not learning** by 11 to 28% in all six worlds. Part of that is a fairer goal: the fixed system was built for long views.
2. **Exploration pays only when there is something to discover.** With a thousand different people, even greedy sees varied feedback.
3. **Thompson usually lost.** With 7,000 uncertain videos and only 50 rounds, it spent too long finding out. When appeal kept changing, it led by 9% *at the end*. Given a longer run it might have won.

**Choice: epsilon 5%.** Nearly free, helps when things are new, and its exact probabilities are what off-policy evaluation needs. The API now does this in every slot.

### The probability of each slot

With 500 candidates and 10 slots, the best video for a slot is shown with chance 0.95. Each of the other 490 has chance 0.05 / 490 ≈ 0.0001. Both are logged.

## Diversity with MMR

**Maximal marginal relevance** builds the list one by one:

```
next = highest of  λ × score  -  (1-λ) × similarity to the closest video already chosen
```

- **λ = 1:** plain ranking. **Lower:** more variety.
- **Result:** variety cost nothing without boredom, and gained up to 2.7% with strong boredom.
- **A careful detail:** MMR measured similarity with two-tower vectors, while boredom used topic tags. If both used topics, MMR would be reading the simulator's mind.

## Slate RL, and why it isn't here

A bandit asks "what is best now?" **Reinforcement learning** asks "what is best over time, given how today changes tomorrow?" **Slate** RL chooses whole lists.

- The number of possible lists of 10 from 500 is about 10²⁷ in order.
- It needs long-term signals, and this data had no useful return signal.
- It could be shown only in the simulator, where the long-term effects would be ones *we* made up.

Being able to explain why you *didn't* build something is a strength.

## Check yourself

1. Why did greedy do so well?
2. Why does epsilon suit off-policy evaluation better than Thompson?
3. Your simulator says method A wins. What do you check before believing it?

<details><summary>Answers</summary>

1. Many different people produce varied feedback, the features were already good, and nothing much changed.
2. Its chances are simple and exact. For Thompson you would have to estimate them by repeated sampling.
3. Does the simulator reproduce known real results? Does A win under other assumptions? Does it resemble A's own model?
</details>
