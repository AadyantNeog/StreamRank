# 4. Retrieval

**Job:** cut thousands or millions of videos to about 500, in a few milliseconds, without losing the good ones.

## Embeddings

An embedding is a learned list of numbers standing for something. Ours have 64 numbers. Nobody decides what each means. Training moves people and videos around until people sit near videos they would enjoy.

## The two-tower model

```
 person: id, 24 features            video: id, author, type, music type,
          │                                length group, topics
          ▼                                        ▼
   [ person tower ]                         [ video tower ]
          │                                        │
     u (64 numbers, length 1)              v (64 numbers, length 1)
          └──────────────►  u · v  ◄───────────────┘
                              score
```

Each tower: embeddings → one hidden layer of 128 → 64 numbers → scaled to length 1. With length 1, the dot product is the cosine of the angle between them.

**Why the towers must not talk to each other.** Since `v` doesn't depend on the person, every video's vector can be computed once and stored. At request time only the person's vector is needed. The price: the model can't learn things like "she likes this creator, but only at night". That is the ranker's job.

**Unknown ids.** People and videos without training examples share one "unknown" embedding. During training, 10% of ids are hidden at random (**id dropout**), so the model learns to cope using the other features.

## Training with in-batch negatives

The logs say what people watched. They don't list what each person *wouldn't* enjoy among 7,583 videos. The trick: in a batch of 2,048 (person, video) pairs, treat the other people's videos as wrong answers.

```python
logits = u @ v.T / temperature               # 2048 × 2048 scores
loss = cross_entropy(logits, arange(2048))   # each row's right answer is on the diagonal
```

It is a 2,048-way quiz: "which of these videos did *this* person watch?" The wrong answers cost nothing extra, because their vectors are already computed.

**Two details that matter**
- **Accidental hits.** If two people in the batch watched the same video, it isn't a wrong answer for either. Those entries are masked out.
- **Temperature** (0.1). Cosines lie between -1 and 1, which is too narrow a range for a confident softmax. Dividing by 0.1 stretches it. Scores of 0.8, 0.7 and 0.1 become 73%, 27% and 0.1%, instead of 42%, 38% and 21%.

## The popularity penalty, and logQ

This was the key insight of M2, so understand it properly.

**What went wrong.** The M1 model only tied with popularity (NDCG@10 0.485 vs 0.489). Its scores had almost no relation to popularity (correlation -0.07), although popularity clearly helps.

**Why.** Wrong answers come from other people's *watched* videos, so popular videos appear as wrong answers far more often. A video with 5% of all long views turns up about 102 times per batch. One with 0.01% turns up once in five batches. The popular one gets pushed down again and again, just for being popular.

**The maths.** With this kind of sampling, the best score the model can learn is:

```
s(person, video) = log P(video | person) - log q(video) + constant
```

where `q` is the chance of a video being drawn into a batch, which is its popularity. The model learns "how much more than usual does this person like it?", and that isn't what we want to rank by.

**The fix.** Subtract `log q` from the scores *during training only*:

```python
logits = logits - log_q[None, :]
```

The loss now sees the penalised version, so the raw score is free to become `log P(video | person)`. When serving, use the raw score, without subtracting anything.

**Result:** NDCG@10 from 0.485 to 0.528.

> **A common mistake:** thinking logQ "adds a popularity boost". It removes an unfair penalty caused by the sampling.

## The ablation: what else helped?

| Added to M1 | NDCG@10 |
|---|---|
| Nothing | 0.485 |
| A popularity bias per video | 0.485 |
| **logQ** | **0.528** |
| logQ + bias | 0.528 |
| logQ + bias + last 20 long views | 0.527 |
| logQ + bias + past statistics | 0.529 |

Only one row matters. The others were left in the code but switched off, because complexity that doesn't pay is a cost. Possible reasons history didn't help: the person's id embedding already absorbs it, and a plain average of recent videos is a weak summary.

## Finding the nearest vectors

Comparing with every video is exact but grows with the catalogue. **Approximate nearest neighbour (ANN)** search looks only where good answers are likely.

### HNSW, the index Qdrant uses

Picture a road network. The top layer has a few cities linked by motorways. Lower layers add towns and streets. To find an address, start on the motorway, get close, then go down a layer and refine.

- **Building:** each video is linked to its nearest neighbours (`m = 16`).
- **Searching:** hop greedily towards the target while keeping a list of the best candidates so far. The size of that list is **`ef`**.
- **Trade-off:** a larger `ef` finds more of the true best videos, and takes longer.

### What we measured, on 4.37M videos

| Top 500 | Recall | p99 |
|---|---|---|
| Approximate, ef 500 | 99.9% | 11.6ms |
| Approximate, ef 2000 | 100.0% | 15.3ms |
| Exact, in Qdrant | 100% | 55ms |
| Exact, in NumPy | 100% | 101ms |

**Recall here** means "how many of the true nearest did it find?" It says nothing about whether people like them.

**A subtle trap:** videos with identical features have identical vectors, so several answers are equally right. Comparing ids would punish correct answers. We compare *scores* with the 500th best instead.

**An honest note:** with only 7,583 videos in the live pool, exact search would be fine. ANN is there because a real catalogue wouldn't be this small, which is why it was tested on 4.37M.

## Check yourself

1. Why must the interaction between person and video be only a dot product?
2. Do you subtract `log q` when serving?
3. Batch size goes from 2,048 to 256. What changes?
4. Recall is 99.9%, but people hate the results. How?

<details><summary>Answers</summary>

1. So video vectors can be computed in advance and searched with an index. Any deeper interaction would need a computation per pair.
2. No. It corrects the training loss. Subtracting it when serving would put the penalty back.
3. Fewer and easier wrong answers per example, so the task is easier and the vectors usually get worse. The correction still applies.
4. Recall compares with exact search using the *same* model. If the model is bad, ANN finds the wrong videos perfectly.
</details>
