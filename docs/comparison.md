# How the comparison was measured

The README's "How it compares" table asks one question: for everyday jobs, is
a decision model worth its size and speed next to the smaller models gufo also
serves? It is a quick comparison, not a paper: one prompt per model and task,
a few hundred items per task, one machine. Measured 2026-12-06.

## Setup

| Model | Served with | File |
|---|---|---|
| pplx-decider-v1.3 | `gufo serve decision`, this extension | Q8_0, BF16 output layer |
| pplx-decider-flash-v1.3 | `gufo serve decision`, this extension | Q8_0, BF16 output layer |
| d1-Omni-2B | `gufo serve decision`, the LFM3 extension | Q8_0 |
| Qwen3-Reranker-0.6B | `gufo serve rerank` | BF16 |
| EmbeddingGemma 2 | `gufo serve embedding` | BF16 |

gufo revision `f81a286` on an AMD Strix Halo (Radeon 8060S iGPU, gfx1151),
Linux. One model at a time, nothing else on the GPU.

## Tasks

Each data set was shuffled once with a fixed seed, and every model got the
same first N items in the same order. Each task uses its standard measure,
shown out of 100.

| Task | Data | Items | Measure |
|---|---|---|---|
| Reorder search results: science | BEIR SciFact, test | 100 queries | nDCG@10 |
| Reorder search results: finance | BEIR FiQA-2018, test | 100 queries | nDCG@10 |
| Sort text into categories | Banking77, BTZSC's copy (72 categories) | 504 texts | macro-F1 |
| Same meaning or not | PAWS-X, English test | 500 pairs | average precision |
| How similar in meaning | STS-B, test | 500 pairs | Spearman correlation |
| Does the evidence support a claim | SciFact, development claims with their first cited abstract | 250 claims | average precision for "supports" |

- **Search:** every model reorders the same 20 documents per query, the top 20
  from a plain word search (BM25). Some queries have no relevant document in
  those 20 (17 for science, 36 for finance), so these scores sit below
  leaderboards that search a whole collection.
- **Pairs:** each pair is asked both ways round and the two answers averaged.
- **Rerankers and embedding models** are built for search (and embeddings for
  similarity). On the other tasks a low score means "not the right tool", not
  "a bad model".

## Prompts

One prompt per model and task, written before any result and never picked by
score. The decision models get the text as `state` and a plain question:

| Task | Question type | `instructions` |
|---|---|---|
| Search | `noul`, once per document | Does this passage help answer the search query: {query} |
| Categories | `choice` over the 72 category descriptions | Which label describes this text? |
| Same meaning | `noul` | Do Text A and Text B mean the same thing? |
| How similar | `score`, levels 0 to 5 | How similar in meaning are Text A and Text B? |
| Evidence | `choice`: supports, refutes, neither | Does this evidence support the claim, refute it, or neither? Claim: {claim} |

The reranker uses its default instruction. The embedding model uses its
makers' task prompts and scores by cosine similarity. For categories, every
model gets BTZSC's own category wordings.

## Speed and memory

- **Seconds per item:** the median, one request at a time. A decision model's
  item is the sum of its requests (20 for a search query, two for a pair).
- **Memory:** the most GPU memory in use while serving, above idle.
- **Load time:** from gufo's own log.

## How sure the scores are

Each range holds the middle 95% of 1,000 resamples of the items (a
bootstrap). Where two ranges overlap a lot, treat the models as tied.

| Task | pplx-decider-v1.3 | pplx-decider-flash-v1.3 | d1-Omni-2B | Qwen3-Reranker-0.6B | EmbeddingGemma 2 |
|---|---|---|---|---|---|
| Search: science | 73 (65–81) | 69 (61–76) | 61 (53–69) | 70 (63–79) | 74 (66–82) |
| Search: finance | 43 (35–50) | 41 (33–49) | 35 (28–42) | 36 (29–43) | 36 (29–43) |
| Categories | 89 (86–91) | 87 (83–88) | 79 (75–82) | 64 (59–67) | 84 (80–86) |
| Same meaning | 97 (95–98) | 95 (93–97) | 93 (89–95) | 70 (63–76) | 60 (54–67) |
| How similar | 95 (94–96) | 94 (92–95) | 90 (88–92) | 82 (79–85) | 89 (86–90) |
| Evidence | 96 (93–98) | 95 (92–98) | 92 (87–95) | 66 (56–76) | 51 (41–61) |

For scale: leaving the word search's order unchanged scores 65 (science) and
26 (finance); random guessing scores 1 on categories, 44 on same meaning and
38 on evidence. No model failed a request.

## What this does not tell you

- How the models do on other hardware, or with prompts written for your task.
- How the decision models do with many questions in one request; this test
  sent one question per request.
- Speed when many requests arrive at once.
