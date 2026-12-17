# 0029. Default retrieval strategy: hybrid search fused with reciprocal rank fusion

- **Status:** Accepted (chosen on the dev and test splits on 2026-12-17; reopen if the remaining Phase 3 runs say otherwise, see "Revisit when")
- **Date:** 2026-12-17
- **Builds on:** [ADR-0008](0008-own-evaluation-metrics.md), [ADR-0011](0011-evaluation-configs-in-toml.md)

## Context
Until now `retrieval_strategy` has been `vector`, "until an evaluation run shows another is better". Experiments 1–4 (M3.2/M3.5) compared six strategies on retrieval only: vector, BM25, hybrid with relative-score fusion (alpha 0.3, 0.5, 0.7) and hybrid with reciprocal rank fusion (RRF, k = 60). They ran on the dev split first and then, once, on the test split. They cost no Gemini calls, because the question embeddings were already cached. All runs used the same 16 indexed documents and the same chunker (`sentence-512-64`).

| Strategy | dev Hit@5 | dev MRR | test Hit@5 | test MRR |
|---|---|---|---|---|
| vector | 0.833 | 0.598 | 0.833 | 0.625 |
| bm25 | 0.833 | 0.715 | 1.000 | 0.694 |
| hybrid_relative 0.3 | 0.917 | 0.739 | 1.000 | 0.722 |
| hybrid_relative 0.5 | 0.917 | 0.765 | 0.833 | 0.767 |
| hybrid_relative 0.7 | 0.917 | 0.718 | 0.833 | 0.833 |
| **hybrid_rrf** | **1.000** | 0.711 | **1.000** | 0.783 |

Dev has 12 answerable questions and test has 6, so one question moves Hit@5 by 0.083 on dev and 0.167 on test. Paired bootstrap 95% intervals against vector (`scripts/compare_runs.py`):
- **Hit@5:** no gain is significant on either split (every interval includes 0).
- **MRR:** on dev, only hybrid_rrf (+0.113) and alpha 0.7 (+0.120) have intervals above 0. On test, no interval is above 0 (alpha 0.7's touches 0 at its lower end).
- **Time:** hybrid adds about 0.34 s per search, mostly BM25 (vector took 0.007 s). This is significant on both splits. Live, the query embedding adds about 2 s to every strategy.

## Decision
- `retrieval_strategy` defaults to **`hybrid_rrf`**.
- The tuning knobs stay where they are: `rrf_k` 60 and `fusion_candidates` 30.
- Every committed evaluation config sets `retrieval_strategy` itself, so no existing experiment or baseline changes meaning. `baseline-vector.toml` stays the vector reference.

Why RRF and not a relative-score variant:
- It was best or tied for best on Hit@5 on both splits (1.000 and 1.000). Alpha 0.5 and 0.7 each missed one test question that vector also missed.
- It has no weight to tune (alpha), so there is nothing to overfit to 18 questions.
- It fuses by rank, so it doesn't depend on how BM25 and cosine scores are scaled.
- Its MRR was above vector's on both splits.

## Alternatives considered
- **Stay on `vector`:** the cheapest and fastest. It lost on MRR on both splits and missed questions that keyword search finds (exact names, section numbers, defined terms).
- **`bm25` alone:** also reached Hit@5 1.000 on test, but 0.833 on dev, and it can't match a paraphrased question.
- **`hybrid_relative` with alpha 0.7:** the best test MRR (0.833). Rejected because its Hit@5 was 0.833 on test, and because choosing alpha on 6 questions would be tuning to the test split.
- **Wait for more golden questions:** this is what would settle the choice. But the default can be changed again by a one-line setting, and every config pins its own strategy, so deciding now costs little.

## Consequences
- **Easier:** exact terms, names and numbers are found by keyword search, and paraphrases by vectors. Retrieval no longer depends on one signal.
- **Harder:**
  - A search takes about 0.34 s longer, because BM25 runs on every question. The in-memory BM25 index must be built or loaded for the caller's readable documents.
  - On pgvector the keyword half is PostgreSQL full-text search with `ts_rank`, not BM25 (ADR-0012 and the M4.2 notes), so the strategy is the same in name and slightly different in ranking. The parity runs wait for a PostgreSQL server.
  - The answer-cache fingerprint includes the strategy, so cached answers from before the change are not reused.
- **Honest limits:** no Hit@5 gain is statistically significant. The evidence is "consistently not worse and better on rank", not "proven better". The similarity gate (`min_similarity_to_answer`) still uses the cosine to the question, as before, and still never fires (it stays at 0.55 until recalibrated on the dev split).

## Revisit when
- Chunking (M3.1), reranking (M3.3) or query-transform (M3.4) runs show a combination that beats `hybrid_rrf` on the dev split. Then choose the new default among those on dev, and confirm it once on the test split.
- The golden set grows enough (for example 40 or more answerable questions) that the intervals separate the strategies.
- The pgvector parity runs show the full-text half behaves worse than BM25. Then use `hybrid_rrf` only on Chroma, or fix the keyword side.
- Hybrid's extra 0.34 s breaks a latency target in the Phase 8 load test.
