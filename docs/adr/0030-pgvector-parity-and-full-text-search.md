# 0030. pgvector matches Chroma; PostgreSQL full-text search replaces BM25 under hybrid search

- **Status:** Accepted for the dev split (12 answerable questions, run on 2026-12-21); reopen if a larger or the test split disagrees, see "Revisit when"
- **Date:** 2026-12-21
- **Builds on:** [ADR-0003](0003-vector-store-chroma-then-pgvector.md), [ADR-0029](0029-default-retrieval-hybrid-rrf.md)

## Context
ADR-0003 says to move from Chroma to PostgreSQL + pgvector in Phase 4, and to switch only if retrieval quality stays within tolerance on the same evaluation. It also names a risk: PostgreSQL full-text search (`ts_rank`) ranks differently from BM25, and if it is clearly worse than BM25, the fallback is an in-memory BM25 per tenant or a BM25 extension.

The code was ready in M4.2, but no PostgreSQL server was available to run the comparison. On 2026-12-21 the machine got PostgreSQL 17.12 and pgvector 0.8.1 (built from source, because Homebrew's pgvector has no build for 17). Three runs then used the same 16 documents, 1,661 chunks, chunker (`sentence-512-64`), dataset (`golden_v1`, dev split) and question embeddings as the Chroma runs, with `retrieval_top_k = 10` and no Gemini calls:

| Run | Compared with | Hit@1 | Hit@5 | Hit@10 | MRR | Seconds per search |
|---|---|---|---|---|---|---|
| `pgvector-parity` (vector) | `baseline-vector` | 0.417 vs 0.417 | 0.833 vs 0.833 | 1.000 vs 1.000 | 0.598 vs 0.598 | 0.010 vs 0.025 |
| `pgvector-keyword` (full-text only) | `bm25` | 0.333 vs 0.667 | 0.917 vs 0.833 | 1.000 vs 0.917 | 0.561 vs 0.715 | 0.018 vs 0.43 |
| `pgvector-hybrid-rrf` (RRF, k = 60) | `hybrid-rrf` | 0.583 vs 0.500 | 1.000 vs 1.000 | 1.000 vs 1.000 | 0.743 vs 0.711 | 0.036 vs 0.37 |

(Each cell reads pgvector, then its Chroma and BM25 comparison run.) Paired bootstrap 95% intervals show one significant quality difference: full-text search alone loses on Hit@1 (interval -0.583 to -0.083). No other quality difference is significant, and the Hit@5 gate passed for vector and RRF (change 0.0). Speed is significantly better on pgvector for full-text and RRF.

The vectors in the pgvector collection are the ones Chroma stores, copied by `scripts/copy_chroma_vectors.py`, not new embeddings. 559 of the 1,661 chunks were embedded before the embedding cache existed (M3.1), so `reindex.py` would have embedded them again and spent quota. Copying keeps the comparison to the stores alone: the same vectors, held as 32-bit floats in pgvector, differ from Chroma's by at most 1.5e-8 in a 200-chunk sample.

## Decision
- **pgvector is accepted as the production store.** Vector search is identical to Chroma's on the evaluation, and the default strategy (`hybrid_rrf`, ADR-0029) is not worse.
- **PostgreSQL full-text search is the keyword half of hybrid search on pgvector.** ADR-0003's fallback (in-memory BM25 per tenant, or a BM25 extension) is not built. Keyword-only search is the one place full-text is clearly worse (Hit@1), and the default strategy never uses it alone.
- **`vector_store` stays `chroma` by default.** The default is for local development; deployments set `vector_store = "pgvector"` with `RAGOPS_DATABASE_URL`. Changing the default is a separate decision that needs a PostgreSQL server wherever the app runs.
- **Moving an existing index to PostgreSQL** uses `copy_database.py`, then `reindex.py` when its dry run reports 0 uncached texts, or `copy_chroma_vectors.py` when it does not. Both cost no embedding calls in that case.

## Alternatives considered
- **In-memory BM25 per tenant next to pgvector:** it would keep the ranking BM25 gave, but each replica would hold an index per tenant in memory, rebuild it after every ingest and delete, and filter it by permission outside the database. The evidence does not justify that.
- **A BM25 extension for PostgreSQL:** another extension to build and keep upgraded on a managed database, for a gain the hybrid runs do not show.
- **Re-embedding with `reindex.py`:** it would have spent 559 of the day's 1,000 free embeddings and compared two sets of embeddings instead of two stores.

## Consequences
- **Easier:** one database holds the metadata, permissions, chunks, vectors and keyword index, with permission filtering in the same SQL query. Search is about ten times faster than Chroma plus in-process BM25 on this corpus.
- **Harder:** the numbers rest on 12 questions. A keyword-only or `bm25` strategy on PostgreSQL ranks the right chunk lower than BM25 does, so anyone choosing those strategies there should know it. `to_tsvector('english', ...)` also fixes the language: documents in another language need another text search configuration and a migration.
- **Not covered:** retrieval on PostgreSQL has not been measured with a reranker, query rewriting, or on the test split. Answer quality was not run, because retrieval is all the store changes. The `postgres` tests pass locally (82) and run in CI against `pgvector/pgvector:pg17`.

## Revisit when
- The test split, `golden_v2` (more questions) or a larger corpus shows `pgvector-hybrid-rrf` more than 2 Hit@5 points below `hybrid-rrf` on Chroma: then build the BM25 fallback from ADR-0003.
- The corpus holds documents in more than one language.
- The local PostgreSQL version differs from production's: re-run the three configs against the production database before the first release, and use `release_gate.py` on them.
