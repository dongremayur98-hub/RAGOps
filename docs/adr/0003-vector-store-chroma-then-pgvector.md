# 0003. Chroma for Phases 1–3, then PostgreSQL + pgvector

- **Status:** Accepted
- **Date:** 2026-12-15

## Context
Phases 1–3 need a vector index that is easy to learn and runs without a server on an 8 GB laptop. From Phase 4, RAGOps needs a system of record for documents, versions, permissions, jobs, conversations and audit events. Authorization must be enforced inside each search, which needs joins against permission tables.

Facts checked on 2026-12-15:
- Chroma runs embedded (`PersistentClient`) and filters on metadata. Its hybrid (sparse + dense) search is documented for Chroma Cloud only.
- pgvector 0.8 added iterative index scans, so filtered HNSW queries can still return k results. HNSW on the `vector` type supports up to 2,000 dimensions.
- PostgreSQL 17 and pgvector are available natively through Homebrew, so no Docker is needed.

## Decision
- **Phases 1–3:** Chroma, embedded, as a **rebuildable index**. A SQLite registry is the source of truth for which documents exist and their state.
- **Phase 4 onward:** **PostgreSQL + pgvector as the single store** for metadata, permissions, chunks, vectors, full-text search, jobs and audit events.
- **Qdrant** is the measured fallback, not the default.

Collections are named `chunks__{model}__{dimensions}__{chunker}`, so vectors from different setups never mix.

## Alternatives considered
- **pgvector from Phase 1:** a database server and migrations before the RAG basics are learned.
- **Qdrant (with Postgres):** the best native hybrid search and filtering, but a second datastore to keep in sync with Postgres, and authorization joins across two systems.
- **Chroma server for production:** hybrid search is Cloud-only, and permissions would live apart from the data they protect.

## Consequences
- **Easier:** one database gives transactions, joins for access control and Row-Level Security; backups and operations cover one system.
- **Harder:** Postgres full-text search ranks differently from true BM25, so keyword quality must be measured against the Phase 3 BM25 baseline in Phase 4. If it is clearly worse, keep an in-memory BM25 per tenant or evaluate a BM25 extension for Postgres.
- **Learning value:** both an embedded vector store and SQL with vectors.

## Revisit when
Any of these is true, measured on our own workload:
- more than about 10 million chunks
- filtered vector search misses its latency target after tuning
- vector search needs to scale independently of the database
- native sparse + dense hybrid search is clearly better on the evaluation set

**Migration path:** originals are always stored, so moving stores means re-ingesting into the new one, then running the same evaluation on both and switching only within tolerance. Both index implementations sit behind one small `Protocol` (`upsert`, `search`, `keyword_search`, `delete_document`, `count`), introduced in Phase 4 when the second implementation appears.
