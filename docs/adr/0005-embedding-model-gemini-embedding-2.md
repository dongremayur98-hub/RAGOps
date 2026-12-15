# 0005. `gemini-embedding-2` at 768 dimensions

- **Status:** Accepted
- **Date:** 2026-12-15

## Context
Embeddings decide retrieval quality, and every stored vector depends on the model and size chosen. Changing either later means re-embedding the whole corpus.

Facts checked on 2026-12-15:
- `gemini-embedding-2` accepts inputs of up to 8,192 tokens and is multimodal (text, image, video, audio, PDF).
- It supports 128 to 3,072 dimensions. Google recommends 768, 1,536 or 3,072, and truncated vectors are **renormalized automatically**.
- It has no `task_type`. Text prefixes are used instead:
  - documents: `title: {title} | text: {chunk}`
  - queries: `task: search result | query: {question}`
- pgvector's HNSW index on the `vector` type supports up to 2,000 dimensions.

## Decision
Use `gemini-embedding-2` at **768 dimensions**, with the prefixes above. Every text is sent as its own `types.Content`, and the number of returned vectors is asserted to equal the number of texts.

## Alternatives considered
- **`gemini-embedding-001`:** 2,048-token inputs, supports `task_type`, but needs manual normalization below 3,072 dimensions.
- **OpenAI `text-embedding-3-*`:** good quality, but paid only.
- **Local models (bge, MiniLM):** cost RAM and disk that this laptop doesn't have, and usually need PyTorch.
- **1,536 or 3,072 dimensions:** more storage and slower search; 3,072 exceeds pgvector's HNSW limit for `vector`.

## Consequences
- **Easier:** long chunks fit in one embedding; multimodal embeddings are available for Phase 6; normalized vectors make L2 and cosine rankings identical; 768 dimensions keep storage small.
- **Harder:**
  - Prefix conventions must be applied consistently, because there is no `task_type`.
  - **The list-aggregation trap (confirmed by M0.2 on 2026-12-15):** a plain list of 3 strings came back as **1 combined vector**. One `types.Content` per text returned 3 vectors of 768 dimensions, each with norm 1.0000. So one `Content` per text plus an assertion that vectors == texts is mandatory.
  - The vectors are locked to this vendor's model.
  - **Batching and quota (measured in M1.3 on 2026-12-15, free tier):** requests of 20, 40 and 100 texts returned vectors identical to embedding each text alone (cosine 1.00000), including a text more than 8,192 tokens into the request. So 8,192 tokens is a limit per text, not per request. The free tier allowed roughly 39,000 to 51,000 embedding tokens per minute: 100 chunks (39,086 tokens) succeeded in a fresh minute but got `429 RESOURCE_EXHAUSTED` right after about 12,000 tokens of earlier calls. Ingestion therefore paces itself by tokens per minute (`RAGOPS_MAX_EMBED_TOKENS_PER_MINUTE`, default 30,000) and sends up to 100 texts per request.
  - **Daily quota (hit on 2026-12-15):** the free tier allows **1,000 embed requests per day for `gemini-embedding-2`, and every text in a batch counts as one** (quota id `EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier`; it resets at midnight Pacific time). The 16-PDF corpus has about 1,661 chunks, so ingesting it takes two days on the free tier, and query embeddings share the same 1,000. The provider turns this 429 into `DailyQuotaExceededError`, and `ingest_folder.py` stops at it; running it again resumes. Enabling billing lifts the limit (embedding the whole corpus costs about $0.14).
  - The Gemini API can't report truncation (`truncated` and `auto_truncate` are Vertex-only in google-genai 3.9.0). Chunks of at most 512 tokens stay far below the per-text limit.

## Revisit when
An evaluation run shows another model or size is clearly better. Migration means re-embedding into a new collection or column named for the new model and size, then comparing both. The embedding cache (Phase 3) and the Batch API (if it supports embeddings, still unverified) reduce the cost.
