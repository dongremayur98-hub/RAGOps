# 0004. Gemini through google-genai 3.x

- **Status:** Accepted. The choice of API surface is pending the M0.2 smoke test.
- **Date:** 2026-12-15

## Context
RAGOps runs on a MacBook Air with 8 GB of RAM, so local models are ruled out and generation and embeddings come from a hosted API. The budget is small, so a free tier matters while the corpus is public.

Facts checked on 2026-12-15:
- `google-genai` 3.9.0 is Google's current SDK. The older `google-generativeai` has been deprecated since 2025-11-30.
- Paid-tier prices per 1 million tokens:
  - `gemini-3.5-flash-lite`: $0.30 input, $2.50 output (output includes thinking tokens)
  - `gemini-3.8-flash`: $0.75 / $3.75, rising to $1.50 / $7.50 on 2027-01-01
  - `gemini-embedding-2`: $0.20 for text input
- On the free tier, Google uses the content sent to improve its products; on the paid tier it does not.
- Rate limits apply per Google Cloud project and are shown only in AI Studio.
- The SDK does **not retry** unless `retry_options` is set. When set, its defaults are 5 attempts with exponential backoff on 408, 429 and 5xx.

## Decision
- Use **Gemini through `google-genai` 3.x**, called directly (never through LlamaIndex or LangChain wrappers; see ADR-0001).
- Model codes and prices live **only in `Settings`**. A model without a price stops startup, so cost caps can't be silently bypassed.
- From Phase 1, provider calls are isolated in `providers/gemini.py` and injected into `RagService` as functions, so tests use fakes.
- Timeouts and retries are always set explicitly.
- **Free tier means public documents only.** Billing is enabled before any private document is uploaded.

### API surface: Interactions API or `generate_content` (pending M0.2)
The SDK offers two ways to call a model:
- the **Interactions API** (`client.interactions.create`), which Google recommends for new code
- **`client.models.generate_content`**, described as legacy but "fully supported"

Known so far:
- The Interactions API **stores interactions on Google's servers by default** (for `previous_interaction_id`). RAGOps would have to pass `store=False` on every call, because prompts contain retrieved document text.
- `generate_content` is stateless and returns parsed Pydantic objects directly (`response.parsed`).

`scripts/check_gemini.py` sends the same structured-output request through both. The choice is recorded here once it has run, comparing correctness of the JSON, token usage, latency and data handling.

## Alternatives considered
- **OpenAI or Anthropic:** strong models, but no free tier to develop on.
- **Groq:** a free fallback with fast open models; no embedding model of comparable quality.
- **Local models:** ruled out by 8 GB of RAM and limited disk.

## Consequences
- **Easier:** a free tier for development, a multimodal embedding model (useful in Phase 6), long contexts, and a cheap Flash-Lite model for answers.
- **Harder:** free-tier data use limits which documents can be uploaded; limits are opaque; model names change monthly, so they must stay in config.

## Revisit when
Gemini's free tier or prices change materially, or an evaluation run shows another provider is clearly better per dollar. Adding a second provider means introducing a `Protocol` for the provider functions plus an evaluation run (optional in Phase 3).
