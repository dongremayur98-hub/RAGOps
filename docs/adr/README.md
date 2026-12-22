# Architecture Decision Records

Each ADR records one important decision: the context, what we chose, what we rejected and why, and what would make us revisit it. ADRs are never rewritten to change history. A changed decision gets a new ADR that supersedes the old one.

| ADR | Decision | Status |
|---|---|---|
| [0001](0001-llamaindex-as-component-library.md) | LlamaIndex as a component library, not a framework | Accepted |
| [0002](0002-langgraph-only-in-phase-7.md) | LangGraph only in Phase 7, for routed complex questions | Accepted |
| [0003](0003-vector-store-chroma-then-pgvector.md) | Chroma for Phases 1–3, then PostgreSQL + pgvector | Accepted |
| [0004](0004-gemini-as-llm-provider.md) | Gemini through google-genai 3.x | Accepted (API surface: `generate_content`) |
| [0005](0005-embedding-model-gemini-embedding-2.md) | `gemini-embedding-2` at 768 dimensions | Accepted |
| [0006](0006-pdf-parser-pymupdf.md) | PyMuPDF as the PDF parser | Accepted |
| [0007](0007-streamlit-ui.md) | Streamlit as the UI through Phase 7 | Accepted |
| [0008](0008-own-evaluation-metrics.md) | Own metrics and validated judges; Ragas optional | Accepted |
| [0009](0009-observability-jsonl-then-langfuse.md) | JSONL traces, then Langfuse Cloud in Phase 8 | Accepted |
| [0010](0010-modular-monolith.md) | A modular monolith, no microservices | Accepted |
| [0011](0011-evaluation-configs-in-toml.md) | Evaluation configs in TOML, read with `tomllib` | Accepted |
| [0012](0012-sqlalchemy-schema-on-sqlite-or-postgres.md) | One SQLAlchemy schema, on SQLite locally or PostgreSQL in production | Accepted |
| [0013](0013-own-logins-jwt-argon2.md) | RAGOps keeps its own logins: Argon2 passwords and short-lived HS256 tokens | Accepted |
| [0014](0014-authorization-prefilter-and-row-level-security.md) | Authorization: a scope resolved in SQL before every search, and Row-Level Security underneath | Accepted |
| [0015](0015-audit-log-and-rate-limits.md) | An insert-only audit table in the app's database, and rate limits in the API process | Accepted |
| [0016](0016-multimodal-assets-and-vision-ocr.md) | Document assets, chunk kinds, and Gemini vision for scanned pages | Accepted |
| [0017](0017-tables-as-assets-and-markdown-chunks.md) | Tables as assets and Markdown chunks, in a collection of their own | Accepted |
| [0018](0018-figures-described-by-vision.md) | Figures found by PyMuPDF, described by Gemini vision, optionally shown to the answer model; table detection in a child process | Accepted |
| [0019](0019-agent-for-complex-questions.md) | A LangGraph agent for comparison and multi-hop questions, behind a keyword router; off by default | Accepted |
| [0020](0020-docker-image.md) | One Docker image built and smoke-tested in CI; the API listens on 0.0.0.0 inside it, published on localhost only | Accepted |
| [0021](0021-langfuse-export-allowlist.md) | Langfuse export: a reviewed allowlist of trace fields, off unless both keys are set | Accepted |
| [0022](0022-answer-feedback.md) | Answer feedback: a thumbs rating keyed by trace id, no comments, scored in Langfuse | Accepted |
| [0023](0023-answer-cache-and-tenant-budget.md) | An exact-match answer cache (off by default) and a per-tenant daily budget | Accepted |
| [0024](0024-chat-timeouts-and-fallback-model.md) | Shorter limits for chat calls, an optional fallback model, and a load test | Accepted |
| [0025](0025-release-gate-on-summaries.md) | A release gate that reads committed run summaries, run by hand | Accepted |
| [0031](0031-fly-io-deployment.md) | Deploy to Fly.io: one machine for API and worker, Managed Postgres, the platform's own backups | Accepted |
| [0030](0030-pgvector-parity-and-full-text-search.md) | pgvector matches Chroma; PostgreSQL full-text search replaces BM25 under hybrid search | Accepted |
| [0029](0029-default-retrieval-hybrid-rrf.md) | Default retrieval strategy: hybrid search fused with reciprocal rank fusion | Accepted |
| [0028](0028-agent-clarification-and-checkpoints.md) | Asking one clarifying question: `interrupt()` before any retrieval, with a text-free checkpoint | Accepted |
| [0027](0027-agent-budgets.md) | One question's budget for the agent: soft stop, hard cap, recursion limit | Accepted |
| [0026](0026-portable-operations.md) | Operations independent of the platform: a restore check, a published image, a runbook | Accepted |

## Template

Copy this for a new ADR, numbered next in sequence (`NNNN-short-title.md`).

```markdown
# NNNN. Title stating the decision

- **Status:** Proposed | Accepted | Superseded by NNNN
- **Date:** YYYY-MM-DD

## Context
What forces the decision: requirements, constraints, verified facts.

## Decision
What we chose, stated plainly.

## Alternatives considered
Each option, and why it lost.

## Consequences
What gets easier, what gets harder, and what it costs.

## Revisit when
The concrete conditions that would reopen the decision, and how to migrate.
```
