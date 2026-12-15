# 0009. JSONL traces, then Langfuse Cloud in Phase 8

- **Status:** Accepted
- **Date:** 2026-12-15

## Context
Every question needs a trace: which chunks were retrieved with which scores, stage timings, token counts and cost. These traces are how failures are debugged and how cost is controlled. Traces must never contain secrets, and in production must not contain full document text.

Facts checked on 2026-12-15:
- Self-hosting Langfuse needs web and worker containers (each at least 2 CPU and 4 GiB), plus Postgres, ClickHouse (from 8 GiB), Redis and S3. That is not feasible on an 8 GB laptop.
- Langfuse Cloud's Hobby plan includes 50,000 units per month, 30-day retention and 2 users.

## Decision
- **Phases 1–7:** stdlib `logging` with a JSON formatter, a `trace_id` per request, and one trace record per question written to `data/traces/*.jsonl` (ignored by git).
- **Phase 8:** **Langfuse Cloud** (Hobby) on the key functions, with a masking function so document text and personal data are not sent.

Logs carry ids, hashes, scores, timings, model codes, prompt version, token counts, cost, status and error class. They never carry keys, auth headers, passwords, tokens or full document text.

## Alternatives considered
- **Self-hosted Langfuse:** infeasible on this hardware.
- **LangSmith:** familiar from a previous project, but closer to the LangChain ecosystem RAGOps avoids in its core.
- **Arize Phoenix:** local and open source, a reasonable option, but another local service to run.
- **A plain OpenTelemetry collector:** flexible, but no LLM-specific views.

## Consequences
- **Easier:** zero infrastructure for six phases; a hosted dashboard for quality, latency and cost when deploying.
- **Harder:** in Phase 8, traces go to a third party, hence masking and the 30-day retention limit to keep in mind.

## Revisit when
Usage exceeds the Hobby plan, or data rules forbid sending traces to a third party. Langfuse is built on OpenTelemetry, so exporters can be swapped.
