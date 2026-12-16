# 0021. Langfuse export: a reviewed allowlist of trace fields, off unless keys are set

- **Status:** Accepted (cost and latency dashboards are built in the Langfuse UI; see "Revisit when")
- **Date:** 2026-12-16
- **Builds on:** [ADR-0009](0009-observability-jsonl-then-langfuse.md) (JSONL now, Langfuse Cloud in P8)

## Context
M8.2 sends traces to Langfuse Cloud, a third party. The rules say never log document text or secrets, and the free Gemini tier is for public documents only. Checked with Context7 and the installed SDK on 2026-12-16 (`langfuse` 5.3.0): the client's `mask` function covers only data attached through SDK calls; with no keys it is a no-op; `create_score` takes a 32-hex trace id, which is what `trace_id` already is.

## Decision
- **The local JSONL record stays the source of truth.** `TraceWriter` writes it, then calls each exporter. An exporter's error is logged (class name only) and never reaches the caller, so a tracing outage cannot fail an answer.
- **An allowlist, not a deny list** (`observability/langfuse_export.py`): only the fields in `SAFE_FIELDS` plus counts and `stage_seconds` are sent. A field added to the trace record later is not exported until it is reviewed and added. `question_masked` (debug text) is never sent.
- **Second layer:** the SDK's `mask` redacts personal data (`redact_pii`) and cuts every string to 200 characters, in case text reaches an observation.
- **Shape:** a trace `ask` (user, tenant and route as trace attributes), a `generation` observation with model, token usage and cost (Langfuse's cost dashboards read these), and two numeric scores per trace: `latency_seconds` and `answer_found`.
- **Off by default.** Both `RAGOPS_LANGFUSE_PUBLIC_KEY` and `RAGOPS_LANGFUSE_SECRET_KEY` must be set (one alone fails at startup). Nothing is sent without them.

## Alternatives considered
- **Wrap the real call path in live spans**: true stage durations, but it threads the SDK through the service. Post-hoc export from the existing record changes no service code; stage timings travel as metadata and total latency as a score.
- **Send questions and answers (masked)**: better debugging, but a regex masker cannot promise to catch names. The hashes and lengths in the record are enough to join with local traces.
- **A deny list of risky fields**: every new field would leak by default.

## Consequences
- Easier: cost per day, per tenant and per model, and latency p50/p95, without running anything.
- Harder: ids (tenant, user, chunk and document ids) do reach a third party; Hobby retention is 30 days. Per-stage bars are not drawn from real spans.
- Spans the SDK cannot deliver (network down) are dropped after retries, with a warning from the SDK; the local JSONL record still has everything.

## Revisit when
Usage passes the Hobby plan's 50,000 units a month (one question is a trace, an observation and two scores), when data rules forbid third-party traces, or when real per-stage spans are needed.
