# 0024. Shorter limits for chat calls, an optional fallback model, and a load test

- **Status:** Accepted (the fallback is off until a model is configured)
- **Date:** 2026-12-16
- **Builds on:** [ADR-0004](0004-gemini-as-llm-provider.md), [ADR-0023](0023-answer-cache-and-tenant-budget.md)

## Context
M8.3 asks for reviewed timeouts, retries and model fallbacks, and a small load test. Every Gemini request used one setting: a 60 s timeout and 5 attempts with waits of 5, 10, 20 and 40 s (`build_http_options`), chosen so that a per-minute quota refills during ingestion. For a person waiting on an answer, that is up to about 5 + 5 minutes of silence in the worst case. Checked with Context7 and the installed SDK (google-genai) on 2026-12-16: `GenerateContentConfig.http_options` and `EmbedContentConfig.http_options` override the client's options for one request; the SDK retries on listed status codes and on `httpx` transport errors, then raises the last error.

## Decision
- **Two sets of limits.** Ingestion, judges and vision keep the patient client defaults. Chat calls (answer generation, follow-up rewrites, the agent's calls, and the question's embedding) pass `interactive_http_options` per request: `interactive_timeout_seconds` (20) and `interactive_max_attempts` (2), 2 s apart: about 42 s at worst.
- **A fallback model** for generation only (`generation_fallback_model`, unset = none; it needs a price in `model_prices`, which the settings check enforces). It is tried once when the main model fails after its retries with a server error, a transport failure (timeout, connection) or a 429 (a rate limit, which includes an exhausted daily quota for that one model, whose own quota the fallback does not share). A bad request (other 4xx) never falls back: it would fail the same way. Judges and vision never fall back, so evaluation always measures the model it names.
- **Honest records:** the ledger and the cost use the model that answered; a warning (error class and both model names, no text) is logged when it falls back.
- **Load test:** `tests/test_concurrency.py` sends 40 chats through 10 threads on the API app with fake Gemini parts (storage, thread pool and traces under concurrency, offline); `scripts/load_test.py` sends concurrent chats to a running API and reports p50, p95, max, and rate-limited versus failed counts. It refuses to run without `--yes-spend`, caps requests at 200 and takes the password from the environment.

## Alternatives considered
- **One shorter limit for everything:** ingestion needs the patience; a per-minute 429 during a large upload would fail.
- **Fall back on every error:** a bad request or a schema mistake would be paid for twice.
- **Fall back for judges:** an evaluation run would silently mix two models.
- **A circuit breaker:** useful at high traffic; with one process and a daily budget it adds state for little.

## Consequences
- Easier: a chat request ends in about 40 s at worst with a clear message, and can still be answered by a second model during a main-model outage.
- Harder: with two attempts a short per-minute 429 now fails the chat sooner (the user tries again) where ingestion would have waited. The trace and Langfuse record `generation_model` from settings, so an answer by the fallback is not marked in them yet (the ledger and the log are).
- The fallback's answer quality is not evaluated; before relying on it, run an evaluation with it as `generation_model`.

## Revisit when
Traffic is high enough that repeated failures should skip the main model for a while (a circuit breaker), or the trace should name the model that answered.
