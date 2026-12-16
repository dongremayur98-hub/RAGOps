# Releasing and monitoring RAGOps

What to check before a release, and what to watch while it runs. Each line says where to look.
Dashboards in Langfuse are built by hand in its UI; this repo sends the data (ADR-0021,
ADR-0022) but does not create the charts.

## Before each release (the release gate, ADR-0025)

1. **CI is green** on the commit to release (lint, offline tests, Postgres tests, `docker-smoke`).
2. **A candidate evaluation run exists for the configuration being released**, on the whole
   corpus: `uv run python scripts/run_eval.py --config eval/configs/<name>.toml`. Commit its
   `eval/runs/<run id>/summary.json` (items.jsonl stays local).
3. **Run the gate** against the baseline run (the one the current release was judged by):
   `uv run python scripts/release_gate.py eval/runs/<baseline> eval/runs/<candidate>`, or
   in GitHub: Actions > Release gate > Run workflow, with the two folder names.
   It blocks on: a run that stopped early, runs that are not comparable (different dataset,
   split or documents), Hit@5 down more than 0.03, citation validity down more than 0.02,
   unanswerable questions abstained down more than 0.05, or a metric missing in either run.
   It warns, without blocking, when p95 latency or cost per item is over 1.5 times the baseline.
4. **Judge metrics are not gated.** Do not treat faithfulness or correctness as passing until
   `scripts/judge_agreement.py` shows the judges agree with the 40 human labels (M2.4).
5. **Write the verdict down:** the gate's output goes in the release notes with the run ids.
6. **Settings that are off by default stay off** unless the release is about them (answer cache,
   fallback model, Langfuse, agent mode, reranking): each needs its own measured run first.

## Watch while it runs

| What | Healthy looks like | Where to look |
|---|---|---|
| Is it up? | `/health` answers, `/ready` says `ready` | the container health check; `GET /ready` (database reachable and schema current) |
| Quality, from users | thumbs-down rate steady or falling | Langfuse score `user_feedback` (1 up, 0 down); locally `answer_feedback` joined to `messages` by `message_id` |
| Quality, by hand (weekly) | 10 recent thumbs-down answers read, causes written down | `SELECT m.trace_id FROM answer_feedback f JOIN messages m ON m.id = f.message_id WHERE f.rating = -1 ORDER BY f.updated_at DESC LIMIT 10` on the database, then open each in `data/traces/<date>.jsonl` or Langfuse |
| Answered share | not drifting down | Langfuse score `answer_found`; `abstain_reason` in the traces |
| Latency p50 and p95 | within the last release's numbers | Langfuse score `latency_seconds`; `stage_seconds` in each trace record shows which stage grew |
| Cost per day | under `RAGOPS_DAILY_BUDGET_USD` | `GET /usage/today` (admin and users); Langfuse cost on the `answer` generation |
| Cost per tenant | no tenant near `RAGOPS_TENANT_DAILY_BUDGET_USD` | `sqlite3 data/usage.sqlite3 "SELECT tenant_id, ROUND(SUM(cost_usd),4) FROM api_calls WHERE day = date('now') GROUP BY tenant_id"` |
| Errors | no growth in 5xx or 429 `usage_limit` | JSON log lines (`level` ERROR and WARNING, with `request_id`); the 429 code `usage_limit` means a cap or budget was hit |
| Fallbacks and exports | rare | log warnings `generation model failed, trying the fallback`, `trace export failed`, `feedback score failed` |
| Security | no unexpected denials | `GET /audit` (admin): refused document access and logins by id; the injection detector logs flagged questions and chunks by id |

## Weekly

- Read the thumbs-down sample above and file what you find.
- Compare the week's `answer_found` and p95 latency with the previous week.
- Check the Langfuse month's usage against the Hobby limit (50,000 units; a question is a
  trace, an observation and two or three scores).
- Re-run the evaluation on the deployed configuration after any change to documents, models
  or settings, and keep the summary.

## Not yet in place

A deployed URL, TLS, a tested backup restore and `docs/runbook.md` belong to M8.4. Until then
these checklists cover a local or CI-built deployment only.
