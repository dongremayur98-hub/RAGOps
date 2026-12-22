# Production readiness checklist

Ordered by dependency: each step needs the ones before it. Tick a box only
when the evidence (a committed run, a test, a doc) exists.

## 1. Offline groundwork (no Gemini)

- [ ] `uv run pytest -m "not live"` and `ruff check .` pass on `main`.
- [ ] Owner reviews `golden_v2.jsonl` (26 new items) and `golden_multihop_v1.jsonl` (9 items) in `app/review_app.py`.
- [ ] `verify_golden_evidence.py` passes on every dataset.
- [ ] Owner reviews the 5 drafted chart questions in `golden_figures_v1.jsonl` (M6.3), then a config points at them.
- [x] Decide deployment platform, managed PostgreSQL, TLS, secrets store, backup schedule (M8.4): Fly.io, Managed Postgres, Fly's TLS and secrets, platform backups (ADR-0031). Still to accept: the 24-hour recovery target.

## 2. Evaluation baseline (needs Gemini quota)

- [ ] Check the untracked judged run `eval/runs/20261217T115005Z_baseline-judged_276e4b95/`; resume or redo until complete.
- [ ] Owner writes 40 human labels (`app/label_app.py`).
- [ ] `judge_agreement.py`: accuracy >= 0.8 or kappa >= 0.6 per judge metric. Until then no judge metric is trusted.
- [ ] Commit the judged baseline on the current default (`hybrid_rrf`).
- [ ] Recalibrate `min_similarity_to_answer` on golden_v1's dev split (0.55 never fires today).

## 3. Retrieval experiments (Phase 3)

- [ ] Chunking: `chunk-256-32`, `chunk-1024-128`, `markdown-512-64`.
- [ ] Cohere rerank (experiment 5; public documents only).
- [ ] Query rewrite, multi-query, neighbor context.
- [ ] Choose the default per the evidence; write an ADR if it changes.
- [ ] `experiment_report.py`; tag `phase-3`.

## 4. Security, live (Phase 5)

- [ ] `scripts/red_team.py` (16 attacks); record in `docs/red-team.md`; fix any breach.
- [ ] `scripts/eval_rbac.py`: no viewer sees another department's content.
- [ ] Decide whether the injection detector should block, not only log.
- [ ] Tag `phase-5`.

## 5. Multimodal and agent runs (Phases 6 and 7)

- [ ] Scanned, tables and figures configs beat text-only on their subsets, with no dev regression.
- [ ] `multihop-agent` beats `multihop-single-pass`; `agent-auto-dev` shows no regression against `baseline-judged`.
- [ ] Turn on in production only the features that won.

## 6. PostgreSQL and platform (owner approves the install)

- [ ] PostgreSQL 17 + pgvector available; `pytest -m postgres` passes.
- [ ] `copy_database.py`, then `reindex.py`; parity runs `pgvector-parity` (Hit@5 within 2 points) and `pgvector-keyword`.
- [ ] App role created (`ragops.db.app_role`), grants re-run after each migration; `test_row_level_security.py` passes as that role.
- [ ] `restore_check.py` passes against the managed database.
- [ ] If `agent_clarification` is on: checkpoint `setup`, then the real page run.

## 7. Live checks of untested integrations

- [ ] Billing enabled before any private document (free tier = public only).
- [ ] Langfuse against a real account; confirm no text or secrets leave.
- [ ] `load_test.py` against a running API: caps, 429s, timeouts, fallback model.
- [ ] Answer cache and tenant daily budget behave under real use.

## 8. Release gate

- [ ] `release_gate.py <baseline> <candidate>` passes on real committed runs.
- [ ] Wire the manual `release-gate.yml` workflow into the release routine.

## 9. Deploy

- [ ] Work through [deploy-fly.md](deploy-fly.md), including every "check" step (the app role under row-level security first).
- [ ] Image published (`vX.Y.Z` tag, `image.yml`) and smoke-tested.
- [ ] TLS in front of API and UI; secrets in a store, not `.env`; `RAGOPS_JWT_SECRET` set.
- [ ] Backups scheduled, with one restore drill done.
- [ ] One API replica, or move rate limits to Redis first.
- [ ] First admin and tenant created; accounts, groups and sharing checked end to end.

## 10. Launch and operate

- [ ] `docs/monitoring.md` checklists in place: alerts on errors, latency, cost and cap hits.
- [ ] Runbook walked through once (restore, rollback, key rotation).
- [ ] Go/no-go review: every box above ticked or explicitly waived in an ADR.
