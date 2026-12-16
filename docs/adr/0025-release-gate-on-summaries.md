# 0025. A release gate that reads committed run summaries, run by hand

- **Status:** Accepted (it has not yet gated a real release: no evaluation run exists yet)
- **Date:** 2026-12-16
- **Builds on:** [ADR-0008](0008-own-evaluation-metrics.md), [ADR-0011](0011-evaluation-configs-in-toml.md)

## Context
M8.5 asks for a manual evaluation-gate workflow before each release, and a monitoring checklist. The existing regression gate (`compare_runs.py --gate`) needs each run's `items.jsonl`, which is git-ignored, so it cannot run in CI. A live evaluation in CI would need the Gemini key and the whole corpus indexed there: about 1,661 chunk embeddings, two days of the free quota, and again for every release. No evaluation run has been made yet, so the gate has nothing real to compare today.

## Decision
- **The gate judges recorded runs, it does not make them.** `evaluation/release_gate.py` reads two runs' committed `summary.json` and returns checks; `scripts/release_gate.py` prints them and exits 0, 1 or 2 (missing summary). Runs are made by hand with `run_eval.py` on the whole corpus, and their summaries are committed.
- **Blocking checks:** both runs complete; comparable (same `dataset_sha256`, `split`, `indexed_documents`); Hit@5 down at most 0.03 (the blueprint's §8.6 number, as in `compare_runs.py`); citation validity down at most 0.02; unanswerable questions abstained down at most 0.05. A metric missing from either run fails, because a release cannot be verified from a number nobody measured. The two newer tolerances are my choice (a small noise margin, no more); change them with evidence.
- **Warnings, not blocks:** p95 latency or cost per item over 1.5 times the baseline's.
- **Judge metrics are not gated** until M2.4 shows the judges agree with human labels.
- **A manual workflow** (`release-gate.yml`, `workflow_dispatch`) takes the two run folder names, checks they are plain names, passes them through the environment (never into the shell text), and runs the script, writing its output to the job summary. It needs no secrets.
- **`docs/monitoring.md`** holds the release and monitoring checklists, each line pointing at where the number is.

## Alternatives considered
- **Run the evaluation inside the workflow:** needs the key and a full index per run; too much quota for the free tier, and the corpus would have to be re-fetched and re-ingested each time.
- **Gate with the paired bootstrap (`compare_runs.py`):** more rigorous, but needs `items.jsonl`; use it locally while developing, and the summary gate for the release record.
- **Only a documented checklist:** nothing would stop a release that skipped it.

## Consequences
- Easier: a release has a recorded, repeatable verdict, and the check runs anywhere with the two summaries.
- Harder: the gate trusts that the committed summary is honest and was made on the configuration being released; the script prints that configuration for the release record, but nothing proves it matches the deployed one.
- A summary-level check cannot see a drop that is small on average but large for one question type; read the by-type table in the run when deciding.

## Revisit when
The first real baseline exists (set the tolerances from the observed noise), the deployment (M8.4) can run the evaluation itself, or paid-tier quota makes a live gate in CI affordable.
