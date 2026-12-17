# RAGOps

**An enterprise RAG platform that grounds every answer in the documents you're allowed to see, with checked citations, measured quality and authorization enforced in the database.**

> **Status: the code of every phase is built; the measurement runs are under way.** Phase 0 is done (tagged `phase-0`). Phase 1 (basic RAG) is done (tagged `phase-1`): ingestion and answering work end to end, and its baseline is measured on the whole 16-document corpus ([docs/baselines.md](docs/baselines.md): Hit@5 0.833, citation validity 1.0, 4 of 4 unanswerable questions abstained). Phases 2–8 were started early and their code is merged: the evaluation harness, retrieval experiments, the FastAPI platform with PostgreSQL + pgvector, security and tenancy, multimodal ingestion, the agent, and production hardening. What remains is mostly measurement: each phase's acceptance runs, the human review and labeling steps, and the deployment itself, which waits for a platform choice. The roadmap below has the detail.

## What it does

Organizations upload documents: PDF, Word (DOCX) and Markdown. RAGOps parses, cleans, chunks, embeds and indexes them. Each chunk keeps its **provenance**: the document, its version, and the page or section it came from.

Users ask questions in plain language and get answers that:
- come **only from documents they are allowed to see**
- carry citations that are **validated automatically**
- say "I don't know" (**abstain**) when the evidence is weak, instead of guessing

## Why

Enterprise knowledge sits in long documents. Naive document chatbots:
- hallucinate
- cite sources that don't support their claims
- leak documents across teams
- can't prove their quality or what they cost

RAGOps is built to fix each of these.

## Design principles

1. **Measurable.** Every change is an experiment against a golden dataset. Each run records retrieval metrics, answer metrics, latency, cost and a snapshot of the configuration.
2. **Secure.** Authorization happens in the database *before* retrieval: SQL filters, Row-Level Security, tenant isolation and an audit trail. Prompts are never trusted to enforce access.
3. **Honest.** Citations are checked, the system abstains when the evidence is weak, and retrieved text is treated as untrusted data.
4. **Operable.** Structured logs and traces, cost caps, retries, timeouts, health checks, CI and a deployment pipeline.

## How it works

```mermaid
flowchart LR
  U["User"] --> API["API / UI"]
  API --> RET["Authorized retrieval<br/>vector + keyword + fusion + rerank"]
  RET --> DB[("PostgreSQL + pgvector")]
  API --> GEN["Generation +<br/>citation validation"]
  GEN --> LLM["Gemini API"]
  W["Ingestion worker"] --> DB
  W --> LLM
```

It is a **modular monolith**: one Python package, `ragops`.
- **Phases 1–3:** a Streamlit UI calls the package directly. Storage is Chroma for vectors and SQLite for the document records. From M4.1 those records live in one SQLAlchemy schema that runs on SQLite locally and on PostgreSQL in production ([ADR-0012](docs/adr/0012-sqlalchemy-schema-on-sqlite-or-postgres.md)).
- **Phase 4 onward:** a FastAPI process and an ingestion-worker process share one PostgreSQL + pgvector database. That database is the single system of record.

## Stack

| Area | Choice |
|---|---|
| Language and tooling | Python 3.12, uv, ruff, pytest, GitHub Actions |
| LLM and embeddings | Gemini via `google-genai` (called directly) |
| Parsing | PyMuPDF (PDF), python-docx (DOCX), plain Python (Markdown) |
| Chunking and BM25 | LlamaIndex, used as a component library only |
| Storage | Chroma + SQLite (P1–P3), then PostgreSQL 17 + pgvector (P4+) |
| API and UI | Streamlit (P1), FastAPI (P4) |
| Agents | LangGraph, for complex questions only (P7) |
| Observability | JSON logs (P1), Langfuse Cloud (P8) |

## Roadmap

Each phase ends with working software, passing tests and measured results. There are no dates: a phase is done when its acceptance criteria pass.

| Phase | Goal | Status |
|---|---|---|
| 0. Foundation | uv project, config, CI, Gemini smoke test, architecture docs and ADRs, seed golden set | Done, tagged `phase-0` (scaffold, config, CI, docs, Gemini smoke test, and the seed golden set, reviewed by the owner on 2026-12-15) |
| 1. Basic RAG | Upload a PDF, ask a question, get an answer with page citations; baseline metrics | Done, tagged `phase-1` (M1.1–M1.3 ingestion, M1.4 retrieval and answering, M1.5 web UI, M1.6 retrieval and answer metrics; baseline recorded in [docs/baselines.md](docs/baselines.md)) |
| 2. Evaluation harness | ~100-item golden set, LLM judges validated against human labels, experiment runner | In progress (M2.1: dev/test splits, candidate drafting and a review page; the draft run has not run yet. M2.2: chunk-independent relevance and context metrics. M2.3: answer judges built. M2.4: blind labeling page and judge-agreement report built; the 40 human labels come after the judged baseline run. M2.5: resumable experiment runner from TOML configs and a run comparison with bootstrap confidence intervals; baseline v1 is next) |
| 3. Retrieval engineering | Chunking, BM25 + hybrid fusion, reranking, query rewriting, each measured | In progress (M3.2: BM25 and hybrid fusion built, selectable by setting; the default stays vector search until the experiment runs. M3.1: embedding cache built, so no text is embedded twice; chunking experiments (256/512/1,024 tokens, section-aware Markdown) ready to run. M3.3: optional Cohere reranking with a fallback to the fused order. M3.4: follow-up rewriting in chat, optional query rewriting, multi-query and neighbor expansion. M3.5: per-answer setup and timings in the UI, and an experiment table; the new default is chosen once the runs exist) |
| 4. Platform | FastAPI, PostgreSQL + pgvector, background ingestion worker, document versioning | Built (M4.1–M4.5); the pgvector parity runs wait for a PostgreSQL server |
| 5. Security and tenancy | Auth, roles, document ACLs, Row-Level Security, audit, canary leak tests | Built (the `phase-5` tag waits for the live red-team run): M5.1 threat model ([docs/threat-model.md](docs/threat-model.md)) and canary test harness; M5.2 logins and roles; M5.3 document permissions and Row-Level Security; M5.4 audit log, rate limits, secure deletion; M5.5 red-team suite ([docs/red-team.md](docs/red-team.md)) and RBAC golden items |
| 6. Multimodal | Scanned pages (OCR), tables, figures and charts | In progress (M6.1: document assets and scanned pages read by Gemini vision; M6.2: tables as Markdown chunks with caption and header; M6.3: figures and charts described by Gemini vision, optionally shown to the answer model; M6.4: table, figure and scanned-page citations labelled and shown as thumbnails, ingestion cost per page; all off by default, with golden subsets whose runs wait for the API) |
| 7. Agentic RAG | LangGraph multi-step workflow for complex questions, adopted only if evaluation shows it helps | In progress (M7.1: a comparison and multi-hop golden subset, 9 items, waiting for the owner's review and the single-pass run; M7.2: the agent graph and router, off by default; M7.3 part 1: a per-question budget of model calls, tokens, cost and time, see [ADR-0027](docs/adr/0027-agent-budgets.md); M7.3 part 2: the agent may pause once to ask a clarifying question, with a text-free checkpoint, off by default, see [ADR-0028](docs/adr/0028-agent-clarification-and-checkpoints.md); M7.4: the evaluation runner records a question stopped by its budget as a failed item; the agent vs single-pass comparison waits for the runs) |
| 8. Production | Docker image built in CI, tracing, caching, rate limits, deployment, release evaluation gate | In progress (M8.1: Dockerfile, `.dockerignore` and a CI smoke test; see [ADR-0020](docs/adr/0020-docker-image.md); M8.2 part 1: Langfuse Cloud export with an allowlist and masking, off unless keys are set, see [ADR-0021](docs/adr/0021-langfuse-export-allowlist.md); M8.2 part 2: thumbs up or down on answers, stored and sent to Langfuse as a score, see [ADR-0022](docs/adr/0022-answer-feedback.md); M8.3 part 1: an exact-match answer cache and a per-tenant daily budget, see [ADR-0023](docs/adr/0023-answer-cache-and-tenant-budget.md); M8.3 part 2: shorter chat timeouts, an optional fallback model and a load test, see [ADR-0024](docs/adr/0024-chat-timeouts-and-fallback-model.md); M8.5: a manual release gate on committed run summaries and a release and monitoring checklist, see [ADR-0025](docs/adr/0025-release-gate-on-summaries.md) and [docs/monitoring.md](docs/monitoring.md); M8.4 platform-independent part: a CI-tested backup restore check, release image publishing and [docs/runbook.md](docs/runbook.md), see [ADR-0026](docs/adr/0026-portable-operations.md); the deployment itself waits for a platform choice) |

## Documentation

- [Architecture](docs/architecture.md): how the pieces fit together, both pipelines, data and security, and what is built today versus planned.
- [Architecture Decision Records](docs/adr/README.md): why each major technology was chosen, what was rejected, and when to revisit.
- [Baselines](docs/baselines.md): the measured Phase 1 baseline every quality change is compared with.
- [Experiments](docs/experiments.md): every evaluation run's summary, one table per comparable setup (written by `scripts/experiment_report.py`).
- [Threat model](docs/threat-model.md) and [red-team suite](docs/red-team.md): what is defended, how, and the tests that prove it.
- [Monitoring](docs/monitoring.md) and [runbook](docs/runbook.md): the release gate, the monitoring checklist, backups and restores.

## Getting started

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and every dependency for you.

```bash
uv sync                       # creates .venv and installs the exact locked versions
cp .env.example .env          # then put your Gemini API key in .env
uv run pytest -m "not live"   # offline tests, the same suite CI runs
uv run ruff check . && uv run ruff format --check .
```

Every setting is documented in [.env.example](.env.example). An invalid or misspelled setting stops the app at startup with a message naming the problem.

> While RAGOps runs on Gemini's free tier, upload **public documents only**: Google may use free-tier inputs to improve its products.

### Using the app

First give the API a secret to sign logins with, and create the first admin:

```bash
echo "RAGOPS_JWT_SECRET=$(openssl rand -hex 32)" >> .env
uv run python -m ragops.auth create-user --email you@example.com --role admin   # asks for a password (12+ characters)
```

Then start both:

```bash
uv run python -m ragops.api                 # the API on http://127.0.0.1:8000 (keep it running)
uv run streamlit run app/streamlit_app.py   # opens http://localhost:8501
```

The page is a client of the API: the API holds the key, the database and the worker. Log in with your email and password; a login lasts 30 minutes (`RAGOPS_ACCESS_TOKEN_MINUTES`). Viewers read and ask, editors also upload and delete, admins also manage users and groups (in the API: `/users` and `/groups`, documented at http://127.0.0.1:8000/docs). A document is visible to its uploader and the tenant's admins until it is shared (`PUT /documents/{id}/acl`) with users, groups (departments) or the whole tenant; answers come only from documents the asker may read. Documents ingested by the scripts belong to the operator, so admins see them. Both stay reachable from this computer only: they spend your Gemini quota.

In the sidebar, upload a PDF, Word (.docx) or Markdown (.md) file and press **Ingest**; the page waits up to a minute for the ingestion job. The document list shows each file's status, page (or section) and chunk counts, and a **Delete** button. A Word or Markdown file has no pages, so its citations name a section: the text from one heading to the next, numbered from 1. Ask questions in the chat box. Each answer shows its sentences with source marks such as `[S1]`, the cited file and page, a **Retrieved context** panel with the passages and their similarity scores, and a trace id for the logs. When the documents don't cover the question, the app says "I don't know" instead of guessing. A follow-up question ("and for part-time staff?") is rewritten with the conversation's earlier questions before the search; **New conversation** starts over.

The same use cases work from the command line: `scripts/ingest_folder.py` and `scripts/ask.py`.

### Evaluation corpus and golden set

The test corpus is 16 public-domain U.S. government PDFs (HR, Legal and Finance). The PDFs are not stored in git. [eval/corpus_manifest.csv](eval/corpus_manifest.csv) lists each file's source URL, license, page count and SHA-256 hash, so anyone can rebuild the same corpus:

```bash
uv run python scripts/fetch_corpus.py            # download into ~/RAGOps-corpus and verify every hash
uv run python scripts/verify_golden_evidence.py  # check every golden quote is on the page it cites
```

[eval/datasets/golden_v0.jsonl](eval/datasets/golden_v0.jsonl) is the seed golden set: 22 questions with reference answers and evidence (file, page and an exact quote), including questions the corpus cannot answer. Evidence is recorded per page, not per chunk, so the set stays valid when chunking changes.

[eval/datasets/golden_v1.jsonl](eval/datasets/golden_v1.jsonl) is the growing set. It holds every v0 item, and each item has a fixed `dev` or `test` split: tuning uses `dev`, and `test` is kept for end-of-phase decisions. `golden_v0` stays frozen as the Phase 1 baseline set. [golden_v2.jsonl](eval/datasets/golden_v2.jsonl) adds 26 more items (48 in all) on top of v1, each quote checked against its page; `golden_v1` stays frozen too, so existing runs stay comparable. New items are drafted by the model from indexed chunks and reviewed by a person:

```bash
uv run python scripts/draft_candidates.py   # one generation call per sampled chunk; resumable
uv run streamlit run app/review_app.py      # approve, edit or reject each draft
```

A draft is kept only if its quote is really in its chunk. Approved items are added to `golden_v1.jsonl` with the next free id and a split.

Scanned pages (Phase 6) are evaluated on copies of corpus PDFs whose cited pages are pictures with no text layer. The copies keep their file names, so the same golden items evaluate them:

```bash
uv run python -I scripts/make_scanned_subset.py   # copies into ~/RAGOps-corpus-scanned and eval/datasets/golden_scanned_v1.jsonl
```

Ingest the copies into a separate data folder with `RAGOPS_OCR_SCANNED_PAGES=true` (copy `data/embedding_cache.sqlite3` there first, so unchanged pages cost nothing) and compare with the originals on `golden_scanned_v1.jsonl`.

## License

None yet; the repo is private. PyMuPDF is AGPL-3.0, so if this repo goes public it will use an AGPL-compatible license.
