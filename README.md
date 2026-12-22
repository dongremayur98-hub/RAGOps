# RAGOps

**An enterprise RAG platform that grounds every answer in the documents you're allowed to see, with checked citations, measured quality and authorization enforced in the database.**

> **Status: the code of every phase is built; the measurement runs are under way.** Phases 0 and 1 are done and tagged (`phase-0`, `phase-1`): ingestion and answering work end to end, with a measured baseline (see [Results so far](#results-so-far)). The code for phases 2–8 is merged and tested in CI:
> - the evaluation harness and retrieval experiments
> - the FastAPI platform on PostgreSQL + pgvector
> - security and tenancy
> - multimodal ingestion and the agent
> - production hardening
>
> What remains is mostly measurement: each phase's acceptance runs and the human review and labelling steps. The deployment waits for a platform choice. RAGOps is not deployed.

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

## Results so far

These are development measurements on a small public corpus, not production benchmarks. Every run's configuration, dataset hash and environment are committed under [eval/runs/](eval/runs/).

**Phase 1 baseline** ([docs/baselines.md](docs/baselines.md)). The baseline used vector retrieval and one grounded answer call, over 16 public-domain U.S. government PDFs (1,661 chunks), on the 22-question `golden_v0` set:

| Hit@5 | MRR | Citation validity | Unanswerable abstained | Answerable answered | Context recall |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.833 | 0.607 | 1.0 | 4 / 4 | 18 / 18 | 0.833 |

**Retrieval strategies** ([docs/experiments.md](docs/experiments.md), [ADR-0029](docs/adr/0029-default-retrieval-hybrid-rrf.md)). Six strategies were compared on the `golden_v1` dev split (12 answerable questions), then once on the test split (6):

| Strategy | Dev Hit@5 | Dev MRR | Test Hit@5 | Test MRR |
|---|:---:|:---:|:---:|:---:|
| vector | 0.833 | 0.598 | 0.833 | 0.625 |
| bm25 | 0.833 | 0.715 | 1.000 | 0.694 |
| hybrid, relative-score fusion (alpha 0.5) | 0.917 | 0.765 | 0.833 | 0.767 |
| **hybrid, reciprocal rank fusion** (now the default) | **1.000** | 0.711 | **1.000** | 0.783 |

The table shows four of the six strategies. Alpha 0.3 and 0.7 are in the ADR. With this few questions, none of the Hit@5 gains is statistically significant under paired bootstrap 95% intervals. On dev, the MRR gains of RRF and alpha 0.7 are. RRF became the default because it was best or tied on Hit@5 on both splits and has no weight to tune. Hybrid search adds about 0.34 s per question.

**Not measured yet:**
- LLM-judged answer quality on `golden_v1`
- chunking, reranking and query-rewriting runs
- pgvector parity with Chroma
- agent versus single-pass answering
- the multimodal subsets and the live red-team run

## Roadmap

Each phase ends with working software, passing tests and measured results. There are no dates: a phase is done when its acceptance criteria pass.

| Phase | Goal | Status |
|---|---|---|
| 0. Foundation | uv project, config, CI, Gemini smoke test, architecture docs and ADRs, seed golden set | **Done**, tagged `phase-0` |
| 1. Basic RAG | Upload a PDF, ask a question, get an answer with page citations; baseline metrics | **Done**, tagged `phase-1`; baseline in [docs/baselines.md](docs/baselines.md) |
| 2. Evaluation harness | ~100-item golden set, LLM judges validated against human labels, experiment runner | Built; the judged baseline run and the human labels are next |
| 3. Retrieval engineering | Chunking, BM25 + hybrid fusion, reranking, query rewriting, each measured | Built; hybrid RRF chosen as the default ([ADR-0029](docs/adr/0029-default-retrieval-hybrid-rrf.md)); chunking, reranking and query-rewriting runs are next |
| 4. Platform | FastAPI, PostgreSQL + pgvector, background ingestion worker, document versioning | Built; the pgvector parity runs wait for a PostgreSQL server |
| 5. Security and tenancy | Auth, roles, document ACLs, Row-Level Security, audit, canary leak tests | Built; the `phase-5` tag waits for the live red-team run |
| 6. Multimodal | Scanned pages (OCR), tables, figures and charts | Built, off by default; the golden-subset runs are next |
| 7. Agentic RAG | LangGraph multi-step workflow for complex questions, adopted only if evaluation shows it helps | Built, off by default; the agent vs single-pass comparison is next |
| 8. Production | Docker image built in CI, tracing, caching, rate limits, deployment, release evaluation gate | Built, except the deployment, which waits for a platform choice |

<details>
<summary><b>Milestone detail</b></summary>

- **Phase 0:** scaffold, config, CI, docs, Gemini smoke test, and the seed golden set, reviewed by the owner on 2026-12-15.
- **Phase 1:**
  - M1.1–M1.3: ingestion
  - M1.4: retrieval and answering
  - M1.5: web UI
  - M1.6: retrieval and answer metrics
- **Phase 2:**
  - M2.1: dev/test splits, candidate drafting and a review page; the draft run has not run yet. `golden_v2` adds 26 hand-written items (48 in all).
  - M2.2: chunk-independent relevance and context metrics.
  - M2.3: answer judges.
  - M2.4: a blind labelling page and a judge-agreement report; the 40 human labels come after the judged baseline run.
  - M2.5: a resumable experiment runner from TOML configs, and a run comparison with bootstrap confidence intervals.
- **Phase 3:**
  - M3.1: an embedding cache, so no text is embedded twice; chunking experiments (256/512/1,024 tokens, section-aware Markdown) are ready to run.
  - M3.2: BM25 and hybrid fusion (relative-score and RRF), selectable by setting.
  - M3.3: optional Cohere reranking with a fallback to the fused order.
  - M3.4: follow-up rewriting in chat, optional query rewriting, multi-query and neighbour expansion.
  - M3.5: per-answer setup and timings in the UI, an experiment table, and experiments 1–4 on the dev and test splits, which made hybrid RRF the default.
- **Phase 4:** M4.1–M4.5.
- **Phase 5:**
  - M5.1: [threat model](docs/threat-model.md) and canary test harness
  - M5.2: logins and roles
  - M5.3: document permissions and Row-Level Security
  - M5.4: audit log, rate limits, secure deletion
  - M5.5: [red-team suite](docs/red-team.md) and RBAC golden items
- **Phase 6:**
  - M6.1: document assets and scanned pages read by Gemini vision
  - M6.2: tables as Markdown chunks with caption and header
  - M6.3: figures and charts described by Gemini vision, optionally shown to the answer model
  - M6.4: table, figure and scanned-page citations labelled and shown as thumbnails, plus ingestion cost per page
- **Phase 7:**
  - M7.1: a comparison and multi-hop golden subset (9 items), waiting for the owner's review and the single-pass run
  - M7.2: the agent graph and router
  - M7.3: a per-question budget of model calls, tokens, cost and time ([ADR-0027](docs/adr/0027-agent-budgets.md)), and one optional clarifying question with a text-free checkpoint ([ADR-0028](docs/adr/0028-agent-clarification-and-checkpoints.md))
  - M7.4: the evaluation runner records a question stopped by its budget as a failed item
- **Phase 8:**
  - M8.1: Dockerfile, `.dockerignore` and a CI smoke test ([ADR-0020](docs/adr/0020-docker-image.md))
  - M8.2: Langfuse Cloud export with an allowlist and masking, off unless keys are set ([ADR-0021](docs/adr/0021-langfuse-export-allowlist.md)), and thumbs up or down on answers, sent to Langfuse as a score ([ADR-0022](docs/adr/0022-answer-feedback.md))
  - M8.3: an exact-match answer cache and a per-tenant daily budget ([ADR-0023](docs/adr/0023-answer-cache-and-tenant-budget.md)), and shorter chat timeouts, an optional fallback model and a load test ([ADR-0024](docs/adr/0024-chat-timeouts-and-fallback-model.md))
  - M8.4 (platform-independent part): a CI-tested backup restore check, release image publishing and the [runbook](docs/runbook.md) ([ADR-0026](docs/adr/0026-portable-operations.md))
  - M8.4 (Fly.io part, written from the documentation and not yet deployed): `fly.toml`, a one-machine launcher for the API and the worker and the [deploy guide](docs/deploy-fly.md) ([ADR-0031](docs/adr/0031-fly-io-deployment.md))
  - M8.5: a manual release gate on committed run summaries and a release and [monitoring](docs/monitoring.md) checklist ([ADR-0025](docs/adr/0025-release-gate-on-summaries.md))

</details>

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

No license has been chosen yet, so all rights are reserved for now. PyMuPDF is AGPL-3.0, so the license will be AGPL-compatible.
