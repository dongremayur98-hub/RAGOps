# RAGOps architecture

A living overview of how RAGOps fits together. It describes the target design and marks what exists today. The reasons behind each major choice are in the [ADRs](adr/README.md).

> **Built so far (Phase 0):** the project scaffold, typed configuration (`src/ragops/config.py`), CI, and the evaluation data: a public corpus manifest, a seed golden set and their loaders (`src/ragops/evaluation/`). Everything else on this page is planned, and the phase that builds it is named.

## 1. What RAGOps does

Organizations upload documents (PDF, DOCX and Markdown). RAGOps parses, cleans, chunks, embeds and indexes them, keeping **provenance** (document, version, page or section). Users ask questions and get answers that:
- come only from documents they are **allowed to see**
- carry citations that are **checked automatically**
- **abstain** when the evidence is weak, instead of guessing

Four properties drive the design:
1. **Measurable:** every quality change is an experiment against a golden dataset.
2. **Secure:** authorization is enforced in the database *before* retrieval, never by the prompt.
3. **Honest:** citations are validated, and retrieved text is treated as untrusted data.
4. **Operable:** structured logs and traces, cost caps, retries, timeouts, health checks and CI.

## 2. System overview

### 2.1 Target architecture (Phase 5 onward)

```mermaid
flowchart LR
  subgraph Clients
    UI["Streamlit UI"]
    EXT["Other API clients"]
  end
  subgraph App["ragops package (modular monolith)"]
    API["FastAPI: auth, validation, rate limits"]
    SVC["RagService: ask / ingest / delete"]
    RET["Authorized retrieval: vector + keyword + fusion + rerank"]
    GEN["Generation + citation validation"]
    AG["LangGraph agent (complex questions only, P7)"]
    WRK["Ingestion worker process"]
    ING["Ingestion pipeline"]
    EVAL["Evaluation runner (offline)"]
  end
  subgraph Data
    PG[("PostgreSQL + pgvector: tenants, users, ACLs, documents, chunks, vectors, keyword index, jobs, audit, conversations")]
    FS[("File store: originals + extracted assets")]
  end
  subgraph External
    GEM["Gemini API: embeddings + generation"]
    RR["Reranker (API or local)"]
    LF["Langfuse Cloud (P8)"]
  end
  UI --> API
  EXT --> API
  API --> SVC
  SVC --> RET
  RET --> PG
  RET --> RR
  SVC --> GEN
  GEN --> GEM
  SVC --> AG
  AG --> RET
  AG --> GEN
  WRK --> ING
  ING --> FS
  ING --> GEM
  ING --> PG
  EVAL --> SVC
  SVC -.-> LF
```

It is a **modular monolith** ([ADR-0010](adr/0010-modular-monolith.md)): one package, `ragops`. In Phases 1–3 a Streamlit UI calls it directly. From Phase 4, an API process and an ingestion-worker process run the same code against one PostgreSQL database.

### 2.2 What Phase 1 builds

```mermaid
flowchart LR
  ST["Streamlit app"] --> RS["RagService"]
  RS --> ING["ingest_file()"]
  RS --> ASK["ask()"]
  ING --> VAL["validate"]
  VAL --> PDF["PyMuPDF: text per page"]
  PDF --> CLN["clean"]
  CLN --> CHK["LlamaIndex SentenceSplitter (per page)"]
  CHK --> EMB["google-genai: gemini-embedding-2, 768 dims"]
  EMB --> CHR[("Chroma PersistentClient")]
  ING --> REG[("Database: SQLite locally, PostgreSQL in production")]
  ING --> FILES[("data/files: originals")]
  ASK --> QE["embed query"]
  QE --> CHR
  CHR --> CTX["context builder + abstention gate"]
  CTX --> LLM["google-genai: Flash-Lite, structured JSON"]
  LLM --> CIT["citation validator"]
  CIT --> ST
```

## 3. Ingestion pipeline

Every stage is safe to retry: chunk ids are deterministic and writes are upserts.

| # | Stage | What happens | Phase |
|---|---|---|---|
| 1 | Upload | Receive the bytes; reject anything over `MAX_UPLOAD_MB` before reading it all | P1 |
| 2 | Validate | `.pdf` extension; `%PDF-` magic bytes; opens in PyMuPDF without a password (owner-password-only PDFs are readable and accepted); 1 to `MAX_PAGES` pages; compute sha256. No MIME check: browsers derive it from the extension | P1 (built) |
| 3 | Register and dedup | An existing sha256 returns the existing record; otherwise create a record (`uploaded`) and store the original. A UNIQUE constraint makes concurrent uploads safe. The original is kept as `data/files/<id>/original.pdf`; the user's filename is never used as a path | P1 (built) |
| 4 | Parse | Text per page with 1-based page numbers, plus the metadata title. A page that fails to read keeps its place with empty text and an error note. Pages with too little text are flagged `needs_ocr`; with `ocr_scanned_pages` on, the vision model transcribes them (M6.1, below) | P1 (built), P6 |
| 5 | Metadata | Title (the PDF's metadata title, else the filename without `.pdf`), page count, parser name and version. Section headings in P3; tenant and department in P4/P5 | P1 (built) |
| 6 | Clean | Unicode NFKC, control characters (including NUL) removed, whitespace collapsed inside lines, words split across lines rejoined (only between two lowercase letters, so `12-month` keeps its hyphen), at most one blank line in a row. Never silently drops a page. Repeated headers and footers removed in P3 | P1 (built) |
| 7 | Chunk | **Chunks never cross a page**, so page citations are exact. Start at 512 tokens with 64 overlap. Ids are `{doc_id}:{page}:{n}`. Document and page metadata is copied to every chunk by our own code: LlamaIndex's `SentenceSplitter.split_text` only cuts the text. Paragraph separator `\n\n`, matching cleaning | P1 (built), tuned in P3 |
| 8 | Embed | `title: {title} \| text: {chunk}`, **one `types.Content` per chunk**, 768 dimensions. Up to 100 chunks per request (55 with the defaults), **paced by tokens per minute** below the free-tier quota, retries on 408/429/5xx (5 attempts, 5 s doubling backoff). The **daily budget is checked before every request** (`CostCapExceededError`), each call is recorded in the usage ledger, and every response is checked: **one vector per chunk**, each of 768 values | P1 (built) |
| 9 | Store vectors | Delete the document's old chunks, upsert into the collection `chunks__{model}__{dim}__{chunker}`, then check the stored count equals the chunk count | P1 (Chroma, built), P4 (pgvector) |
| 10 | Mark ready | Record the title, chunk count, parser, chunker, model, dimensions and collection; set `ready`. Stage timings and the empty-page count are returned to the caller. On any error, even Ctrl-C, the document's chunks are removed and it is marked `failed` with the reason; uploading it again retries it | P1 (built) |
| 11 | Versions | Same bytes deduplicate. New content for the same document is a new version; the "current" pointer switches only when the new version is `ready` | P4 |
| 12 | Status tracking | `uploaded → parsing → chunking → embedding → indexing → ready`, or `failed(error)` from any stage. `failed → parsing` retries; any status can move to `deleting`. Each change is one conditional SQL `UPDATE`, so the check can't race. P4 adds a jobs table and a worker with retries | P1 (state machine built)/P4 |

**Deletion** (built in M1.4, soft delete and purge job in M4.3). `RagService.request_delete` sets `documents.deleted_at`, which hides the document from lists (and from pgvector retrieval) at once, and queues a `purge` job. The job marks every version `deleting`, deletes the chunks and the stored files, verifies that 0 chunks remain, then deletes the rows. Every step is safe to repeat; the repository refuses to delete rows unless they are `deleting`, so they can't disappear while chunks remain. `delete_document` (scripts, Streamlit) does both at once. From M5.4 the purge also replaces every stored answer that cited the document (and its citations' file names) before the rows go, and records an audit event.

**Jobs, workers and versions** (M4.3). An upload (`RagService.submit`) validates the file, registers the document, or a new version when a document id is given, keeps the original under `data/files/<version id>/`, and queues an `ingest` job in `ingestion_jobs`. A worker (`python -m ragops.worker`, PostgreSQL only; the local API runs one in a thread) claims the oldest due job: `FOR UPDATE SKIP LOCKED` on PostgreSQL, plus a conditional UPDATE on the attempt count on both databases, so two workers never start the same job. A claim carries a lease (`job_lease_seconds`); a job whose worker died is claimed again once the lease is old. Failures retry after `job_retry_seconds`, doubling each time, up to `job_max_attempts`. `RagService.ingest` (scripts, Streamlit, tests) submits and runs the job at once, with one attempt. A new version is ingested next to the current one (chunk ids `{version id}:{page}:{n}`). `mark_ready` switches `documents.current_version_id` in the same transaction, and the same job then removes the replaced version's chunks, file and row. Until then the old version keeps answering.

**The HTTP API** (M4.4, `src/ragops/api/`). FastAPI routes translate HTTP to `RagService` calls and back. Routes are plain `def`, run in a thread pool because the service blocks.
- Documents: `POST /documents` (multipart; `document_id` makes a new version; answers 202 with the job), `GET /documents`, `GET /documents/{id}`, `DELETE /documents/{id}` (202 with the purge job), `GET /documents/{id}/jobs`, `GET /documents/{id}/assets` (tables, figures and scanned pages of the ready version, M6.4).
- Assets: `GET /assets/{id}/image` (the PNG, `nosniff`; 404 alike for a missing asset and one whose document the caller may not read).
- Jobs and chat: `GET /jobs/{id}`, `POST /chat` (`question`, optional `conversation_id` and `document_ids`).
- Conversations: `GET /conversations`, `GET /conversations/{id}`.
- Feedback (M8.2, [ADR-0022](adr/0022-answer-feedback.md)): `POST /feedback {trace_id, rating: up|down}` rates the caller's own answer (table `answer_feedback`, one row per answer, no comments); another user's answer or an unknown trace id is a 404. With Langfuse on, it is also sent as the score `user_feedback`.
- Probes: `GET /health` (liveness) and `GET /ready` (the database answers and its schema is current).
- Uploads are copied to a temporary file in 1 MB pieces and refused past `max_upload_mb` (413).
- Every response carries `X-Request-ID`. A client's id is reused only if it looks like one.
- Errors have one shape, `{"error": {"code", "message", "request_id"}}`. Messages written for users pass through (400, 404, 429); an unexpected error says only that something went wrong (500), and its details go to the log under the request id.
- `RagService.chat` stores each question and answer, with citations, in one transaction (`db/conversations.py`). The conversation's earlier questions are the follow-up history. Every read takes the logged-in user's id.
- `python -m ragops.api` listens on `RAGOPS_API_HOST` (default 127.0.0.1, a test enforces the default) port 8000, until it is deployed behind TLS (M8.4). The Docker image (M8.1, [ADR-0020](adr/0020-docker-image.md)) sets 0.0.0.0, which is only the container's own interfaces: publish it with `-p 127.0.0.1:8000:8000`. With Chroma it runs the worker in a thread; with pgvector, run `python -m ragops.worker` next to it.
- `POST /chat` also returns the passages the answer was based on (`sources`: id, file, page, similarity, text, `kind`, `asset_id`; citations carry `asset_id` too) and how it was answered (`details`); `GET /usage/today` returns the day's estimated spend.

**The web page as an API client** (M4.5). `app/streamlit_app.py` calls the API through `ragops/api_client.py` (httpx) and nothing else: it needs only `RAGOPS_API_URL`, never the Gemini key or the database. An upload waits up to a minute for its job, then leaves it to the worker. The API keeps the conversation id, so follow-ups use the conversation's earlier questions. The formatting helpers in `presentation.py` read attributes only, so they format the API's response models and the service's dataclasses alike.

**Logins and roles** (M5.2, ADR-0013, `src/ragops/auth/`, `api/security.py`, `api/accounts.py`). `POST /auth/token` takes an email, password and tenant slug (OAuth2 password form) and returns a 30-minute HS256 token holding only the user and tenant ids. Every other route except `/health` and `/ready` depends on `ViewerAccess`, `EditorAccess` or `AdminAccess`: the dependency decodes the token, reads the user row (role, groups, active flag) and builds an `AccessContext`. A missing or refused token is a 401 with `WWW-Authenticate: Bearer`; a role too weak for the route is a 403. Roles: viewer (documents, chat, conversations), editor (+ upload and delete), admin (+ `/users` and `/groups`). Passwords are Argon2 hashes (pwdlib); failed logins all get the same message and take about the same time. Scripts and the worker act as the operator (`operator_access()`), a fixed user id in the default tenant.

**DOCX and Markdown** (M4.5, `ingestion/sections.py`). These files have no pages, so a heading starts a new **section**, numbered 1, 2, 3 in reading order (text before the first heading is section 1). A section is stored where a PDF stores its page number, so chunks never cross a section and citations say "section N" (the word depends only on the file's extension). DOCX: paragraphs and tables in document order (python-docx `iter_inner_content`), Title and Heading 1–6 styles start sections and are kept as Markdown headings, tables become one line per row. Markdown: ATX headings (`#` to `######`) outside code fences; the first level-1 heading is the title. Validation dispatches on the extension; a DOCX must be a zip archive that unpacks to at most 10 times the upload limit (a zip-bomb guard), and a Markdown file must be UTF-8. Originals keep their extension (`data/files/<version id>/original.docx`). Shortcut: citations show the section number, not the heading's words.

**Multimodal ingestion** (P6, [ADR-0016](adr/0016-multimodal-assets-and-vision-ocr.md), `ingestion/assets.py`, `db/assets.py`). What a PDF holds besides its text layer becomes **assets** (`document_assets`, migration 0007): a version's page images, tables and figures, each with its page, optional bounding box, extracted Markdown or description, and `produced_by`. Images are PNGs in the version's folder (`data/files/<version id>/assets/<asset id>.png`), so a purge removes them with the original; rows go with their version. Chunks carry `kind` (`text`, `ocr`, `table`, `figure`) and `asset_id`, and so do citations. Three layers stay apart: originals (never changed), assets (re-chunking reads them, never the model), embeddings (the cache). Every step is off by default until its golden subset shows a gain.
- **Scanned pages** (M6.1): with `ocr_scanned_pages` on, each page flagged `needs_ocr` is rendered at `page_image_dpi` and transcribed by `vision_model` (`GeminiProvider.read_image_json`: one call per page, its own daily cap `max_vision_calls_per_day`, the shared budget), at most `max_ocr_pages_per_document` per document (pages over it stay empty and are logged). The page image is kept as a `page_image` asset with its transcription, and the page's chunks are `ocr`. The version's parser is recorded as `pymupdf-2.2+ocr`; the collection name doesn't change. `scripts/reindex.py` re-chunks scanned pages from their stored transcriptions. The scanned golden subset is made by `scripts/make_scanned_subset.py` (cited pages pictured in copies with the same names, ingested into another data folder).
- **Tables** (M6.2, [ADR-0017](adr/0017-tables-as-assets-and-markdown-chunks.md)): with `extract_tables` on, `pdf_parser.find_tables` (PyMuPDF's table finder) gives each table's header, rows, bounding box and caption (the nearest caption-like line above it). Each becomes a `table` asset (our own Markdown, the caption as description, a picture) and table chunks numbered after the page's text chunks; a long table is split between rows with the caption and header repeated. The parser record gets `+tables` and the chunker id `-tables`, so table chunks have their own collection; `scripts/reindex.py --config eval/configs/tables.toml` builds it, storing each version's tables once. About half a second a page, no API calls. Detection runs in a child process (`python -I -m ragops.ingestion.pdf_parser tables`), because PyMuPDF's layout model can crash natively on some pages; a page that crashes is read again without the layout model, and skipped if it crashes again ([ADR-0018](adr/0018-figures-described-by-vision.md)).
- **Figures** (M6.3, [ADR-0018](adr/0018-figures-described-by-vision.md)): with `describe_figures` on, `pdf_parser.find_figures` finds pictures and vector drawings (PyMuPDF `get_image_info`, `cluster_drawings`) and leaves out decoration: anything under `min_figure_area_ratio` of its page or over 80% of it, anything mostly covered by words, pictures repeated on more than 3 pages, overlaps, and scanned pages. Each figure's crop is described by `vision_model` (one call each, a repeated picture once, at most `max_figures_per_document`, the vision daily cap) with every legible value and no guessing; it is kept as a `figure` asset, and an informative one (caption first) becomes figure chunks after the page's other chunks. `+figures` in the parser record, `-figures` in the chunker id. With `attach_figure_images` on, the answer call also sends the pictures of up to `max_attached_images` figure sources, after the prompt and labelled as data.
- **Showing assets** (M6.4): a citation of a table, figure or scanned page is labelled with its kind on the page ("S2: p15.pdf, page 29, table"), and up to 3 cited assets are shown as thumbnails, fetched from `GET /assets/{id}/image` once per browser session; they are our own PNG bytes, so the page still renders no model output as Markdown or HTML. `scripts/ingest_folder.py` prints each document's estimated paid-tier cost in all and per page (the usage ledger's change, so measure with nothing else running).

**Re-ingestion** (for example a new chunker) builds a *new* collection from the stored originals. Both are compared in an evaluation run before the old one is dropped.

## 4. Query pipeline

| # | Stage | Phase | Notes |
|---|---|---|---|
| 1 | Receive question | P1 | Plus conversation id and an optional document filter |
| 2 | Validate | P1 (built) | Non-empty, at most 2,000 characters, control characters stripped, whitespace collapsed; the budget and the daily LLM call cap are checked before each call (fail loudly) |
| 3 | Understand the query | P1 → P3 → P7 | P1 uses the current question only (history is shown but not used). P3 rewrites follow-ups into standalone questions. P7 routes simple vs complex |
| 4 | Transform (rewrite, multi-query, HyDE) | P3 | Adopted only if evaluation shows a gain worth the extra LLM call |
| 5 | Choose strategy | P3 (built: M3.2)/P7 | `RagService.retrieve` follows `retrieval_strategy`: `hybrid_rrf` (the default, [ADR-0029](adr/0029-default-retrieval-hybrid-rrf.md)), `vector`, `bm25` or `hybrid_relative`; M3.3 adds rerank; router to the agent in P7. Every strategy embeds the question, and every returned chunk carries its cosine similarity (keyword-only hits get theirs from Chroma by id), so the abstention gate and the shown score keep one meaning |
| 6 | Semantic search | P1 (built) | Query embedded as `task: search result \| query: …` (paced with document embedding); top-k (6) from Chroma with an optional document filter; similarity = 1 − cosine distance |
| 7 | Keyword search (BM25) | P3 (built: M3.2)/P4 | Catches exact codes, names and numbers that embeddings miss. `retrieval/keyword.py` wraps LlamaIndex `BM25Retriever` (stemmed, English stopwords). Token pattern `\w+` instead of the default `\w\w+`, so "Table 1-1" and "Form W-4" keep their identifying parts. The document filter is applied before the index is built (strict; `BM25Retriever`'s own filters only zero scores). Zero-score chunks are dropped. The index is rebuilt per question (~0.1 s for 673 chunks), a measured shortcut until P4 |
| 8 | Hybrid fusion | P3 (built: M3.2) | `retrieval/fusion.py`: Reciprocal Rank Fusion, Σ 1/(k + rank) with ranks from 1 and k = `rrf_k` (60), or relative-score fusion (min-max scaled, `fusion_alpha` × vector + (1 − alpha) × BM25). Each search returns `fusion_candidates` (30); ties keep first-seen order, vector list first |
| 9 | Authorization filters | P1/P5 | P1: optional document filter. P5: a **required `AccessContext`** becomes SQL WHERE plus Row-Level Security inside each search, plus a post-filter assertion |
| 10 | Rerank | P3 | Top 30 → top 6. If the reranker fails, skip it and flag the answer |
| 11 | Select context | P1 (built)/P3 | Dedupe by text, keep the ranking order, fit a ~6k-token budget. **Abstention gate:** if the best similarity is below `min_similarity_to_answer` (calibrated on golden_v0 in M1.4, recalibrated in P2), skip the LLM call |
| 12 | Build the prompt | P1 (built) | Rules as the system instruction (static, so implicit caching can reuse them), then numbered `<source id="S1" file="…" page="…">` blocks of untrusted data with `&`, `<`, `>` and `"` escaped so a document can't close its block, then the question. `PROMPT_VERSION` is recorded in every trace |
| 13 | Generate | P1 (built) | Structured output `{answer_found, sentences: [{text, source_ids}]}` via `response_schema`; explicit thinking level (minimal), output limit, timeout and retries; tokens (thinking counted as output) and estimated cost go to the usage ledger. Unparseable output (for example cut at `MAX_TOKENS`) is an error, not an empty answer |
| 14 | Validate citations | P1 (built)/P2 | Deterministic: cited ids ⊆ provided ids, and every sentence is cited. Invalid ids are removed and the answer flagged; a sentence left without a source is dropped; if none is left, the system abstains. P2 adds a judge check that each source supports its sentence |
| 15 | Return the answer | P1 (built), P4 (through the API) | `app/streamlit_app.py` renders every model and document string with `st.text` (no Markdown, no HTML), with sources (file, page or section), a retrieved-context inspector (similarity, page, text) and the trace id. Since M4.5 it gets all of it from `POST /chat`. Formatting lives in `presentation.py`, so it is tested without Streamlit |

```mermaid
sequenceDiagram
  participant U as User
  participant API as FastAPI (P4+)
  participant S as RagService
  participant R as Retrieval
  participant DB as Postgres + pgvector
  participant G as Gemini
  U->>API: question + token
  API->>API: authenticate, rate-limit, validate
  API->>S: ask(question, AccessContext)
  S->>G: embed query
  S->>R: search(query, query_vector, AccessContext)
  R->>DB: vector top-k WHERE allowed (RLS on)
  R->>DB: keyword top-k WHERE allowed (RLS on)
  R->>R: RRF fusion, rerank, token budget
  S->>G: generate from numbered untrusted sources
  G-->>S: JSON answer with source ids
  S->>S: validate citations, record cost and trace
  S-->>API: answer, citations, trace_id
  API-->>U: response
```

**The agent for complex questions** (P7, [ADR-0019](adr/0019-agent-for-complex-questions.md), `src/ragops/agents/`). With `agent_mode` `auto`, `agents/router.py` (a free keyword check) sends comparison and multi-part questions to a LangGraph graph; `always` sends every question; `off` (the default) none. The graph, built per question from injected parts: *decompose* (one JSON call, at most `agent_max_sub_questions`) → *retrieve* (each pending sub-question through the service's retrieval bound to the caller's resolved scope, at most `agent_max_tool_calls` searches) → *grade* (no call when the best passage is under `min_similarity_to_answer`; otherwise one call per sub-question that also sees the facts already found and may suggest the next query, which is how a second hop names what the first found) → *rewrite* and retrieve again (at most `agent_max_rewrites` rounds) → *synthesize* (the single-pass answer step on the results merged by taking turns) → *validate* (every citation is a chunk the agent's searches returned; uncited answered sub-questions are counted). The answer carries the whole agent's usage; traces record `route`.

## 5. Components and boundaries

| Component | Owns | Libraries | Must never |
|---|---|---|---|
| UI (Streamlit) | Presentation and session state | streamlit; httpx from P4 | Contain business logic, or call the database or an SDK directly |
| API (P4) | HTTP, authentication, request validation, rate limits, error mapping | fastapi, pydantic | Contain retrieval logic |
| `RagService` | Use cases: ingest, list, delete, ask; wiring | plain Python | Import streamlit or fastapi |
| Ingestion | Parse, clean, chunk, embed, store | PyMuPDF, LlamaIndex node parsers, google-genai | Let LlamaIndex objects escape `chunking.py` |
| Retrieval | Search, fusion, rerank, filters | chromadb / SQL, LlamaIndex `BM25Retriever`, cohere | Return chunks without an `AccessContext` (from P5) |
| Generation | Prompts, LLM call, citations, abstention | google-genai | Trust retrieved text as instructions |
| Evaluation | Datasets, metrics, judges, experiment runs | own code; optional ragas | Be imported by the app at runtime |
| Agents (P7) | A LangGraph graph whose nodes call service functions | langgraph | Touch the database directly |
| Observability | JSON logs, traces, cost ledger | stdlib `logging`; Langfuse (P8) | Log document text or secrets |

**Framework boundary** ([ADR-0001](adr/0001-llamaindex-as-component-library.md)). LlamaIndex objects stay inside `ingestion/chunking.py` and `retrieval/keyword.py`. Chunking uses only `SentenceSplitter.split_text` (string in, strings out), so no LlamaIndex object exists outside one call. Everything else passes RAGOps' own `Chunk` and `RetrievedChunk` dataclasses. Plain Python is used for fusion, context and prompt building, citation validation, metrics, the status state machine and cost accounting. LangGraph is used only for multi-step agent workflows ([ADR-0002](adr/0002-langgraph-only-in-phase-7.md)).

**Configuration** (built). One `Settings` class in `src/ragops/config.py` reads `RAGOPS_*` environment variables and `.env`. It holds model codes, embedding dimensions, chunking, input limits, cost caps, prices and paths, and rejects invalid values at startup. Every setting is documented in `.env.example`.

**Evaluation data** (built). The documents the system is tested on, and the questions with known answers:
- `eval/corpus_manifest.csv` lists the public PDFs (source URL, license, page count, SHA-256). The PDFs themselves live outside git; `scripts/fetch_corpus.py` downloads them and verifies every hash.
- `eval/datasets/golden_v0.jsonl` holds the golden items. Each has a question, a reference answer, a type (factoid, table, multi-page, unanswerable and so on) and evidence as file + page + exact quote. Relevance is defined by page, not by chunk, so the set stays valid when chunking changes. `scripts/verify_golden_evidence.py` checks every quote against its page.
- Query side (M3.4, `retrieval/query_transform.py`, prompt version `query-v1`): with earlier questions (`history`), a follow-up is first rewritten into a standalone question (one LLM call; the answer is written for the standalone question). `query_transform = "rewrite"` searches a model-written search query; `"multi_query"` searches the question plus `multi_query_count` phrasings (one query embedding each) and fuses the rankings with RRF. In every case chunks are scored by cosine similarity to the (standalone) question, so the abstention gate keeps its meaning, and an empty or overlong rewrite falls back to the question. Context expansion (`retrieval/context.py`, `context_expansion = "neighbors"`) runs after retrieval, in `ask_with_details`: each chunk sent to the model gets the chunks before and after it on its page, without repeating any text, so retrieval metrics see plain chunks and the context metrics measure the expansion.
- Reranking (M3.3, `retrieval/rerank.py`): with `reranker = "cohere"`, `RagService.retrieve` finds `rerank_candidates` chunks with the configured strategy, `CohereReranker` (httpx, Cohere's `/v2/rerank`, the only module that talks to Cohere) orders them, and the best `retrieval_top_k` are kept. Only the order changes; every chunk keeps its cosine similarity for the abstention gate. Any failure raises `RerankError`, and retrieval keeps the fused order and records `rerank_skipped` instead of `rerank` in the stage timings and the trace. A local cross-encoder would need PyTorch, which this machine's constraints rule out.
- Chunking setups (M3.1): `chunker = "sentence"` splits each page's plain text by sentences; `chunker = "markdown"` reads each page as Markdown (`pdf_parser.parse_pdf_markdown`, pymupdf4llm, OCR off) and splits at headings with LlamaIndex's `MarkdownNodeParser` before splitting long sections by sentences. Both stay page-bounded. The chunker id (`markdown-512-64`) is part of the collection name, so `scripts/reindex.py` builds each experiment's collection from the stored originals without touching the database or the default index.
- `evaluation/relevance.py` (M2.2) decides whether a retrieved chunk is evidence, without chunk ids (blueprint §8.3): same file, same page, and at least half of the evidence quote's distinct normalized words. Hit rate, MRR and recall (now over evidence items, not pages) use it in `eval_retrieval.py`; context precision and recall use it on the chunks actually sent to the model in `eval_answers.py`. So a 1,024-token chunk from the right page only counts if it holds the evidence, which keeps chunking experiments comparable.
- `evaluation/answer_judges.py` (M2.3) grades an answered question with the judge model (`GeminiProvider.judge_json`: `judge_model`, its own thinking level, output limit and daily call cap; the daily budget is shared). One call sees the sources and returns the answer's claims and whether each is supported (faithfulness) and whether each cited source supports its sentence (citation accuracy); a second call sees only the question, the reference answer and the answer, and returns correctness and a 1–5 relevance. `numbers_match` checks deterministically that the reference's numbers appear in the answer. Abstentions aren't judged, and a reply that doesn't fit the question (missing or invented pair ids, no claims, relevance outside 1–5) raises instead of being scored. No judge metric is trusted until M2.4 measures its agreement with human labels ([ADR-0008](adr/0008-own-evaluation-metrics.md)).
- `evaluation/runner.py` (M2.5) runs one experiment from a TOML config (`eval/configs/`, ADR-0011): the settings overrides are validated against `Settings` before any call, `RagService.ask_with_details` gives the answer, every retrieved chunk and the stage timings from one query embedding, and each item's row is appended to `items.jsonl` as soon as it is done. A `UsageLimitError` (cost cap, call cap, daily quota) or an unavailable provider (a 5xx or network error that survived the SDK's retries) stops the run with `"complete": false` and `stopped_by` naming the item and stage (`retrieve`, `answer` or `judge`); `--resume` skips finished items, and refuses if the config hash changed. A judged run also saves each answer in `answers.jsonl` (`evaluation/answer_store.py`, git-ignored like `items.jsonl`, keyed by item id and question hash), so a resume after a failed judge call does not pay for the answer again. Judge verdicts are cached (`evaluation/judge_cache.py`) by judge model, prompt version, question, reference, answer and sources. `evaluation/compare.py` pairs two runs by item id and reports each metric's mean difference with a paired bootstrap 95% interval (1,000 resamples, fixed seed), warns when the dataset, split or indexed documents differ, and gates on a Hit@5 drop of more than 3 points.
- `evaluation/labeling.py` (M2.4) validates the judges against people (blueprint §8.5). `app/label_app.py` shows one judged answer at a time (question, reference, answer sentences with their citations, and the sources the model saw, all as plain text) without the judge's verdict, and appends a `HumanLabel` (item id, answer hash, labeler, four verdicts, no text) to `eval/labels/judge_labels.jsonl`. `scripts/judge_agreement.py` turns each judgement into the same four decisions (faithful = faithfulness 1.0, citations supported = citation accuracy 1.0, correctness, relevant = relevance 4 or 5) and reports accuracy and Cohen's kappa per metric. A metric is trusted only with at least 40 labels and accuracy >= 0.8 or kappa >= 0.6; kappa exposes a judge that always says yes.
- `eval/datasets/golden_v1.jsonl` (M2.1) holds every v0 item plus new ones, each with a `dev` or `test` split that `assign_splits` sets once and never changes. `evaluation/candidates.py` and `scripts/draft_candidates.py` draft new items from sampled indexed chunks with the generation model, keeping a draft only if its quote is in its chunk. `app/review_app.py` is the review page: an approved draft is added with the next free id and a split. `eval/datasets/golden_v2.jsonl` holds every v1 item unchanged (same ids and splits) plus 26 hand-written ones (21 answerable, 5 unanswerable; `reviewed: false` until the owner reads them), so `golden_v1` stays frozen and its runs stay comparable. Experiment configs will be TOML ([ADR-0011](adr/0011-evaluation-configs-in-toml.md)).
- `eval/datasets/golden_multihop_v1.jsonl` (M7.1) holds comparison and multi-hop questions (types `comparison` and `multi-hop`, each with at least 2 evidence quotes; a multi-hop item's first fact says where to look for the second). `eval/configs/multihop-single-pass.toml` measures the single-pass pipeline on it before the agent is built.
- `src/ragops/evaluation/corpus.py` and `golden.py` load and validate both files with pydantic. For example, an unanswerable item must have no evidence, and a multi-page item needs at least two pages.

**Wiring.** Dependencies are constructor arguments:
- `RagService(settings, embed_documents, embed_query, generate_json, vector_index, registry, file_store, usage_ledger)`, keyword-only. M1.3 built it with `ingest`; M1.4 adds `embed_query`, `generate_json`, `ask`, `list` and `delete`
- `build_service(settings)` creates the real implementations; tests pass fakes
- no DI framework, and no abstract base class until a second implementation exists (Chroma vs pgvector in P4)

## 6. Data

### 6.1 Local storage: the database + Chroma ([ADR-0003](adr/0003-vector-store-chroma-then-pgvector.md), [ADR-0012](adr/0012-sqlalchemy-schema-on-sqlite-or-postgres.md))

- **The database** (`src/ragops/db/`, built in M4.1): SQLAlchemy 2.1 models in `tables.py`, changed only by Alembic migrations. With `RAGOPS_DATABASE_URL` unset it is a SQLite file, `data/ragops.sqlite3`, migrated on start; a PostgreSQL URL is migrated by hand (`uv run alembic upgrade head`) and the app refuses an old schema. It is the source of truth for which documents exist and their state. `DocumentRepository` (`db/documents.py`) keeps the Phase 1 registry's methods and rules: one document per tenant and file (UNIQUE `tenant_id`, `sha256` on `document_versions`), status changes only along allowed paths, checked and changed in one UPDATE, and rows removed only once marked `deleting`. The ingestion state (`status`, `error_message`, chunk count, parser, chunker, embedding model and collection) lives on the version row; `mark_ready` also sets `documents.current_version_id` in the same transaction. The first version's id is the document's id. Phase 1's `data/registry.sqlite3` is copied in once, on the first start with an empty database, and left in place.
- **Chroma collection** `chunks__{model}__{dim}__{chunker}` (cosine space, telemetry off, no Chroma embedding function): a **rebuildable index**, never the source of truth. Each record holds the id `{doc_id}:{page}:{n}`, the embedding, the text and flat metadata (`document_id`, `filename`, `title`, `page_number`, `chunk_index`, and from P6 `kind` and `asset_id`, stored as "" when there is none). The parser version lives in the database; a content hash arrives with the embedding cache (P3).
- **SQLite usage ledger** (`data/usage.sqlite3`, table `api_calls`): every Gemini call with its kind, model, tokens and estimated paid-tier cost, per UTC day. The daily budget and call caps are checked against it, so they survive restarts.
- **SQLite embedding cache** (`data/embedding_cache.sqlite3`, table `embeddings`, built in M3.1): every vector Gemini returned, keyed by model, dimensions and the SHA-256 of the exact text sent (its document or query prefix included, so a chunk and a question never share a vector). Only the hash is stored, never the text. `GeminiProvider` looks texts up before batching, sends only the missing ones (each distinct text once) and stores each batch as soon as it arrives, so a document that fails part-way (the daily quota) pays only for its missing batches on retry, and evaluation runs pay for each question once. Cache hits make no API call and no ledger entry.
- **Files:** originals under `data/files/<doc_id>/`. The whole `data/` folder is ignored by git.

### 6.2 Phase 4 onward: PostgreSQL + pgvector, one system of record

```mermaid
erDiagram
  TENANTS ||--o{ USERS : has
  TENANTS ||--o{ GROUPS : has
  USERS ||--o{ USER_GROUPS : member_of
  GROUPS ||--o{ USER_GROUPS : includes
  TENANTS ||--o{ DOCUMENTS : owns
  DOCUMENTS ||--o{ DOCUMENT_VERSIONS : has
  DOCUMENTS ||--o{ DOCUMENT_ACL : grants
  DOCUMENT_VERSIONS ||--o{ CHUNKS : split_into
  DOCUMENT_VERSIONS ||--o{ DOCUMENT_ASSETS : contains
  DOCUMENT_VERSIONS ||--o{ INGESTION_JOBS : processed_by
  USERS ||--o{ CONVERSATIONS : starts
  CONVERSATIONS ||--o{ MESSAGES : contains
  MESSAGES ||--o{ MESSAGE_CITATIONS : cites
  CHUNKS ||--o{ MESSAGE_CITATIONS : cited_in
  TENANTS ||--o{ AUDIT_EVENTS : records
```

Key points. Migration `0001` (M4.1) creates `tenants`, `documents`, `document_versions`, `ingestion_jobs`, `conversations`, `messages` and `message_citations`; `0002` (M4.2) creates `chunks` on PostgreSQL only; users, groups, ACLs and audit events arrive in Phase 5.
- **Chunk stores** (M4.2): the service, pipeline and scripts depend on the `ChunkIndex` Protocol (`storage/chunk_index.py`), and `vector_store` picks the implementation: `chroma` (`storage/vector_index.py`, BM25 for keywords) or `pgvector` (`storage/pg_vector_index.py`). On pgvector every search joins `documents`, so only chunks of a document's current version, and none of a deleted document, are found; Phase 5 adds the access filter to the same join. Keyword search there is PostgreSQL full-text search (`to_tsvector('english')`, the question's words joined with OR, `ts_rank` normalized by length), not BM25. Filtered HNSW searches run with `hnsw.iterative_scan = strict_order`, so they still return k results in exact order.
- **Moving to PostgreSQL:** `alembic upgrade head`, then `scripts/copy_database.py` (every row from `data/ragops.sqlite3`, ids and times kept), then `scripts/reindex.py --config eval/configs/pgvector-parity.toml` (chunks rebuilt from the stored originals, vectors from the embedding cache; its dry run counts any text the cache lacks, which would be embedded and cost quota) or, when the cache lacks vectors Chroma holds, `scripts/copy_chroma_vectors.py --config eval/configs/pgvector-parity.toml` (the vectors Chroma stores, copied unchanged; no embedding calls). `pgvector-parity` and `pgvector-keyword` are compared with `baseline-vector` and `bm25`; switch only within ±2 Hit@5 points.
- **`tenant_id` on every table from day one**, with a single default tenant (`00000000-0000-4000-8000-000000000001`) until Phase 5.
- **`chunks`** (built in M4.2) holds the collection name (model, dimensions, chunker; part of the primary key with the chunk id), document and version ids, file name, title, page, position, text, `embedding vector(768)` with an HNSW cosine index (m 16, ef_construction 64), and a generated `tsvector` with a GIN index for keyword search.
- **`document_versions`** carries UNIQUE(`tenant_id`, `sha256`) for deduplication, plus parser, chunker and embedding versions.
- **`document_acl`** grants read, write or admin to a user, group or tenant (Phase 5).
- **`ingestion_jobs`** is the worker's queue, claimed with `FOR UPDATE SKIP LOCKED`.
- **`document_assets`** (migration 0007, P6): page images, tables and figures of a version, with page, bounding box, extracted Markdown, description, SHA-256 and `produced_by`; rows go with their version (ON DELETE CASCADE). `chunks` gains `kind` and `asset_id`, `message_citations` gains `asset_id`.
- **`audit_events`** (migration 0006, M5.4) is insert-only: triggers refuse UPDATE and DELETE, and the app's PostgreSQL role is refused them too. **`usage_ledger`** records calls, tokens and cost per day, tenant and model.

**Migrating from Chroma** means re-ingesting from the stored originals into pgvector, then running the same evaluation on both and switching only within tolerance (±2 Hit Rate@5 points).

## 7. Security model

The threat model is [docs/threat-model.md](threat-model.md) (M5.1): assets, attackers, trust boundaries, and every STRIDE threat with its mitigation, milestone and test. The principles hold from Phase 1:

- **Containment over filtering.** Prompt filters cannot fully stop prompt injection, so RAGOps limits what an injection can do: basic RAG has no tools or side effects, and access is decided before retrieval.
- **Authorization before retrieval** (M5.3, ADR-0014). Every use case takes the caller's `AccessContext` first (a `TypeError` without it). Retrieval resolves it into a `SearchScope` (the caller's tenant and the ready documents they may read: owned, granted to them, their groups or their tenant, or every document for an admin), chosen in SQL in `db/documents.py::_allowed`. Every `ChunkIndex` search requires that scope, and a post-filter fails the request on any chunk outside it. Underneath, **Row-Level Security** (migration 0005, enabled and forced on every table with `tenant_id`) shows each transaction only the rows of `app.tenant_id`, which `db/tenancy.py` sets per transaction from the caller or the worker's job. The app's database role (`python -m ragops.db.app_role`) owns no tables and has no `BYPASSRLS`; migrations run as the owner. A stored answer citing a document the caller can no longer read is hidden. Sharing: `GET`/`PUT /documents/{id}/acl`.
- **Tenant isolation:** a shared schema with `tenant_id` plus Row-Level Security, not a schema or database per tenant.
- **Audit and abuse limits** (M5.4, ADR-0015). Uploads, delete requests, purges, sharing changes, every question (documents retrieved and cited), refused document access, logins and user or group changes each write an insert-only `audit_events` row (`db/audit.py`) with ids only and the API request's id; admins read it at `GET /audit`. Chat (per user and per tenant), uploads (per user) and logins (per account) are rate-limited by token buckets in the API process (`rate_limit.py`), answered with 429 and `Retry-After`.
- **Untrusted text.** Retrieved text is wrapped in numbered `<source>` blocks marked as data. Answers are rendered as plain text, which blocks exfiltration through markdown images and links.
- **Secrets.** Keys are `SecretStr` (built), `.env` is ignored by git (built), and keys and document text are never logged.
- **Free-tier data rule.** On Gemini's free tier Google uses the content sent, so only public documents are uploaded until billing is enabled.
- **Proof, not assumption.** A canary suite (`tests/security/`, M5.1) plants unique strings in documents and questions and checks every path for leaks: logs, traces and error bodies (built), then vector, keyword, fusion, rerank, context expansion, citations, stored chats, lists and jobs across tenants and departments (built, M5.3, `test_access_canaries.py`), with Row-Level Security proven by raw SQL as the app's role in CI (`test_row_level_security.py`), and reads after a delete (built: hidden on read, M5.3; redacted at rest by the purge, M5.4). The red-team suite (M5.5, `evaluation/red_team.py`, results in [red-team.md](red-team.md)) attacks access control and injection containment with a fully compromised fake model on every commit, and against Gemini by hand; RBAC golden items (`evaluation/rbac.py`) ask every department's questions as every department.

## 8. Reliability and observability

- **Timeouts and retries** on every external call: retries only on 429/5xx, with exponential backoff and jitter, at most 3–5 attempts, always set explicitly (the Gemini SDK does not retry by default).
- **Idempotency:** deterministic chunk ids and upserts make every ingestion stage safe to retry.
- **Graceful degradation:** reranker down → skip and flag; LLM down → return the retrieved sources with "generation unavailable".
- **Budgets:** per-question token and cost limits, daily caps, and per-run agent budgets (P7).
- **Health checks** (P4): `/health/live` and `/health/ready`. Probes never call Gemini.
- **Logs and traces** ([ADR-0009](adr/0009-observability-jsonl-then-langfuse.md)): JSON logs with a `trace_id` (built in M1.4, `logging_setup.py`), and one JSONL trace record per question in `data/traces/<UTC date>.jsonl`: chunk ids and similarities, abstain reason, cited chunks, citation problems, prompt version, models, tokens, cost and stage timings. The question is stored only as a SHA-256 hash and a length, and no document text is stored. Langfuse Cloud export (M8.2, [ADR-0021](adr/0021-langfuse-export-allowlist.md)): after each record is written, `TraceWriter` hands it to `observability/langfuse_export.py`, which sends an allowlisted subset (no text) as a trace, a generation with cost, and `latency_seconds` and `answer_found` scores; it is off unless both Langfuse keys are set, and an export error never fails an answer.
- **Answer cache and tenant budget** (M8.3, [ADR-0023](adr/0023-answer-cache-and-tenant-budget.md)): `answer_cache.py` serves an exact repeat of a first-turn question from memory (key: tenant, readable documents with their version ids, the cleaned question, an answer-changing settings fingerprint); off unless `answer_cache_entries` > 0. The usage ledger records the tenant of every call, and `tenant_daily_budget_usd` caps one tenant's spend.
- **Timeouts, retries and fallback** (M8.3 part 2, [ADR-0024](adr/0024-chat-timeouts-and-fallback-model.md)): the Gemini client keeps patient limits (60 s, 5 attempts) for ingestion, judges and vision; chat calls (answer, rewrites, agent, query embedding) override them per request with `interactive_timeout_seconds` and `interactive_max_attempts`. `generation_fallback_model` (unset = none) answers once when the main model fails with a server error, a timeout or a 429; never for judges or vision.
- **Release gate** (M8.5, [ADR-0025](adr/0025-release-gate-on-summaries.md)): `evaluation/release_gate.py` and `scripts/release_gate.py` compare two committed `summary.json` files (complete, comparable, Hit@5, citation validity, abstention; latency and cost warn); the manual workflow `.github/workflows/release-gate.yml` runs it with no secrets. Checklists: [monitoring.md](monitoring.md).
- **Operations** (M8.4 part 1, [ADR-0026](adr/0026-portable-operations.md)): `db/restore_check.py` and `scripts/restore_check.py` dump a PostgreSQL database, restore it into a throwaway database and compare rows, schema revision, pgvector and row-level security (tested in CI); `image.yml` publishes release-tag images to ghcr.io after `scripts/docker_smoke.sh`; [runbook.md](runbook.md) holds setup, backup, restore and incident steps.
- **Caching only when measured:** an embedding cache in P3, an exact-match answer cache in P8 keyed by tenant, ACL set, question, index version and config.

## 9. Repository layout

Built today:

```
RAGOps/
├── .github/workflows/ci.yml   # lint, format check, offline tests
├── docs/                      # this file and the ADRs
├── eval/
│   ├── corpus_manifest.csv    # public test documents: source, license, hash
│   └── datasets/golden_v0.jsonl
├── scripts/
│   ├── fetch_corpus.py        # download the corpus and verify hashes
│   └── verify_golden_evidence.py
├── src/ragops/
│   ├── __init__.py
│   ├── config.py              # Settings
│   └── evaluation/            # corpus manifest and golden set loaders
├── tests/
│   ├── test_config.py
│   └── test_evaluation_data.py
├── .env.example               # every setting, documented
├── pyproject.toml             # dependencies, ruff and pytest config
└── uv.lock                    # exact versions of every package
```

Each phase adds only what it builds. Planned modules:
- **P1:** `models.py`, `logging_setup.py`, `service.py`, plus the packages `ingestion/` (validation, pdf_parser, cleaning, chunking, pipeline), `providers/gemini.py`, `storage/` (document_registry, replaced by `db/documents.py` in M4.1; file_store, vector_index), `retrieval/semantic.py`, `generation/` (prompts, answer, citations) and `evaluation/` (retrieval_metrics, runs). Also `app/streamlit_app.py` and `scripts/` (ingest_folder, ask, eval_retrieval, eval_answers).
- **P2:** evaluation judges, runner, compare and labeling; `eval/configs/` and `eval/runs/`.
- **P3:** `retrieval/` keyword and fusion (built in M3.2), rerank, query_transform and context; `storage/embedding_cache.py` (built in M3.1).
- **P4 (built):** `db/` with Alembic `migrations/` (M4.1: `tables.py`, `engine.py`, `documents.py`; M4.2: `copy.py`), `storage/chunk_index.py` and `storage/pg_vector_index.py` (M4.2), `db/jobs.py` and `worker.py` (M4.3), `api/` and `db/conversations.py` (M4.4), `api_client.py` and `ingestion/sections.py` (M4.5).
- **P5:** `auth/` (passwords, tokens, access_context, permissions), `audit.py`, `tests/security/`.
- **P6:** `ingestion/assets.py` (M6.1 scanned pages, M6.2 tables, M6.3 figures; M6.4 `list_assets` and `asset_image` in `service.py`, the asset routes, thumbnails), `pdf_parser.find_tables`, `pdf_parser.find_figures`, `chunking.table_chunks` and `chunking.figure_chunks`, `db/assets.py` and migration 0007, `providers/gemini.py` `read_image_json`, `scripts/make_scanned_subset.py`.
- **P7:** `agents/` (M7.2: `state.py`, `nodes.py`, `graph.py`, `router.py`; `budget.py` (M7.3, [ADR-0027](adr/0027-agent-budgets.md)), `checkpoint.py` (savers and the strict serializer, [ADR-0028](adr/0028-agent-clarification-and-checkpoints.md))).
- **P8:** `observability/` (tracing, costs), caching, rate limits, `Dockerfile`, `docs/runbook.md`.
