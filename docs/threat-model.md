# RAGOps threat model

Written in M5.1, before the authentication and access-control code, so that code is built to
meet it. Each threat names the mitigation that answers it, the milestone that builds that
mitigation, and the test that proves it. Update this file whenever a component, a trust
boundary or a mitigation changes.

Method: STRIDE (Spoofing, Tampering, Repudiation, Information disclosure, Denial of service,
Elevation of privilege) over each component and boundary.

## 1. What we protect

| Asset | Where it lives | Why it matters |
|---|---|---|
| Document text | Stored originals (`data/files/`), chunks (Chroma or the PostgreSQL `chunks` table), answers that quote it (`messages`) | The tenant's confidential content. Leaking one tenant's text to another is the worst failure. |
| Vectors | Chroma, `chunks.embedding`, `embedding_cache.sqlite3` | Embeddings can be partly inverted back into text, so they are treated like the text. |
| Questions and answers | `messages`, the browser | May hold personal data. |
| Who may read what | `users`, `groups`, `user_groups`, `document_acl` (M5.2–M5.3) | Tampering with these widens access. |
| Secrets | `.env`: Gemini and Cohere keys, the JWT signing secret, database passwords | Spend the owner's money, forge logins, or read the database. |
| The audit trail | `audit_events` (M5.4) | Proves who did what. It is useless if it can be edited. |
| The budget | Gemini quota and paid spend | Cost runaway is a denial of service against the owner. |

## 2. Who might attack

- **Anonymous network user.** Reaches nothing today: the API and the page listen on 127.0.0.1 only. In production (P8) they reach the API through TLS.
- **Authenticated user of another tenant.** Wants tenant A's documents.
- **Authenticated user of the same tenant without access.** A viewer in HR wants Legal's documents, or another user's conversations.
- **Malicious document author.** Uploads a document whose text tries to instruct the model (indirect prompt injection), or a file built to crash or exhaust the parser.
- **Malicious question.** Prompt injection, very long input, or a flood of requests.
- **Third parties.** Google (Gemini) and Cohere see the text sent to them. On the free tier, Google may use it.
- **Operator mistakes.** A missing filter in new code, a secret in git, an over-privileged database role.

## 3. Components and trust boundaries

```
browser ──(1)── Streamlit page ──(2)── FastAPI ──(3)── PostgreSQL / SQLite + Chroma
                                          │  └──(4)── data/files (originals)
                                          ├──(5)── Gemini, Cohere (third parties)
                                  worker ─┘ (same boundaries as the API)
```

1. **Browser → page.** Untrusted input: uploads and questions. Model output goes back as plain text only.
2. **Page → API.** The page holds no secrets. From M5.2 it holds the user's bearer token, and the API checks every request.
3. **API → database.** Every query is filtered by the caller's tenant and readable documents (M5.3). On PostgreSQL, Row-Level Security filters by tenant underneath that, and the app's role cannot bypass it.
4. **API/worker → file store.** Paths come only from UUIDs and a validated extension, never from user filenames.
5. **API/worker → third parties.** They receive chunk text, questions and answers. Free tier: public documents only.

## 4. Threats and mitigations

Status: **built** (on `main` or in an open PR), or the milestone that builds it.

### Spoofing

| # | Threat | Mitigation | Status | Test |
|---|---|---|---|---|
| S1 | Someone calls the API as another user | Bearer JWT on every route except `/health`, `/ready` and login. Roles and groups are looked up on the server, never read from the token | built (M5.2) | 401 on every route without a valid token (the test walks the OpenAPI schema, so a new route can't skip it) |
| S2 | Forged or altered token | HS256 pinned (no `none`, no algorithm from the header); signature, expiry and issued-at checked; the secret is at least 32 bytes and comes from settings, never git | built (M5.2) | Token tests: expired, tampered, wrong algorithm, wrong secret |
| S3 | Password guessing | Argon2 hashes (pwdlib); a dummy hash is checked for unknown users so timing doesn't reveal which emails exist; login attempts limited per account (email and tenant, 10 a minute by default); every failure audited with the account's id | built (M5.2, limits and audit M5.4) | Login tests; `tests/security/test_audit_trail.py::test_logins_are_rate_limited_per_account` |
| S4 | A disabled user keeps a valid token | The user row is read on every request; an inactive user is refused | built (M5.2) | Test: deactivate, then call |

### Tampering

| # | Threat | Mitigation | Status | Test |
|---|---|---|---|---|
| T1 | A user changes another tenant's or another user's data | Every write checks the tenant and the document permission (write or admin) in SQL; Row-Level Security on PostgreSQL | built (M5.3) | 403/404 tests per write route; Row-Level Security tests in CI |
| T2 | Path traversal through a filename | The user's filename is stored as data only; files live under `<version uuid>/original.<validated extension>` | built (M1.2, M4.5) | `test_file_store.py` |
| T3 | Malicious files (zip bombs, broken PDFs, huge uploads) | Magic bytes, size, page and section limits; DOCX expansion limit; uploads streamed with a size cap; parsing runs in the worker; PDF table detection runs in a child process, so a native crash in PyMuPDF's layout model skips a page instead of ending the worker | built (M1.1, M4.4, M4.5, M6.3) | `test_validation.py`, `test_api.py`, `test_table_ingestion.py` (crash isolation) |
| T4 | Editing or deleting audit events | Insert-only: triggers refuse UPDATE and DELETE on both databases (and TRUNCATE on PostgreSQL, migration 0006), and the app's PostgreSQL role is refused UPDATE, DELETE and TRUNCATE on the table | built (M5.4) | `test_audit_log.py::test_events_cannot_be_changed_or_deleted`; `test_row_level_security.py::test_the_app_role_cannot_change_the_schema` |
| T5 | A scanned page, figure or image steers the vision or answer model, or a misread page or chart gives a wrong answer | The image is data: the instructions say transcribe or describe, never follow, report only legible values and never guess, and the reply is a fixed JSON shape with no tools. Transcribed chunks are marked `ocr` and described ones `figure`, and the page image or figure crop is kept as an asset, so a citation can be checked against what was printed. Pictures sent with an answer are labelled as data from named sources, and only from the cited chunk's own document. OCR and figures are off by default; one call per page or figure, under per-document caps, their own daily cap and the shared budget | built (M6.1, M6.3) | `test_ocr_ingestion.py`; `test_figure_ingestion.py`; `test_gemini_generation.py::test_read_image_json_stops_at_its_own_daily_cap` |

### Repudiation

| # | Threat | Mitigation | Status | Test |
|---|---|---|---|---|
| R1 | A user denies uploading, deleting, sharing or asking | An audit event for every upload, delete request, purge, sharing change, question (documents retrieved and cited), refused document access, login and user or group change: actor, tenant, action, resource id, outcome, request id. Never text; admins read it at `GET /audit` | built (M5.4) | `tests/security/test_audit_trail.py` (every action, plus a canary check that events hold no text, question or email) |

### Information disclosure

| # | Threat | Mitigation | Status | Test |
|---|---|---|---|---|
| I1 | Retrieval returns another tenant's or an unreadable document's chunks | `AccessContext` is a required argument of every retrieval function. Pre-filter: readable document ids in the SQL or Chroma `where`. Underneath: Row-Level Security (PostgreSQL). After: a post-filter assertion that fails the request and logs any chunk outside the readable set. The agent (P7) searches only through the service's retrieval bound to the caller's resolved scope, and its validate step refuses a citation no search returned | built (M5.3, M7.2) | `tests/security/test_access_canaries.py` on vector, BM25, both hybrids, rewrite, multi-query, rerank and context expansion; `test_chunk_index.py::test_searches_stay_inside_the_scope` |
| I2 | Leaks through citations, conversation history or listings | Citations come only from retrieved chunks; conversations are read by owner and tenant; document lists and reads are filtered by the readable set; an asset and its picture are served only when the caller may read its document, and otherwise answer the same 404 as a missing asset | built (M1.4, M4.4, M5.3, M6.4) | Canary suite on citations, stored chats (hidden after a revoke), `/documents`, `/jobs`, `/documents/{id}/assets`, `/chat`; `test_asset_api.py` |
| I3 | Document or question text in logs and traces | Logs carry ids, hashes, scores and timings; traces store a SHA-256 of the question, not its text. For debugging only, `trace_masked_questions` adds the question masked by `redact_pii` (emails, phones, card and SSN numbers, IPs); off by default | built (M5.4 masking) | `tests/security/test_leaks_logs_and_traces.py`; `test_redaction.py`; `test_audit_trail.py::test_masked_questions_reach_traces_only_when_switched_on` |
| I4 | Details in error responses | One error shape; user-facing messages only for expected errors; a 500 says "something went wrong" plus the request id | built (M4.4) | `test_api.py::test_unexpected_errors_reveal_nothing`, canary error test |
| I5 | A deleted document lives on | Soft delete hides it at once; the purge job removes chunks, files and rows, replaces every stored answer that cited it (and the citations' file names), and records an audit event | built (M4.3; hidden on read, M5.3; redacted at rest, M5.4) | Canary deletion test; `test_audit_trail.py::test_a_purge_removes_the_document_from_stored_answers` |
| I6 | Prompt injection makes the model reveal data | Authorization happens before retrieval, so the model only ever sees text the caller may read. Sources are delimited and labelled untrusted; there are no tools or side effects; answers are rendered as plain text, so a markdown image can't exfiltrate data | built (M1.4, M5.3); red-team suite built (M5.5); live run pending | `test_streamlit_app.py` (literal markdown); `tests/security/test_red_team.py` (16 attacks against a fully compromised model); [red-team.md](red-team.md) |
| I7 | Third parties see confidential text | Free tier means public documents only (banner in the UI); billing before private documents. Cohere reranking is off by default | built (policy) | Checklist before the first private document |
| I9 | A paused agent run (checkpoint) is a second copy of user or document text outside row-level security | Only the front graph is checkpointed and it has no node that reads a document, so a checkpoint holds the question, sub-questions and counters, never document text. The saver's serializer accepts only LangGraph's own safe types. The checkpoint tables have no tenant column, so they are reached only through a random thread id held in `pending_clarifications` (row-level security, owner and expiry checked); the pause is removed after the reply, on expiry (30 minutes, purged on the tenant's next chat or reply) and after a failed resume | built, off by default (M7.3 part 2, ADR-0028) | `tests/test_agent_clarification.py` (canary scan of every checkpoint row, resume as another user, expiry, strict serializer), RLS test seeds a pause |
| I8 | Secrets leak | `SecretStr` settings, `.env` ignored by git, never logged, not in evaluation snapshots | built (M0.3, M2.5) | `test_config.py`, `test_runner.py` |

### Denial of service

| # | Threat | Mitigation | Status | Test |
|---|---|---|---|---|
| D1 | Spending the Gemini budget | Daily call, text and cost caps that fail loudly; rate limits on chat (per user and per tenant) and uploads (per user), answered with 429 and Retry-After | built (caps M1.3, limits M5.4) | Cap tests; `test_rate_limit.py`; `test_audit_trail.py` rate-limit tests |
| D2 | Huge inputs | Question length limit (2,000 characters), upload size cap, document filter of at most 100 ids | built | `test_service.py`, `test_api.py` |
| D3 | Ingestion that never ends | Job leases, at most `job_max_attempts` attempts, doubling waits | built (M4.3) | `test_jobs.py` |

### Elevation of privilege

| # | Threat | Mitigation | Status | Test |
|---|---|---|---|---|
| E1 | A viewer uploads, deletes or shares; an editor manages users | Roles: viewer (read and ask), editor (+ upload, and change documents they may write), admin (+ users, groups, sharing, every document of the tenant). Checked on the server per route | built (M5.2, M5.3) | 403 tests for each role on each route |
| E2 | New code forgets the filter | The required `AccessContext` argument (Python fails without it) plus Row-Level Security in the database | built (M5.3) | `tests/security/test_row_level_security.py`: the app role with no tenant set sees 0 rows in every tenant table; `test_use_cases_refuse_to_run_without_an_access_context` |
| E3 | The app's database role bypasses Row-Level Security | The app connects as a role that owns no table, has no `BYPASSRLS`, and is not a superuser; migrations run as the owner. `FORCE ROW LEVEL SECURITY` also binds the owner | built (M5.3) | `test_the_app_role_cannot_bypass_row_level_security`, `test_the_service_runs_under_row_level_security` (CI) |

## 5. Known limits (accepted for now)

- **Local mode** (SQLite and Chroma) has no Row-Level Security. Isolation there rests on the SQL pre-filter and the post-filter assertion. PostgreSQL is the multi-tenant deployment.
- **Identical files within a tenant.** Uploading a file that someone else in the tenant already uploaded gives the uploader read access to that document, and so tells them it exists (and its first filename). They already hold the bytes.
- **Large scopes.** The readable document ids go to the chunk store as one list; past a few thousand per user, pgvector should join the grants instead (ADR-0014).
- **Deleted bytes.** SQLite, Chroma and PostgreSQL can keep deleted text in free pages or the write-ahead log until a VACUUM or checkpoint, and backups keep it until they expire. Purge removes everything the application can read.
- **The embedding cache** keeps vectors of deleted texts (keyed by a hash of the text). Vectors are partly invertible; the cache is local to the server and holds no text.
- **Prompt injection** can't be fully prevented by filters. Containment (authorization before retrieval, no tools, plain-text output) limits what it can do. The heuristic detector (`ragops/injection.py`, M5.5) only logs pattern names, and misses politely worded attacks.
- **One replica.** Rate limits are kept in memory per process. Two or more API replicas need a shared store (blueprint: Redis only then).
- **Audit gaps.** A failed login for an unknown organization is only logged, because an audit event belongs to a tenant. The bootstrap command `python -m ragops.auth create-user` runs on the server and is not audited. Audit events are kept forever; there is no retention job yet.
- **No TLS locally.** Production (P8) terminates TLS in front of the API.

## 6. The security test harness

`tests/security/` holds the leak tests. Each test plants **canaries**: unique strings such as `CANARY-tenant-b-3f2a91c4d7e0` inside documents and questions. It then checks that a canary never shows up where it must not:

- in logs and traces (M5.1)
- in any response to a user of another tenant, department or user (M5.3): search results, answers, citations, sources, document lists, jobs and conversations
- anywhere a user can read, once its document is deleted (M5.4)
- anywhere an attacker can reach through prompt injection, even when the model obeys every instruction (M5.5, `test_red_team.py`; results in [red-team.md](red-team.md))
- in any department persona's results for another department's questions (M5.5, RBAC golden items, `test_rbac.py`)

Row-Level Security is tested with raw SQL against PostgreSQL in CI (marker `postgres`).
