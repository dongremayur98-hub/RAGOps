# 0015. An insert-only audit table in the app's database, and rate limits in the API process

- **Status:** Accepted
- **Date:** 2026-12-16
- **Builds on:** [ADR-0013](0013-own-logins-jwt-argon2.md) (logins), [ADR-0014](0014-authorization-prefilter-and-row-level-security.md) (authorization)

## Context
M5.4 has to answer "who did what, and was it allowed?" for every write, admin action, login and question (threat model R1, T4), slow password guessing and quota abuse (S3, D1), and make deletion reach stored answers (I5). The blueprint names an append-only audit log, per-user and per-tenant limits, and Redis only once there are two or more API replicas.

Facts checked on 2026-12-16:
- PostgreSQL row triggers don't fire on TRUNCATE; a statement-level `BEFORE TRUNCATE` trigger does. Statement-level `BEFORE UPDATE OR DELETE` triggers fire even when no row matches. Triggers bind superusers too (unless replication mode is switched on).
- SQLite triggers can refuse a statement with `RAISE(ABORT, ...)`.
- `ALTER DEFAULT PRIVILEGES` gives a later table every listed privilege, so the app role gets UPDATE and DELETE on `audit_events` unless they are revoked after the migration.
- Starlette copies context variables into the task that runs the route, so a request id set in the HTTP middleware reaches sync routes and the service.

## Decision
- **Audit events live in the app's own database**, in `audit_events` (migration 0006). Each event is written in its own transaction, in the tenant's scope (Row-Level Security like every tenant table), and holds only the actor, tenant, action, resource type and id, outcome (`success`, `denied`, `failure`), the API request id and a JSON of ids, counts and flags. Never text, questions, answers or emails.
- **Insert-only, enforced twice:** triggers refuse UPDATE and DELETE on SQLite and PostgreSQL (and TRUNCATE on PostgreSQL), and `db/app_role.py` revokes UPDATE, DELETE and TRUNCATE from the app's role.
- **Recorded in the use-case layer.** `RagService` records uploads, delete requests, purges (actor: none, the worker's step), sharing, every `ask`, `chat` and `retrieve` (documents retrieved and cited), and every refused document access (`not_found` or `read_only`). The account routes record logins (a failure names the account by id, or none for an unknown email) and user and group changes. Writing an event fails loudly: an action whose event can't be written fails.
- **Rate limits are token buckets in the API process** (`rate_limit.py`): bursts up to the per-minute limit, then the steady rate; over it, 429 `rate_limited` with `Retry-After`. Chat per user (checked first, so a request the user's limit refuses doesn't spend the tenant's) and per tenant, uploads per user, logins per account (tenant and email). Buckets that have refilled are forgotten past 10,000 keys, so memory stays bounded.
- **Secure deletion reaches stored answers.** The purge replaces every stored answer that cited the document with a fixed text and blanks its citations' file names and titles, before the document's rows go. Questions stay: they are the user's words.
- **Masking for debugging only.** `redact_pii` masks emails, phone numbers, card numbers (Luhn-checked), SSNs and IPv4 addresses; with `trace_masked_questions` on, traces also keep the masked question. Off by default, because names and other text pass through.

## Alternatives considered
- **Audit lines in the JSON log** (or Langfuse later): no extra table, but logs rotate and can be edited by whoever holds the files, and they can't be filtered per tenant with the same guarantees. The audit table can still be exported to a log store in P8.
- **Audit in the same transaction as the action:** stronger consistency, but each repository opens its own transaction; threading one session through every use case is a larger change than this milestone needs. An event written after the action means a crash in between can lose the event, never invent one.
- **Redis or PostgreSQL for rate-limit counters now:** needed only with two or more replicas, which the deployment doesn't have; the blueprint defers Redis until then.
- **Login limits per tenant or per IP address:** a per-tenant login limit lets one attacker lock a whole organization out, and behind a proxy every client shares one address. Per account slows guessing on any one account.
- **Deleting the conversation messages on purge:** the user's questions are theirs, and the conversation would lose its shape. Replacing the answer is enough to remove the document's words.

## Consequences
- Every question now writes a row; at this project's scale that is negligible, and the index on `(tenant_id, created_at)` keeps `GET /audit` fast.
- After migrating an existing PostgreSQL database to 0006, the app role's grants must be printed and run again.
- Evaluation runs (as the operator) leave query events too, which is honest: they read the documents.
- With several API processes, each keeps its own buckets, so the real limit is the configured one times the number of processes.

## Revisit when
- A second API replica arrives: move the buckets to PostgreSQL or Redis.
- Audit volume or retention rules need a retention job or an export to cold storage.
- An external identity provider (OIDC) replaces local logins: login failures are then audited by the provider.
