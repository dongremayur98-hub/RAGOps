# 0014. Authorization: a scope resolved in SQL before every search, and Row-Level Security underneath

- **Status:** Accepted
- **Date:** 2026-12-16
- **Builds on:** [ADR-0013](0013-own-logins-jwt-argon2.md) (logins and roles)

## Context
Phase 5's goal is that a user can only ever retrieve, be cited, or read back documents they are allowed to see. M5.2 made every API call carry an `AccessContext` (tenant, user, role, groups). M5.3 decides what that context may read, and must hold on every retrieval path: vector, keyword, both hybrids, query rewriting and multi-query, reranking, context expansion, citations, stored conversations, document lists and jobs.

Facts checked on 2026-12-16:
- The chunk stores differ. pgvector can join the documents and grants tables in one query, but Chroma can't join anything: it filters only on chunk metadata (`where`, with `$in`).
- PostgreSQL Row-Level Security never filters a superuser or a role with `BYPASSRLS`. It filters a table's owner only when `FORCE ROW LEVEL SECURITY` is set. `current_setting(name, true)` returns NULL when the setting was never set. `set_config(name, value, true)` lasts until the end of the transaction.
- SQLAlchemy's `SessionEvents.after_begin` runs once for each connection a Session transaction uses, and receives that connection, so it can run SQL first.

## Decision
- **Who may read a document:** its owner (the uploader), the tenant's admins, and the users, groups and tenants it is granted to (`document_acl`: principal type `user`, `group` or `tenant`, permission `read` or `write`). `write` also needs the editor role. Documents from before logins have no owner, so only admins see them.
- **A scope before every search.** `RagService` turns the caller into a `SearchScope`: their tenant plus the ids of the ready, live documents they may read (only those named in the question's filter, when there is one), chosen in one SQL query. Every `ChunkIndex` search (`search`, `keyword_search`, `get_chunks`) takes that scope as a required argument, so it filters by document id in both stores. pgvector also checks the chunk's and the document's tenant. BM25 is built only from chunks in scope, so its scores never depend on text the caller can't read.
- **Post-filter.** Any chunk outside the scope fails the request (`AccessViolationError`) and is logged by id. It is never shown.
- **Required everywhere.** Every use case takes the caller's `AccessContext` as its first argument. A call without one is a `TypeError`. Scripts act as `operator_access()`, an admin of the default tenant.
- **Not found, not forbidden.** A document the caller can't read answers 404, the same as an unknown id, so ids can't be probed. A document they may read but not change answers 403 to a change.
- **Row-Level Security** on PostgreSQL (migration 0005). Every table with `tenant_id` gets it, enabled and forced, with one policy: `tenant_id = current_setting('app.tenant_id', true)`, for both reads and writes. `db/tenancy.py` sets the value at the start of every ORM transaction from a context variable. Service use cases set that variable from the caller; workers set it from the job they claimed. Without a scope the setting is empty, so a forgotten scope finds nothing. The job queue alone also opens to `app.worker = 'on'`, because a worker must claim the next job of any tenant.
- **The app's role** (`python -m ragops.db.app_role ragops_app` prints its grants) owns no table, is no superuser and has no `BYPASSRLS`. It may change rows, never the schema. Migrations run as the owner.
- **Stored answers follow current access.** A stored answer that cites a document the caller can no longer read (deleted, or unshared) is hidden when the conversation is read. The question stays.
- **Identical files.** The same file uploaded in another tenant is a separate document. Within a tenant, uploading a file someone else already uploaded grants the uploader read access: they hold its bytes already.

## Alternatives considered
- **Joining the grants inside each store's query:** scales better than a list of ids, but Chroma can't join, so the two stores would need two different authorization paths. Kept for pgvector if lists grow past thousands of ids per user.
- **Filtering after the search:** a query whose top results are all forbidden would come back short or empty, and a forgotten filter would leak. It is used only as the assertion behind the pre-filter.
- **Telling the model what not to say:** prompts are not access control; the model must never see forbidden text.
- **A schema or database per tenant:** strong isolation, but every migration runs once per tenant and connections multiply. Shared tables with Row-Level Security are enough here.
- **Passing the tenant to every repository method instead of a context variable:** more explicit, but it changes every signature for a value the service already holds. The scope is entered in one decorator, and the repositories' user-facing reads still take the `AccessContext`.

## Consequences
- Every service call and test names its caller. Forgetting one fails loudly.
- One extra statement per PostgreSQL transaction (`set_config`), and one SQL query per question for the scope.
- On SQLite and Chroma (local mode) isolation rests on the pre-filter and the post-filter. There is no Row-Level Security.
- Deleting or unsharing a document hides answers already stored. M5.4 also redacts them at rest.
- Sharing has an API (`GET`/`PUT /documents/{id}/acl`) but no page yet.

## Revisit when
- A user can read more than a few thousand documents: join the grants inside the pgvector query instead of passing ids.
- Classification levels or other attributes decide access (attribute-based rules): extend `_allowed` in `db/documents.py`, keeping it the one place that decides.
