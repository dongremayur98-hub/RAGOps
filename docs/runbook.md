# RAGOps runbook

How to run RAGOps in production and what to do when it misbehaves. The platform-independent
parts are written; the parts marked **[platform]** are filled in for Fly.io in [deploy-fly.md](deploy-fly.md) (ADR-0031), which has not been run yet.
Commands marked **(not yet run)** are taken from the code and have not been run on a real
deployment. See also [monitoring.md](monitoring.md) (release gate and what to watch) and
[ADR-0026](adr/0026-portable-operations.md).

## What runs

| Process | Command | Needs |
|---|---|---|
| API | `python -m ragops.api` (the image's default) | the database, `/app/data`, the secrets below |
| Worker | `python -m ragops.worker` | the same database **and the same `/app/data` volume** as the API |
| Web page (optional) | `streamlit run app/streamlit_app.py`, from a checkout (`uv sync`); it is not in the image | only `RAGOPS_API_URL` |

The API and the worker share `/app/data/files`: the API saves each upload's original there, and
the worker reads it to ingest. They must see one disk, so run them on one machine (or move the
file store to shared storage, which is not built). With `RAGOPS_VECTOR_STORE=chroma` the API
runs the worker in a thread and no PostgreSQL is needed, but row-level security does not exist
there: use that mode for one trusted tenant only.

## Settings and secrets

Secrets go in the platform's secret store, never in git, the image or the Dockerfile.

| Variable | Secret? | Production value |
|---|---|---|
| `RAGOPS_GEMINI_API_KEY` | **yes** | a key with billing enabled before any private document is uploaded (the free tier is for public documents only) |
| `RAGOPS_JWT_SECRET` | **yes** | 32+ random characters (`openssl rand -hex 32`); changing it logs everyone out |
| `RAGOPS_DATABASE_URL` | **yes** (holds the password) | the **app role's** URL, `postgresql+psycopg://ragops_app:...@host/db`, never the owner's |
| `RAGOPS_VECTOR_STORE` | no | `pgvector` |
| `RAGOPS_API_HOST` | no | `0.0.0.0` inside a container (the image sets it); publish the port only through TLS |
| `RAGOPS_COHERE_API_KEY`, `RAGOPS_LANGFUSE_SECRET_KEY` | **yes** | only when those features are on |
| `RAGOPS_DAILY_BUDGET_USD`, `RAGOPS_TENANT_DAILY_BUDGET_USD`, `RAGOPS_MAX_LLM_CALLS_PER_DAY` | no | set deliberately: they are what stops a runaway bill |

The app refuses to start without a JWT secret, and an unknown `RAGOPS_` name is an error, so a
typo fails at startup rather than silently doing nothing.

## First-time setup (not yet run on a real server)

1. **Create the database** with the `vector` extension available (`CREATE EXTENSION vector`).
2. **Migrate as the database owner**, not the app role:
   `RAGOPS_DATABASE_URL=<owner URL> alembic upgrade head` (in the image, `alembic` is on PATH;
   locally `uv run alembic upgrade head`). The app checks the schema and refuses to start on an
   old one.
3. **Create the app role** and grant it (safe to repeat; do it after every migration):
   `CREATE ROLE ragops_app LOGIN PASSWORD '...';` then
   `python -m ragops.db.app_role ragops_app | psql "<owner URL>"`. Row-level security binds
   only a role that owns no table, is not a superuser and has no BYPASSRLS.
3b. **Checkpoint tables** (only if `RAGOPS_AGENT_CLARIFICATION=true` with pgvector): as the owner, `RAGOPS_DATABASE_URL=<owner URL> python -m ragops.agents.checkpoint setup`, then repeat step 3 so the app role is granted on them. They hold paused agent questions for 30 minutes; they are not in `scripts/restore_check.py`'s counts and need no backup.
4. **Start the API and the worker** with `RAGOPS_DATABASE_URL` set to the app role's URL.
5. **Create the first admin**: `python -m ragops.auth create-user --email you@example.com --role admin`
   (asks for the password; needs a terminal on the server). Other tenants:
   `python -m ragops.auth create-tenant --slug acme --name "Acme Inc."`.
6. **Check** `GET /health` (`ok`) and `GET /ready` (`ready`), then log in and upload a small public PDF.

## Backups

What to keep, and why:

| What | How | If lost |
|---|---|---|
| The PostgreSQL database | `pg_dump --format=custom` (or the provider's point-in-time recovery) | everything: users, documents, chunks and vectors, conversations, audit log |
| `/app/data/files` (originals, page images) | volume snapshot or file copy | documents cannot be re-ingested or shown as pictures |
| `data/usage.sqlite3` | with the volume | the daily budget forgets today's spend, so a cap could be overspent |
| `data/embedding_cache.sqlite3` | with the volume | re-embedding costs money and quota (not correctness) |

**A backup counts only once it has been restored.** Prove it:
`uv run python scripts/restore_check.py` (needs `pg_dump` and `pg_restore` of the server's
major version and the right to `CREATE DATABASE`). It dumps the database, restores the dump into
a throwaway database, compares every table's rows, the schema revision, pgvector and the
row-level security flags, drops the throwaway, and exits 0 only when all match. CI runs the same
check on every change (`tests/test_service_pgvector.py`). Run it against production after every
migration and before every release. A dump file holds **all document text**: store it encrypted,
and delete test copies.

**[platform]** On Fly.io: a daily Managed Postgres backup (retention depends on the plan; the Developer plan keeps one day), daily volume snapshots kept 14 days, and an encrypted `pg_dump` copy off Fly. Proposed targets: lose at most 24 hours, recover within a few hours (the owner has not accepted them yet). Details and the restore drill are in [deploy-fly.md](deploy-fly.md).

## Restore (a real incident)

1. Stop the worker, then the API.
2. Restore into a **new** database (`pg_restore --no-owner --dbname <new> backup.dump`); never
   over the damaged one until the new one is checked.
3. Run `python -m ragops.db.app_role ragops_app | psql "<owner URL of the new database>"`.
4. Point `RAGOPS_DATABASE_URL` at the new database, restore the data volume, start the API
   (it checks the schema) and the worker.
5. Check `/ready`, log in, ask one question about a known document, and open the audit log.

## Deploying and rolling back

- Releases are tags `vX.Y.Z`; `image.yml` publishes `ghcr.io/<owner>/<repo>:vX.Y.Z` after a smoke
  test. Run the release gate first ([monitoring.md](monitoring.md)). There is no `latest` tag.
- Deploy: take a backup, run `alembic upgrade head` as the owner, re-run the app-role statements,
  then start the new image. **[platform]** on Fly: `fly deploy --image ghcr.io/<owner>/<repo>:vX.Y.Z` ([deploy-fly.md](deploy-fly.md)); it restarts the one machine, a short outage.
- Roll back by redeploying the previous tag. A migration is not undone with the image, so keep
  each migration compatible with the previous release's code (my rule, not yet tested), and use
  the backup if a migration must be reversed.

## When something is wrong

| Sign | Likely cause | Do |
|---|---|---|
| `/ready` is 503 "not reachable" | the database is down or the URL is wrong | check the provider and `RAGOPS_DATABASE_URL`; the API stays up and answers `/health` |
| `/ready` is 503 "schema not current" | the code is newer than the database | run `alembic upgrade head` as the owner |
| Chats fail with 429 `usage_limit` | a daily budget or call cap was reached | read the message (it names the cap); raise it deliberately or wait for UTC midnight |
| Uploads stay "queued" | no worker is running, or it cannot see the volume | start `python -m ragops.worker`; a crashed job is retried after its lease (`RAGOPS_JOB_LEASE_SECONDS`) |
| Answers say "I don't know" for known documents | documents not ready, wrong scope, or the similarity threshold | check document status; ask as the owner of the document; see the trace's `abstain_reason` |
| Gemini errors or timeouts | provider outage or quota | chats fail within about 40 s; set `RAGOPS_GENERATION_FALLBACK_MODEL` if a second model is acceptable |
| A key or token leaked | exposure | rotate the Gemini key, `RAGOPS_JWT_SECRET` (logs everyone out) and the database passwords; read `GET /audit` for the window |
| Langfuse is down | none for users | traces still land in `data/traces`; exports resume by themselves |

## Not decided yet

The platform is Fly.io ([ADR-0031](adr/0031-fly-io-deployment.md)). Still open: the domain, who is on call, and the owner's
acceptance of the recovery targets. M8.4 is not complete until a deployed, authenticated URL
exists, a restore from its own backup has been checked, the budget cap has visibly stopped
spend, and the deployed configuration's evaluation run is recorded. The "check" items of
[deploy-fly.md](deploy-fly.md) are the parts of the Fly setup that nobody has run.
