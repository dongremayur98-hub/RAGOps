# Deploying to Fly.io

The steps for [ADR-0031](adr/0031-fly-io-deployment.md). **None of this has been run**: no Fly
account was used to write it, so each step is taken from Fly's documentation and the repo's
code. Steps marked **check** are the ones most likely to need a change on first contact; the
first deploy should go through them with a throwaway database. Public documents only until
billing is enabled on the Gemini key ([runbook](runbook.md)).

Needs on your computer: `flyctl` (`fly auth login`) and `psql` 17 (this machine has it at
`/opt/homebrew/opt/postgresql@17/bin`). Run `uv` commands from a checkout of the tag you deploy.

## 1. Create the app and the volume

1. Edit [`fly.toml`](../fly.toml): `app` (names are global) and `primary_region`.
2. `fly apps create <app>`
3. `fly volumes create ragops_data --app <app> --region <region> --size 3`
   One volume, one machine: the API and the worker share `/app/data` through it
   ([`scripts/run_api_and_worker.sh`](../scripts/run_api_and_worker.sh)). Do not scale past one machine.

## 2. Create the database

1. `fly mpg create --name <cluster> --region <same region> --pg-major-version 17 --plan <plan>`
   It prints a connection string; keep it out of git and shell history. The plan decides the
   backup retention (below): the Developer plan keeps one daily backup for one day.
2. Enable pgvector in the application database: `fly mpg databases extensions enable vector --cluster <id>`
   (the extension is called `vector`). **check:** `CREATE EXTENSION vector` may need to be run
   by the schema-admin user instead.
3. From your computer, `fly mpg proxy` (local port 16380) gives a connection as the
   **schema-admin** user. This is the "owner" in the runbook: it owns the tables and runs migrations.

## 3. Migrate and create the app's role

With the proxy running, as the owner (the URL form is `postgresql+psycopg://user:password@localhost:16380/database`):

```
RAGOPS_DATABASE_URL=<owner URL> uv run alembic upgrade head
```

The app must connect as a role that owns no table, is not a superuser and does not bypass
Row-Level Security ([ADR-0014](adr/0014-authorization-prefilter-and-row-level-security.md)).
Fly's own `writer` role is the natural fit:

1. `fly mpg users create <cluster> --username ragops_app --role writer`
2. `uv run python -m ragops.db.app_role ragops_app | psql "<owner URL, plain postgresql:// form>"`
   (repeat after every migration).
3. **check, before any real data** (the whole security design depends on it), as the owner:
   ```sql
   SELECT rolsuper, rolbypassrls, rolcreaterole FROM pg_roles WHERE rolname = 'ragops_app';
   -- all three false
   SELECT count(*) FROM pg_tables WHERE tableowner = 'ragops_app';   -- 0
   ```
   then connect **as `ragops_app`** and confirm `UPDATE audit_events SET action = action;` and
   `DELETE FROM audit_events;` are refused. A role inheriting rights from a Fly group role can
   keep them even after the script's REVOKE. If any of these fails, stop and ask for a
   different arrangement (for example `CREATE ROLE` as the owner, if Fly allows it). Then run
   `tests/security/test_row_level_security.py` as that role (`RAGOPS_TEST_DATABASE_URL`).

## 4. Secrets

Set them once; Fly keeps them encrypted and injects them as environment variables. The database
URL is the **app role's**, over Fly's private network (the "connection string" the cluster
printed, with the app role's user and password):

```
fly secrets set --app <app> \
  RAGOPS_GEMINI_API_KEY=... \
  RAGOPS_JWT_SECRET="$(openssl rand -hex 32)" \
  RAGOPS_DATABASE_URL='postgresql+psycopg://ragops_app:<password>@<cluster host>/<database>'
```

Add `RAGOPS_COHERE_API_KEY` or `RAGOPS_LANGFUSE_*` only when those features are turned on.
Keep the JWT secret in your password manager: losing it only logs everyone out, but a leaked one
lets anyone forge tokens ([runbook](runbook.md), key rotation). **check:** the `+psycopg` driver
prefix may need adjusting from the string Fly prints (`postgres://`).

## 5. Deploy

1. Tag a release after the release gate ([monitoring.md](monitoring.md)); `image.yml` publishes
   `ghcr.io/<owner>/<repo>:vX.Y.Z` after its smoke test.
2. `fly deploy --app <app> --image ghcr.io/<owner>/<repo>:vX.Y.Z`
   **check:** a private ghcr.io package needs registry credentials Fly can use; if the pull
   fails, make the package public (the image holds no secret or data) or deploy from the same
   tag with `fly deploy --remote-only` (Fly builds the repo's Dockerfile for you; no local Docker).
3. `fly status --app <app>` shows one machine; `curl https://<app>.fly.dev/health` answers `ok`
   and `/ready` answers `ready`. TLS is Fly's, with `force_https` on in `fly.toml`. A custom
   domain: `fly certs add <domain> --app <app>`.

## 6. First admin and tenant

```
fly ssh console --app <app> -C "python -m ragops.auth create-user --email you@example.com --role admin"
```

It asks for the password, so it needs a terminal. **check:** whether `-C` gives a terminal; if
not, open `fly ssh console` and run the command inside. Then log in at `/docs`, upload a small
public PDF and ask a question about it. Other tenants: `python -m ragops.auth create-tenant`.

## Backups and recovery

| What | How on Fly | Retention |
|---|---|---|
| The database | Managed Postgres takes one full backup a day. Restore goes into a **new** cluster (`fly mpg restore <cluster> --backup-id ...`, list them with `fly mpg backup list`); point-in-time recovery depends on the plan (`--pitr-time`). | the Developer plan: 1 day. Read the plan's page and pick one whose retention you can live with. |
| `/app/data` (originals, images, usage ledger, embedding cache) | Fly volume snapshots, daily, `snapshot_retention = 14` in `fly.toml` | 14 days (`fly volumes snapshots list`) |
| An extra copy of the database | `pg_dump --format=custom` through `fly mpg proxy`, kept encrypted off Fly. The Developer plan's own advice is to keep your own copy. | yours |

Proposed targets, for you to accept or change: lose at most **24 hours** of data, be back within
**a few hours**. They are what a daily backup allows, and they are a proposal, not a measurement.

**A backup counts only after a restore.** Drill, then record the date in the runbook:

1. `fly mpg restore <cluster> --backup-id <id>` into a new cluster.
2. Point a scratch app, or your computer through `fly mpg proxy`, at it; run the grants of step 3.
3. `uv run python scripts/restore_check.py` compares a dump and its restore inside one server. **check:**
   it needs `CREATE DATABASE`, which Fly's schema-admin role may not have (ADR-0026 names this
   limit). If refused, compare table row counts of the live and restored clusters by hand and log
   in to the restored one.
4. Delete the drill cluster: it is billed separately.

## Rolling back

`fly deploy --image ghcr.io/<owner>/<repo>:<previous tag>`. A migration is not undone with the
image; restore from a backup if one must be reversed ([runbook](runbook.md)).

## What is still open

Not done until there is a deployed, authenticated URL, one restore drill, a budget cap that has
visibly stopped spend, and the deployed configuration's evaluation run recorded
([production-checklist](production-checklist.md)). The shared limiters and the single volume cap
the service at one machine; scaling out needs Redis for rate limits and shared storage for files.
