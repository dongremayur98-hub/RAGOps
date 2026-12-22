# 0031. Deploy to Fly.io: one machine, Managed Postgres, the platform's own backups

- **Status:** Accepted (written from the documentation; nothing has been deployed)
- **Date:** 2026-12-22
- **Builds on:** [ADR-0026](0026-portable-operations.md), [ADR-0020](0020-docker-image.md), [ADR-0014](0014-authorization-prefilter-and-row-level-security.md)

## Context
ADR-0026 left the platform open. The owner chose Fly.io with its Managed Postgres and the
platform's own backups. Constraints from earlier decisions: the API and the worker must see one
`/app/data/files` disk; the rate limiters live in the API process (one replica, ADR-0015); the
app must connect as a role that Row-Level Security binds (ADR-0014); and the image has no TLS.

## Decision
- **One Fly machine runs both processes** (`scripts/run_api_and_worker.sh`, started by the one
  process group in `fly.toml`). Fly gives every process group its own machines and a volume
  attaches to one machine, so two groups could not share the files. If either process stops,
  the script stops the other and exits non-zero, so Fly restarts the whole machine.
- **`fly.toml`**: no `[build]` (deploy a tagged image with `fly deploy --image`), TLS and
  `force_https` from Fly's proxy, `/health` as the liveness check (not `/ready`, so a database
  blip does not restart a healthy API), `auto_stop_machines = "off"` and
  `min_machines_running = 1` so the worker keeps polling, 2 GB of memory, the daily budgets set
  explicitly in `[env]`, and a 14-day volume snapshot retention.
- **Fly Managed Postgres 17 with pgvector.** The schema-admin user owns the tables and migrates
  (from a computer, through `fly mpg proxy`). A user created with Fly's `writer` role is the
  app's role, given the repo's grants (`ragops.db.app_role`); the guide's verification step proves
  it is not a superuser, owns nothing, does not bypass row-level security and cannot change the
  audit log.
- **Secrets** with `fly secrets set`; nothing secret in `fly.toml`.
- **Backups are the platform's** (daily database backup, daily volume snapshots) plus an
  encrypted `pg_dump` copy kept off Fly. Proposed targets: lose at most 24 hours, recover within
  a few hours. A restore drill goes into a new cluster.

## Alternatives considered
- **Two process groups (API and worker machines):** cleaner scaling, but no shared disk; it
  would need the file store moved to object storage first.
- **Render, Cloud Run + Cloud SQL, a VPS with Compose:** offered to the owner; not chosen. Cloud
  Run's scale-out would break the one-replica limiters.
- **Fly's older, self-managed Postgres app:** the documentation points to Managed Postgres
  as the supported product.

## Consequences
- Easier: TLS, a private database network, secrets and volume snapshots come with the platform;
  a deploy is one command with an exact tag.
- Harder: one machine is the capacity and the availability limit, and a deploy restarts it (a
  short outage). The volume ties the service to one region and machine.
- **Unverified, and written in the guide as "check":** that the `writer` role satisfies the
  row-level-security requirements and cannot touch the audit log; that `CREATE EXTENSION vector`
  works for the schema admin; that `restore_check.py` is allowed `CREATE DATABASE` (ADR-0026
  predicted this limit); the `postgres://` to `postgresql+psycopg://` URL change; pulling from a
  private ghcr.io package; and the plan's backup retention (the Developer plan keeps one backup
  for one day, with no point-in-time recovery).

## Revisit when
The first deploy shows any "check" item failing; traffic needs more than one machine (move rate
limits to Redis and files to object storage first); or the backup targets need a better plan.
