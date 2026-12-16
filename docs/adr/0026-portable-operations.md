# 0026. Operations that do not depend on the platform: a restore check, a published image, a runbook

- **Status:** Accepted (the platform-specific half of M8.4 is not built)
- **Date:** 2026-12-16
- **Builds on:** [ADR-0020](0020-docker-image.md), [ADR-0014](0014-authorization-prefilter-and-row-level-security.md)

## Context
M8.4 asks for a deployed service, secrets in the platform's store, a backup with a tested restore, and `docs/runbook.md`. The platform is not chosen. Several parts do not depend on it, and they are the ones that carry risk if left to the end: whether a backup restores, how an image reaches a server, and what the operator does.

## Decision
- **A restore check, not just a backup script** (`db/restore_check.py`, `scripts/restore_check.py`): `pg_dump --format=custom` of the live database, `pg_restore` into a throwaway database on the same server, then a comparison of rows per table, the migration revision, the pgvector extension and its indexes, and the row-level-security flags of every tenant table. Rows are counted once per tenant with that tenant's setting, because row-level security is forced even for the owner and a plain count would read 0 on both sides and pass without checking anything. It exits 0 only when everything matches.
- **Tested in CI** on every change against the PostgreSQL 17 service container, with the version 17 client tools installed in the job (a client older than the server refuses to dump it): a database holding a document, its chunks and vectors, and a conversation restores completely, and a restore that produces nothing is an error.
- **Secrets stay out of argument lists and output:** the password reaches `pg_dump` and `pg_restore` through `PGPASSWORD`, and a failure names the tool and its "error:" lines only, because `pg_restore` can echo the failing statement, which may hold row data.
- **A published image:** `image.yml` builds on a `vX.Y.Z` tag, runs the same smoke test as CI (now `scripts/docker_smoke.sh`, which also proves the migrations ship in the image), and pushes `ghcr.io/<owner>/<repo>:<tag>` with the job's own token. No `latest` tag, so a deploy names the exact build. It does not check the release gate; the runbook says to run it first.
- **`docs/runbook.md`:** what runs and what must share a disk, the secrets table, first-time setup, backup scope, restore and rollback steps, and an incident table that points at errors the code really raises. Platform-specific decisions are listed as open.

## Alternatives considered
- **Only `pg_dump` in a cron job:** nothing would say the dump is usable.
- **Compare row hashes:** stronger than counts, but needs to read every row of both databases; counts, schema, extensions, indexes and security flags catch the realistic failures (a skipped table, a truncated load, lost security).
- **Run the restore check inside the app:** a maintenance script needs `CREATE DATABASE`, which the app role must never have.
- **A third-party image action:** one more pinned dependency for four shell lines.

## Consequences
- Easier: a release has a tested path from tag to registry, and backups are proven the same way on a laptop, in CI and in production.
- Harder: the check needs `CREATE DATABASE` and the client tools on the machine that runs it, and it doubles the database's size while it runs. Some managed providers restrict `CREATE DATABASE`; there, restore into a new database through the provider's own tool and compare table row counts by hand.
- The files volume, the usage ledger and the embedding cache are not covered by the check; the runbook lists them as separate backups.
- The runbook's commands have not been run on a real server.

## Revisit when
The platform is chosen (fill in the schedule, retention, recovery targets and the deploy step), when the file store moves to shared storage, or when the database is large enough that a full dump and restore takes too long to run on every migration.
