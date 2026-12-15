# 0012. One SQLAlchemy schema, on SQLite locally or PostgreSQL in production

- **Status:** Accepted
- **Date:** 2026-12-16
- **Refines:** [ADR-0003](0003-vector-store-chroma-then-pgvector.md) (PostgreSQL + pgvector stays the production system of record)

## Context
Phase 4 replaces the Phase 1 SQLite registry with a real system of record: tenants, documents and their versions, ingestion jobs and conversations. ADR-0003 chose PostgreSQL + pgvector for it.

Facts checked on 2026-12-16:
- The development machine (MacBook Air M1, 8 GB) has no PostgreSQL installed, and nothing is installed system-wide without the owner's approval. Most development happens while the free Gemini quota is spent, so local runs must stay cheap and simple.
- GitHub Actions can start a `pgvector/pgvector:pg17` service container next to the tests.
- SQLAlchemy 2.1 maps the same models to SQLite and PostgreSQL, and Alembic migrations run on both.
- `pgserver` (PostgreSQL inside a pip package) has had no release since 2024-06.

## Decision
- The tables are written once as **SQLAlchemy 2.1 models** (`src/ragops/db/tables.py`). The schema is created and changed only by **Alembic migrations** (`src/ragops/db/migrations/`); a test fails if the models and migrations differ.
- **`RAGOPS_DATABASE_URL` unset** means a SQLite file, `data/ragops.sqlite3`, migrated automatically on start. This is the local, single-user mode.
- **A PostgreSQL URL** is migrated by hand (`uv run alembic upgrade head`); the app checks the schema is at the newest migration and refuses to start otherwise.
- Features only PostgreSQL has (pgvector, full-text search, Row-Level Security, `FOR UPDATE SKIP LOCKED`) are used only on PostgreSQL, and tested in CI against the service container (tests marked `postgres`).
- Every table has `tenant_id` from the first migration, with one default tenant until Phase 5.
- A document has versions; the first version's id is the document's id, so chunk ids (`{version id}:{page}:{n}`) made before versions existed stay valid. `documents.current_version_id` is switched in the same transaction that marks a version ready.
- On first start, documents in the old `data/registry.sqlite3` are copied into the new database (ids, statuses and times kept; the old file is left in place), so documents already indexed in Chroma stay listed.

## Alternatives considered
- **PostgreSQL only, with raw SQL:** the closest match to production, but every local run and test would need a database server the machine doesn't have.
- **Keep the stdlib-sqlite3 registry and write a second PostgreSQL implementation:** two copies of every query and status rule to keep in step.
- **SQLModel:** a thin layer over SQLAlchemy with less documentation for the parts used here (constraints, migrations); one more dependency.
- **`pgserver` for local PostgreSQL:** unmaintained.

## Consequences
- **Easier:** the whole suite runs offline on SQLite in seconds; one schema and one set of status rules serve both databases; migrations are reviewed like code.
- **Harder:** SQLite and PostgreSQL differ (time zones, locking, types), so CI must run the repository and migration tests on both. Code that needs a PostgreSQL feature must check the dialect, and its local SQLite stand-in (Chroma for vectors, an in-process worker for jobs) must give the same answers.
- **Cost:** three dependencies: `sqlalchemy`, `alembic`, `psycopg[binary]`.

## Revisit when
- Local development needs a PostgreSQL-only feature that has no SQLite stand-in: install PostgreSQL 17 + pgvector with Homebrew (with the owner's approval) and point `RAGOPS_DATABASE_URL` at it.
- The SQLite mode stops being used: drop it, and make PostgreSQL required.
