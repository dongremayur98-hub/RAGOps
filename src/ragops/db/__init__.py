"""The system of record from Phase 4: SQLAlchemy models, migrations and repositories.

One schema runs on SQLite (the default: a file under data/, nothing to install) or on
PostgreSQL (RAGOPS_DATABASE_URL), so the platform works on a laptop and in production with
the same code. Every table has a tenant_id from day one (ADR-0012).
"""
