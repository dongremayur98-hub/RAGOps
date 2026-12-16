"""Copies every row from one database into another, for moving from the local SQLite file to
PostgreSQL (M4.2). Both must be at the newest migration.

Chunks are not copied: with SQLite they live in Chroma, so scripts/reindex.py rebuilds them in
PostgreSQL from the stored originals, with vectors from the embedding cache (no API calls).

The copy moves every tenant's rows at once, so on PostgreSQL it must run as a role that
Row-Level Security does not filter (a superuser, or one with BYPASSRLS): an administrator's
one-time job, never the app's role.
"""

from datetime import UTC, datetime

from sqlalchemy import Engine, func, insert, select, text

from ragops.db.tables import Base

NOT_COPIED = {"chunks"}
BATCH_SIZE = 1000


class DestinationNotEmptyError(RuntimeError):
    """The destination already holds rows, so copying could mix two databases."""


class RowSecurityError(RuntimeError):
    """The destination's role is filtered by Row-Level Security, so it would see (and copy)
    only part of the data."""


# Refuses a PostgreSQL role that Row-Level Security filters.
def _check_role_sees_every_tenant(destination: Engine) -> None:
    if destination.dialect.name != "postgresql":
        return
    with destination.connect() as connection:
        unfiltered = connection.scalar(
            text("SELECT rolsuper OR rolbypassrls FROM pg_roles WHERE rolname = current_user")
        )
    if not unfiltered:
        raise RowSecurityError(
            "connect as a superuser or a role with BYPASSRLS to copy every tenant's rows"
        )


# A row's values, with SQLite's timezone-less times marked as the UTC they were written in.
def _with_utc_times(row: dict) -> dict:
    fixed = {}
    for name, value in row.items():
        if isinstance(value, datetime) and value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        fixed[name] = value
    return fixed


# Copies every table in foreign-key order and returns how many rows each got. The destination
# must be empty apart from tenants (prepare_database adds the default one), which are merged.
def copy_database(source: Engine, destination: Engine) -> dict[str, int]:
    _check_role_sees_every_tenant(destination)
    tables = [table for table in Base.metadata.sorted_tables if table.name not in NOT_COPIED]
    with destination.connect() as connection:
        for table in tables:
            if table.name == "tenants":
                continue
            if connection.scalar(select(func.count()).select_from(table)) > 0:
                raise DestinationNotEmptyError(f"the destination already has rows in {table.name}")

    copied = {}
    with source.connect() as reading, destination.begin() as writing:
        for table in tables:
            rows = [_with_utc_times(dict(row)) for row in reading.execute(select(table)).mappings()]
            if table.name == "tenants":
                existing = set(writing.scalars(select(table.c.id)).all())
                rows = [row for row in rows if row["id"] not in existing]
            for start in range(0, len(rows), BATCH_SIZE):
                writing.execute(insert(table), rows[start : start + BATCH_SIZE])
            copied[table.name] = len(rows)
    return copied
