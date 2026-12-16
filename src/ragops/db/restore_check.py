"""Proves a backup can be restored (M8.4, ADR-0026): dump a database, restore the dump into a
throwaway database on the same server, and compare what came back.

A backup nobody has restored is a hope. This restores one and checks, table by table, that
every row came back, that the schema is at the same migration, that the pgvector extension and
its indexes exist, and that Row-Level Security is still enabled and forced on every table
(a restore that quietly lost it would show every tenant's rows to the app).

It needs pg_dump and pg_restore of the server's major version or newer, and the right to
CREATE DATABASE. Passwords go to them through the environment, never on a command line.
Nothing from the dump is printed: a failure names the tool and its "error:" line only.
"""

import os
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, make_url

DUMP_TIMEOUT_SECONDS = 1800


class RestoreCheckError(RuntimeError):
    """A tool failed or the server refused a step, so no comparison could be made."""


@dataclass(frozen=True)
class Snapshot:
    """What one database holds, in the terms a restore must preserve."""

    counts: dict[str, int]  # rows per table, over every tenant
    revision: str | None  # the schema migration (alembic_version)
    has_vector_extension: bool
    row_security: dict[str, tuple[bool, bool]]  # tenant table -> (enabled, forced)
    indexes: set[str]


# The pg_dump or pg_restore arguments that locate a server, and the environment that carries
# its password. A URL like postgresql+psycopg://user:password@host:5432/db is accepted.
def connection_arguments(url: str) -> tuple[list[str], dict[str, str]]:
    parsed = make_url(url)
    if not parsed.drivername.startswith("postgresql"):
        raise ValueError("the restore check needs a PostgreSQL URL")
    arguments = []
    if parsed.host:
        arguments += ["--host", parsed.host]
    if parsed.port:
        arguments += ["--port", str(parsed.port)]
    if parsed.username:
        arguments += ["--username", parsed.username]
    environment = dict(os.environ)
    if parsed.password:
        environment["PGPASSWORD"] = parsed.password
    return arguments, environment


# What the database holds. Row-Level Security filters even the table owner, so rows are
# counted once per tenant with that tenant's setting, then added up.
def take_snapshot(engine: Engine) -> Snapshot:
    with engine.connect() as connection:
        tables = connection.execute(
            text(
                "SELECT c.relname,"
                " EXISTS (SELECT 1 FROM pg_attribute a WHERE a.attrelid = c.oid"
                "         AND a.attname = 'tenant_id' AND NOT a.attisdropped),"
                " c.relrowsecurity, c.relforcerowsecurity"
                " FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace"
                " WHERE n.nspname = 'public' AND c.relkind = 'r' ORDER BY c.relname"
            )
        ).all()
        tenant_ids = connection.scalars(text("SELECT id FROM tenants")).all()
        revision = connection.scalar(text("SELECT version_num FROM alembic_version"))
        has_vector = bool(
            connection.scalar(text("SELECT count(*) FROM pg_extension WHERE extname = 'vector'"))
        )
        indexes = set(
            connection.scalars(text("SELECT indexname FROM pg_indexes WHERE schemaname = 'public'"))
        )
    counts = {}
    row_security = {}
    for name, has_tenant_column, enabled, forced in tables:
        quoted = '"' + name.replace('"', '""') + '"'
        if not has_tenant_column:
            with engine.connect() as connection:
                counts[name] = connection.scalar(text(f"SELECT count(*) FROM {quoted}"))
            continue
        row_security[name] = (bool(enabled), bool(forced))
        total = 0
        for tenant_id in tenant_ids:
            with engine.begin() as connection:
                connection.execute(
                    text("SELECT set_config('app.tenant_id', :tenant_id, true)"),
                    {"tenant_id": tenant_id},
                )
                total += connection.scalar(text(f"SELECT count(*) FROM {quoted}"))
        counts[name] = total
    return Snapshot(counts, revision, has_vector, row_security, indexes)


# Everything that differs between the source and the restored database, as plain sentences
# (table names and counts only, never row contents). An empty list means the restore is good.
def find_problems(source: Snapshot, restored: Snapshot) -> list[str]:
    problems = []
    for table, source_count in sorted(source.counts.items()):
        if table not in restored.counts:
            problems.append(f"{table}: missing after the restore")
        elif restored.counts[table] != source_count:
            problems.append(
                f"{table}: {source_count} rows in the source,"
                f" {restored.counts[table]} after the restore"
            )
    if source.revision != restored.revision:
        problems.append(
            f"schema revision {source.revision} in the source, {restored.revision}"
            " after the restore"
        )
    if source.has_vector_extension and not restored.has_vector_extension:
        problems.append("the vector extension is missing after the restore")
    for table, flags in sorted(source.row_security.items()):
        restored_flags = restored.row_security.get(table)
        if restored_flags is not None and restored_flags != flags:
            problems.append(
                f"{table}: row-level security (enabled, forced) is {restored_flags}"
                f" after the restore, {flags} in the source"
            )
    for index in sorted(source.indexes - restored.indexes):
        problems.append(f"index {index} is missing after the restore")
    return problems


# Runs a tool, and on failure raises an error naming it and its "error:" lines only: pg_restore
# can echo the failing statement, which may hold row data.
def _run(command: list[str], environment: dict[str, str]) -> None:
    result = subprocess.run(
        command, env=environment, capture_output=True, text=True, timeout=DUMP_TIMEOUT_SECONDS
    )
    if result.returncode != 0:
        error_lines = [line[:200] for line in result.stderr.splitlines() if "error:" in line]
        raise RestoreCheckError(
            f"{Path(command[0]).name} failed (status {result.returncode}): "
            + ("; ".join(error_lines[:3]) or "no error line")
        )


# Dumps source_url, restores the dump into a new database beside it, compares, and drops the
# new database. Returns the problems found (empty = the backup restores completely) and the
# source's table counts, for the report.
def check_restore(
    source_url: str,
    *,
    pg_dump: str = "pg_dump",
    pg_restore: str = "pg_restore",
    keep_dump: Path | None = None,
) -> tuple[list[str], dict[str, int]]:
    parsed = make_url(source_url)
    arguments, environment = connection_arguments(source_url)
    temporary_name = f"ragops_restore_check_{uuid.uuid4().hex[:8]}"
    restored_url = parsed.set(database=temporary_name).render_as_string(hide_password=False)
    admin = create_engine(source_url, isolation_level="AUTOCOMMIT")
    source_engine = create_engine(source_url)
    restored_engine = None
    database_created = False
    with tempfile.TemporaryDirectory() as folder:
        dump_path = keep_dump or Path(folder) / "backup.dump"
        try:
            source = take_snapshot(source_engine)
            _run(
                [
                    pg_dump,
                    *arguments,
                    "--dbname",
                    parsed.database,
                    "--format=custom",
                    "--no-owner",
                    "--no-privileges",
                    "--file",
                    str(dump_path),
                ],
                environment,
            )
            with admin.connect() as connection:
                connection.execute(text(f'CREATE DATABASE "{temporary_name}"'))
            database_created = True
            _run(
                [
                    pg_restore,
                    *arguments,
                    "--dbname",
                    temporary_name,
                    "--exit-on-error",
                    "--no-owner",
                    "--no-privileges",
                    str(dump_path),
                ],
                environment,
            )
            restored_engine = create_engine(restored_url)
            try:
                restored = take_snapshot(restored_engine)
            except Exception as error:  # an empty or half-restored database
                raise RestoreCheckError(
                    f"the restored database could not be read ({type(error).__name__})"
                ) from error
        finally:
            if restored_engine is not None:
                restored_engine.dispose()
            if database_created:
                with admin.connect() as connection:
                    connection.execute(
                        text(f'DROP DATABASE IF EXISTS "{temporary_name}" WITH (FORCE)')
                    )
            source_engine.dispose()
            admin.dispose()
    return find_problems(source, restored), source.counts
