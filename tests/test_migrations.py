"""Tests for the Alembic migrations and ragops.db.engine: the migrations build exactly the
tables the models describe, undo cleanly, and an old PostgreSQL schema stops the app."""

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import inspect

from ragops.db.engine import (
    SchemaNotCurrentError,
    alembic_config,
    prepare_database,
    schema_revisions,
)
from ragops.db.tables import DEFAULT_TENANT_ID, Base, Tenant

# The chunks table exists only on PostgreSQL (with SQLite, chunks live in Chroma).
POSTGRES_ONLY_TABLES = {"chunks"}


# A model change without a migration (or the reverse) shows up as a difference here.
def test_migrations_match_the_models(database_engine):
    is_sqlite = database_engine.dialect.name == "sqlite"

    # Leaves PostgreSQL-only tables out of the comparison on SQLite.
    def include_object(_object, name, type_, _reflected, _compare_to):
        return not (is_sqlite and type_ == "table" and name in POSTGRES_ONLY_TABLES)

    with database_engine.connect() as connection:
        context = MigrationContext.configure(connection, opts={"include_object": include_object})
        differences = compare_metadata(context, Base.metadata)

    assert differences == []
    head, current = schema_revisions(database_engine)
    assert current == head


# Undoing every migration removes every table, so a bad migration can be rolled back.
def test_downgrade_to_base_removes_every_table(database_engine):
    config = alembic_config(database_engine.url.render_as_string(hide_password=False))
    with database_engine.begin() as connection:
        config.attributes["connection"] = connection
        command.downgrade(config, "base")

    remaining = set(inspect(database_engine).get_table_names()) - {"alembic_version"}
    assert remaining == set()


# Preparing twice is harmless, and the default tenant exists exactly once.
def test_prepare_is_repeatable_and_creates_the_default_tenant(database_engine):
    from sqlalchemy.orm import Session

    prepare_database(database_engine)

    with Session(database_engine) as session:
        tenants = session.query(Tenant).all()
    assert [tenant.id for tenant in tenants] == [DEFAULT_TENANT_ID]


# On PostgreSQL the owner migrates by hand; the app refuses a schema that isn't current
# instead of running on half-made tables.
@pytest.mark.postgres
def test_postgres_with_an_old_schema_refuses_to_start(database_engine):
    if database_engine.dialect.name != "postgresql":
        pytest.skip("only PostgreSQL is migrated by hand")
    config = alembic_config(database_engine.url.render_as_string(hide_password=False))
    with database_engine.begin() as connection:
        config.attributes["connection"] = connection
        command.downgrade(config, "base")

    with pytest.raises(SchemaNotCurrentError, match="alembic upgrade head"):
        prepare_database(database_engine)
