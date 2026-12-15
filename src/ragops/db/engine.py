"""Database connections and migrations.

create_db_engine opens SQLite (the default, a file under data/) or PostgreSQL from a URL.
The schema is created and changed only by Alembic migrations (src/ragops/db/migrations):
- SQLite: prepare_database runs them to the newest revision, since the file is local.
- PostgreSQL: the owner runs "uv run alembic upgrade head" (Phase 5 gives migrations their
  own database role); prepare_database only checks the schema is current, and refuses to
  start otherwise, so the app never runs on a half-migrated database.
"""

from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import Engine, create_engine, event, make_url, select
from sqlalchemy.orm import Session

from ragops.db.tables import DEFAULT_TENANT_ID, Tenant

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


class DatabaseSettings(BaseSettings):
    """Only the settings that locate the database, read like Settings (environment, .env), so
    migrating or copying a database never asks for the Gemini key."""

    model_config = SettingsConfigDict(env_prefix="RAGOPS_", env_file=".env", extra="ignore")

    database_url: SecretStr | None = None
    data_dir: Path = Path("data")


class SchemaNotCurrentError(RuntimeError):
    """The PostgreSQL schema is not at the newest migration."""


# Turns on SQLite's foreign key checks (off by default) and write-ahead logging, which lets
# the API read while the worker writes.
def _configure_sqlite(dbapi_connection, _record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA busy_timeout=5000")
    cursor.close()


# The database URL: the configured one, or a SQLite file under data_dir. The app and the
# "alembic" command both use this rule, so they always open the same database.
def resolve_database_url(configured: SecretStr | None, data_dir: Path) -> str:
    if configured is not None:
        return configured.get_secret_value()
    return f"sqlite:///{data_dir / 'ragops.sqlite3'}"


# Opens a connection pool for the URL. pool_pre_ping replaces connections the server closed.
# A SQLite file's folder is created if it is missing.
def create_db_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        database = make_url(url).database
        if database and database != ":memory:":
            Path(database).parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(url, connect_args={"check_same_thread": False})
        event.listen(engine, "connect", _configure_sqlite)
        return engine
    return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=5)


# Alembic's settings for this package's migrations.
def alembic_config(url: str) -> Config:
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return config


# The newest migration's id, and the database's current one (None when it has none).
def schema_revisions(engine: Engine) -> tuple[str, str | None]:
    head = ScriptDirectory.from_config(alembic_config(str(engine.url))).get_current_head()
    with engine.connect() as connection:
        current = MigrationContext.configure(connection).get_current_revision()
    return head, current


# Runs every migration not yet applied, on the given engine's database.
def upgrade_to_head(engine: Engine) -> None:
    config = alembic_config(engine.url.render_as_string(hide_password=False))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")


# Makes the database ready to use: migrated (SQLite) or checked (PostgreSQL), with the
# default tenant present.
def prepare_database(engine: Engine) -> None:
    if engine.dialect.name == "sqlite":
        upgrade_to_head(engine)
    else:
        head, current = schema_revisions(engine)
        if current != head:
            raise SchemaNotCurrentError(
                f"the database schema is at {current}, not {head}:"
                " run 'uv run alembic upgrade head'"
            )
    ensure_default_tenant(engine)


# Creates the default tenant once.
def ensure_default_tenant(engine: Engine) -> None:
    with Session(engine) as session, session.begin():
        found = session.scalar(select(Tenant.id).where(Tenant.id == DEFAULT_TENANT_ID))
        if found is None:
            session.add(Tenant(id=DEFAULT_TENANT_ID, slug="default", name="Default tenant"))
