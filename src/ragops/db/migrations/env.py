"""Alembic's entry point: runs migrations on a connection.

A caller in Python (prepare_database, tests) passes its own connection. From the command line
("uv run alembic upgrade head") the URL is found by the app's own rule: RAGOPS_DATABASE_URL
from the environment or .env, else the SQLite file under RAGOPS_DATA_DIR. Never alembic.ini.
"""

from logging.config import fileConfig
from pathlib import Path

from alembic import context
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from ragops.db.engine import create_db_engine, resolve_database_url
from ragops.db.tables import Base

config = context.config
target_metadata = Base.metadata


class DatabaseSettings(BaseSettings):
    """Only the two settings a migration needs, so migrating never asks for the Gemini key."""

    model_config = SettingsConfigDict(env_prefix="RAGOPS_", env_file=".env", extra="ignore")

    database_url: SecretStr | None = None
    data_dir: Path = Path("data")


# Applies the migrations on one connection, in one transaction.
def migrate(connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations() -> None:
    connection = config.attributes.get("connection")
    if connection is not None:
        migrate(connection)
        return
    # From the command line, show Alembic's "Running upgrade ..." lines (alembic.ini's logging).
    if config.config_file_name is not None:
        fileConfig(config.config_file_name, disable_existing_loggers=False)
    url = config.get_main_option("sqlalchemy.url")
    if not url:
        settings = DatabaseSettings()
        url = resolve_database_url(settings.database_url, settings.data_dir)
    engine = create_db_engine(url)
    with engine.begin() as own_connection:
        migrate(own_connection)
    engine.dispose()


run_migrations()
