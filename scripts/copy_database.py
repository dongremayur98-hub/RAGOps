"""Copy the local SQLite database into PostgreSQL (M4.2), keeping every id and status.

    RAGOPS_DATABASE_URL=postgresql+psycopg://... uv run alembic upgrade head
    RAGOPS_DATABASE_URL=postgresql+psycopg://... uv run python scripts/copy_database.py

The source is data_dir/ragops.sqlite3 (documents from the Phase 1 registry are imported into it
first, if it has none). The destination is RAGOPS_DATABASE_URL, which must be at the newest
migration and empty. Chunks are not copied: build them with
    scripts/reindex.py --config eval/configs/pgvector-parity.toml
which takes vectors from the embedding cache. No API calls; the source is never changed.
"""

import sys

from ragops.db.copy import copy_database
from ragops.db.documents import import_old_registry
from ragops.db.engine import (
    DatabaseSettings,
    create_db_engine,
    prepare_database,
    resolve_database_url,
)
from ragops.db.tables import DEFAULT_TENANT_ID
from ragops.db.tenancy import tenant_scope


def main() -> int:
    settings = DatabaseSettings()
    if settings.database_url is None:
        print("Set RAGOPS_DATABASE_URL to the PostgreSQL database to copy into.")
        return 1
    source_url = resolve_database_url(None, settings.data_dir)
    destination_url = settings.database_url.get_secret_value()
    if destination_url == source_url:
        print("The destination is the source database; nothing to copy.")
        return 1

    source = create_db_engine(source_url)
    prepare_database(source)
    with tenant_scope(DEFAULT_TENANT_ID):  # the old registry had only the default tenant
        import_old_registry(source, settings.data_dir / "registry.sqlite3")
    destination = create_db_engine(destination_url)
    prepare_database(destination)  # refuses a PostgreSQL schema that isn't current

    copied = copy_database(source, destination)
    for table_name, row_count in copied.items():
        print(f"{table_name}: {row_count} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
