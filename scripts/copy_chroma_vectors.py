"""Copies the vectors in Chroma into the pgvector collection, with no embedding calls (M4.2).

    RAGOPS_DATABASE_URL=postgresql+psycopg://... uv run alembic upgrade head
    RAGOPS_DATABASE_URL=postgresql+psycopg://... uv run python scripts/copy_database.py
    RAGOPS_DATABASE_URL=postgresql+psycopg://... \\
        uv run python scripts/copy_chroma_vectors.py --config eval/configs/pgvector-parity.toml

An alternative to scripts/reindex.py for when the embedding cache lacks vectors that Chroma
already holds (chunks indexed before the cache existed): reindex.py would embed them again
and spend quota. This reads each chunk, its text, metadata and vector from the Chroma
collection of the same name and writes them to PostgreSQL unchanged, so a parity run compares
the same vectors in two stores. The documents must already be in the database (copy_database.py),
because the tenant of each chunk comes from there. Only works for the collection the config
names; run it again after a reset, since an existing chunk id is replaced.
"""

import argparse
import sys
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from ragops.config import Settings
from ragops.db.engine import create_db_engine, resolve_database_url
from ragops.db.tables import Document
from ragops.evaluation.runner import load_config, resolve_settings
from ragops.ingestion.pipeline import settings_chunker_id
from ragops.storage.chroma_to_pgvector import copy_chroma_vectors
from ragops.storage.pg_vector_index import PgVectorIndex
from ragops.storage.vector_index import VectorIndex, collection_name


def main() -> int:
    parser = argparse.ArgumentParser(description="Copy Chroma vectors into pgvector.")
    parser.add_argument("--config", type=Path, required=True, help="eval/configs/<name>.toml")
    arguments = parser.parse_args()

    settings = resolve_settings(Settings(), load_config(arguments.config).settings)
    if settings.database_url is None:
        print("Set RAGOPS_DATABASE_URL to the PostgreSQL database to copy into.")
        return 1
    name = collection_name(
        settings.embedding_model, settings.embedding_dimensions, settings_chunker_id(settings)
    )
    source = VectorIndex(settings.data_dir / "chroma", name)
    if source.count() == 0:
        print(f"The Chroma collection {name} is empty or missing; nothing to copy.")
        return 1

    engine = create_db_engine(resolve_database_url(settings.database_url, settings.data_dir))
    destination = PgVectorIndex(engine, name, settings.embedding_dimensions)
    if destination.count() > 0:
        print(f"{name} already holds {destination.count()} chunks in PostgreSQL; copying again")
    with Session(engine) as session:
        tenant_of_document = dict(session.execute(select(Document.id, Document.tenant_id)).all())
    copied = copy_chroma_vectors(source, destination, tenant_of_document)
    print(f"collection {name}: copied {copied} chunks; PostgreSQL now holds {destination.count()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
