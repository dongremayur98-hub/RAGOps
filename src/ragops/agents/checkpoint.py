"""Where a paused agent run is kept (M7.3 part 2, ADR-0028).

A checkpoint holds the graph's state at a pause. Only the front graph is checkpointed and it
never reads a document, so the state is the question, the sub-questions and counters: text of
the user's, none of the documents'. The serializer is strict on top of that: it refuses to
load any type but LangGraph's own safe ones, so a future change that puts a dataclass (a
chunk, an answer) into the front state fails loudly instead of silently storing it.

Locally the checkpoints live in their own SQLite file; with PostgreSQL they live in the
tables LangGraph's saver creates. Those tables have no tenant_id, so they are reached only
through a random thread id that `pending_clarifications` (row-level security) hands to its
owner.
"""

import sqlite3
import sys
from pathlib import Path

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from ragops.config import Settings


# Only LangGraph's built-in safe types may be loaded; [] adds no others.
def strict_serializer() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=[])


# A saver in its own SQLite file. check_same_thread=False because the API serves requests
# from a thread pool; SqliteSaver guards its connection with a lock.
def sqlite_checkpointer(path: Path) -> SqliteSaver:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, check_same_thread=False)
    return SqliteSaver(connection, serde=strict_serializer())


# A saver on the PostgreSQL database (autocommit and dict rows, as the saver requires). The
# tables must exist: run `python -m ragops.agents.checkpoint setup` once as the database
# owner, because the app's own role may not create tables.
def postgres_checkpointer(database_url: str):
    import psycopg
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row

    plain_url = database_url.replace("postgresql+psycopg://", "postgresql://", 1)
    connection = psycopg.connect(plain_url, autocommit=True, row_factory=dict_row)
    return PostgresSaver(connection, serde=strict_serializer())


# The saver for these settings: PostgreSQL with pgvector, SQLite otherwise.
def build_checkpointer(settings: Settings, database_url: str):
    if settings.vector_store == "pgvector":
        return postgres_checkpointer(database_url)
    return sqlite_checkpointer(settings.data_dir / "checkpoints.sqlite3")


def main(argv: list[str]) -> int:
    from ragops.db.engine import DatabaseSettings, resolve_database_url

    if argv != ["setup"]:
        print("usage: python -m ragops.agents.checkpoint setup", file=sys.stderr)
        return 2
    settings = DatabaseSettings()
    url = resolve_database_url(settings.database_url, settings.data_dir)
    if not url.startswith("postgresql"):
        print("setup is only needed for PostgreSQL; SQLite creates its file itself.")
        return 0
    postgres_checkpointer(url).setup()
    print("checkpoint tables are ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
