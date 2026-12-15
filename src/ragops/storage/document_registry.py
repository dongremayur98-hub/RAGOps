"""The document registry: which documents exist and how far their ingestion got.

It is one SQLite table (stdlib sqlite3, a single file under data/). The registry is the
source of truth; the vector index can always be rebuilt from it and the stored originals.

Two rules are enforced here rather than trusted to callers:
- the same file (same sha256) is one document, however often it is uploaded;
- status only changes along allowed paths, so a document can't jump from "uploaded"
  to "ready" or lose its row before its chunks and file are removed.
"""

import sqlite3
import uuid
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from ragops.models import DocumentRecord, ValidatedFile

STATUSES = (
    "uploaded",
    "parsing",
    "chunking",
    "embedding",
    "indexing",
    "ready",
    "failed",
    "deleting",
)

# For each status, the statuses it may move to next. Any document can fail while it is being
# ingested and can always be deleted, even one stuck mid-ingest after a crash. A failed one
# can be retried, for example when the same file is uploaded again.
ALLOWED_NEXT_STATUSES = {
    "uploaded": {"parsing", "failed", "deleting"},
    "parsing": {"chunking", "failed", "deleting"},
    "chunking": {"embedding", "failed", "deleting"},
    "embedding": {"indexing", "failed", "deleting"},
    "indexing": {"ready", "failed", "deleting"},
    "ready": {"deleting"},
    "failed": {"parsing", "deleting"},
    "deleting": {"deleting"},
}

# The status names are our own constants, so writing them into the SQL text is safe.
_STATUS_LIST_SQL = ", ".join(f"'{status}'" for status in STATUSES)

_CREATE_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    title TEXT,
    sha256 TEXT NOT NULL UNIQUE,
    size_bytes INTEGER NOT NULL,
    page_count INTEGER NOT NULL,
    chunk_count INTEGER,
    status TEXT NOT NULL CHECK (status IN ({_STATUS_LIST_SQL})),
    error_message TEXT,
    parser_version TEXT,
    chunker_id TEXT,
    embedding_model TEXT,
    embedding_dim INTEGER,
    collection_name TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS documents_by_status ON documents (status);
"""


class DocumentNotFoundError(LookupError):
    """No document has this id."""


class InvalidStatusTransitionError(ValueError):
    """The document's current status does not allow this change."""


# The current time in UTC as ISO 8601 text, for example "2026-12-15T10:30:00.123456+00:00".
def _now() -> str:
    return datetime.now(UTC).isoformat()


class DocumentRegistry:
    """Creates, reads, updates and deletes document records in one SQLite file."""

    # Creates the database file, its folder and the table if they don't exist yet.
    def __init__(self, database_path: Path):
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.executescript(_CREATE_TABLE_SQL)

    # Opens a new connection for one operation. Short connections are never shared between
    # threads, which matters because Streamlit runs each user session in its own thread.
    # "with closing(...) as connection, connection:" closes the connection at the end and
    # commits the transaction (or rolls it back if an error was raised).
    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row  # rows can be read by column name
        return connection

    # Registers a validated upload, or returns the existing record if this exact file
    # (same sha256) was uploaded before. created tells the caller which one happened.
    # The insert and the uniqueness check are one statement, so two simultaneous uploads
    # of the same file still give one row.
    def create_or_get(self, filename: str, validated: ValidatedFile) -> tuple[DocumentRecord, bool]:
        now = _now()
        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                "INSERT INTO documents"
                " (id, filename, sha256, size_bytes, page_count, status, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, 'uploaded', ?, ?)"
                " ON CONFLICT (sha256) DO NOTHING",
                [
                    str(uuid.uuid4()),
                    filename,
                    validated.sha256,
                    validated.size_bytes,
                    validated.page_count,
                    now,
                    now,
                ],
            )
            created = cursor.rowcount == 1
            row = connection.execute(
                "SELECT * FROM documents WHERE sha256 = ?", [validated.sha256]
            ).fetchone()
        return DocumentRecord(**dict(row)), created

    # Returns one document, or None if no document has this id.
    def get(self, document_id: str) -> DocumentRecord | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE id = ?", [document_id]
            ).fetchone()
        if row is None:
            return None
        return DocumentRecord(**dict(row))

    # Returns every document, the most recent upload first.
    def list_documents(self) -> list[DocumentRecord]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT * FROM documents ORDER BY created_at DESC, rowid DESC"
            ).fetchall()
        records = []
        for row in rows:
            records.append(DocumentRecord(**dict(row)))
        return records

    # Moves a document to a new status, if its current status allows it. "failed" needs an
    # error_message saying why; every other status clears the old message.
    def update_status(
        self, document_id: str, new_status: str, error_message: str | None = None
    ) -> None:
        if new_status not in ALLOWED_NEXT_STATUSES:
            raise ValueError(f"unknown status {new_status!r}")
        if new_status == "failed" and not error_message:
            raise ValueError("a 'failed' status needs an error_message saying why")
        if new_status != "failed" and error_message is not None:
            raise ValueError("error_message is only stored with the 'failed' status")
        self._change_status(document_id, new_status, {"error_message": error_message})

    # Marks a document ready (only from "indexing") and records how it was ingested.
    def mark_ready(
        self,
        document_id: str,
        *,
        title: str,
        chunk_count: int,
        parser_version: str,
        chunker_id: str,
        embedding_model: str,
        embedding_dim: int,
        collection_name: str,
    ) -> None:
        details = {
            "error_message": None,
            "title": title,
            "chunk_count": chunk_count,
            "parser_version": parser_version,
            "chunker_id": chunker_id,
            "embedding_model": embedding_model,
            "embedding_dim": embedding_dim,
            "collection_name": collection_name,
        }
        self._change_status(document_id, "ready", details)

    # Removes a document's row. This is the last step of a delete, after its chunks and file
    # are gone, so the document must already be marked "deleting". A row that no longer
    # exists is fine, which makes repeating an interrupted delete safe.
    def delete(self, document_id: str) -> None:
        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                "DELETE FROM documents WHERE id = ? AND status = 'deleting'", [document_id]
            )
            deleted_count = cursor.rowcount
        if deleted_count == 0:
            current = self.get(document_id)
            if current is not None:
                raise InvalidStatusTransitionError(
                    f"document {document_id} must be marked 'deleting' before its row is"
                    f" removed (it is '{current.status}')"
                )

    # Changes the status and the given columns in one UPDATE that only matches if the current
    # status allows the change. Checking and changing in one statement means two requests
    # can't both pass the check and then both write.
    def _change_status(self, document_id: str, new_status: str, column_values: dict) -> None:
        statuses_allowed_before = []
        for status, next_statuses in ALLOWED_NEXT_STATUSES.items():
            if new_status in next_statuses:
                statuses_allowed_before.append(status)

        values_to_set = {"status": new_status, **column_values, "updated_at": _now()}
        # Column names come from this module, never from users; values use ? placeholders.
        set_clause = ", ".join(f"{column_name} = ?" for column_name in values_to_set)
        status_placeholders = ", ".join("?" for _ in statuses_allowed_before)
        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                f"UPDATE documents SET {set_clause}"
                f" WHERE id = ? AND status IN ({status_placeholders})",
                [*values_to_set.values(), document_id, *statuses_allowed_before],
            )
            changed_count = cursor.rowcount

        if changed_count == 0:
            current = self.get(document_id)
            if current is None:
                raise DocumentNotFoundError(f"no document with id {document_id}")
            raise InvalidStatusTransitionError(
                f"document {document_id} cannot move from '{current.status}' to '{new_status}'"
            )
