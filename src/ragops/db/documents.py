"""The document repository: which documents exist and how far their ingestion got.

It replaces the Phase 1 SQLite registry with the same methods and the same rules, stored in
the database tables of ragops.db.tables (SQLite by default, PostgreSQL when configured):
- the same file (same sha256) is one document per tenant, however often it is uploaded;
- status only changes along allowed paths, checked and changed in one UPDATE, so two
  requests can't both pass the check and then both write.

A document's ingestion state lives on its version rows. The first version's id is the
document's id, so ids from before versions existed still work. A new version (M4.3) is
ingested next to the current one; mark_ready switches documents.current_version_id to it in
the same transaction, and the old version is removed afterwards.

A delete is soft first: deleted_at hides the document from lists and retrieval at once, then a
purge job removes its chunks, files and rows.
"""

import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

from sqlalchemy import Engine, delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ragops.db.tables import (
    DEFAULT_TENANT_ID,
    VERSION_STATUSES,
    Document,
    DocumentVersion,
    iso_utc,
    utc_now,
)
from ragops.models import DocumentRecord, ValidatedFile

STATUSES = VERSION_STATUSES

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


class DocumentNotFoundError(LookupError):
    """No document has this id."""


class InvalidStatusTransitionError(ValueError):
    """The document's current status does not allow this change."""


# Optional times as ISO text.
def _iso_or_none(moment: datetime | None) -> str | None:
    return None if moment is None else iso_utc(moment)


# The record callers see: the document joined with one of its versions.
def _record(document: Document, version: DocumentVersion) -> DocumentRecord:
    return DocumentRecord(
        id=document.id,
        filename=version.filename,
        title=document.title,
        sha256=version.sha256,
        size_bytes=version.size_bytes,
        page_count=version.page_count,
        chunk_count=version.chunk_count,
        status=version.status,
        error_message=version.error_message,
        parser_version=version.parser_version,
        chunker_id=version.chunker_id,
        embedding_model=version.embedding_model,
        embedding_dim=version.embedding_dim,
        collection_name=version.collection_name,
        created_at=iso_utc(document.created_at),
        updated_at=iso_utc(version.updated_at),
        version_id=version.id,
        version_no=version.version_no,
        current_version_id=document.current_version_id,
        deleted_at=_iso_or_none(document.deleted_at),
    )


# Documents joined with every one of their versions, for the rows the where-clause selects.
def _documents_with_versions(*where):
    return (
        select(Document, DocumentVersion)
        .join(DocumentVersion, DocumentVersion.document_id == Document.id)
        .where(Document.tenant_id == DEFAULT_TENANT_ID, *where)
    )


# Each document with its newest version, for the documents the where-clause selects.
def _documents_with_latest_version(*where):
    newest = (
        select(
            DocumentVersion.document_id,
            func.max(DocumentVersion.version_no).label("version_no"),
        )
        .group_by(DocumentVersion.document_id)
        .subquery()
    )
    return (
        select(Document, DocumentVersion)
        .join(newest, newest.c.document_id == Document.id)
        .join(
            DocumentVersion,
            (DocumentVersion.document_id == Document.id)
            & (DocumentVersion.version_no == newest.c.version_no),
        )
        .where(Document.tenant_id == DEFAULT_TENANT_ID, *where)
    )


class DocumentRepository:
    """Creates, reads, updates and deletes document records in the database."""

    # engine: a SQLAlchemy engine whose schema prepare_database has made current.
    def __init__(self, engine: Engine):
        self.engine = engine

    # Registers a validated upload, or returns the existing record if this exact file
    # (same sha256) was uploaded before. created tells the caller which one happened.
    # The unique (tenant, sha256) constraint decides a race: the second insert fails and
    # reads the first one's row.
    def create_or_get(self, filename: str, validated: ValidatedFile) -> tuple[DocumentRecord, bool]:
        document_id = str(uuid.uuid4())
        now = utc_now()
        try:
            with Session(self.engine) as session, session.begin():
                session.add(
                    Document(
                        id=document_id, tenant_id=DEFAULT_TENANT_ID, created_at=now, updated_at=now
                    )
                )
                session.flush()  # the document row must exist before its version points at it
                session.add(
                    DocumentVersion(
                        id=document_id,
                        document_id=document_id,
                        tenant_id=DEFAULT_TENANT_ID,
                        version_no=1,
                        filename=filename,
                        sha256=validated.sha256,
                        size_bytes=validated.size_bytes,
                        page_count=validated.page_count,
                        status="uploaded",
                        created_at=now,
                        updated_at=now,
                    )
                )
            created = True
            insert_error = None
        except IntegrityError as error:
            created = False
            insert_error = error
        return self._by_sha256(validated.sha256, insert_error), created

    # Registers an upload as the next version of an existing document. The same file already
    # stored (as this or any document's version) is returned instead, with created False.
    def add_version(
        self, document_id: str, filename: str, validated: ValidatedFile
    ) -> tuple[DocumentRecord, bool]:
        version_id = str(uuid.uuid4())
        now = utc_now()
        try:
            with Session(self.engine) as session, session.begin():
                document = session.get(Document, document_id)
                if document is None or document.deleted_at is not None:
                    raise DocumentNotFoundError(f"no document with id {document_id}")
                newest = session.scalar(
                    select(func.max(DocumentVersion.version_no)).where(
                        DocumentVersion.document_id == document_id
                    )
                )
                session.add(
                    DocumentVersion(
                        id=version_id,
                        document_id=document_id,
                        tenant_id=DEFAULT_TENANT_ID,
                        version_no=(newest or 0) + 1,
                        filename=filename,
                        sha256=validated.sha256,
                        size_bytes=validated.size_bytes,
                        page_count=validated.page_count,
                        status="uploaded",
                        created_at=now,
                        updated_at=now,
                    )
                )
            created = True
            insert_error = None
        except IntegrityError as error:
            created = False
            insert_error = error
        return self._by_sha256(validated.sha256, insert_error), created

    # The document and version holding this file. insert_error is raised when there is none:
    # an insert failed for another reason than a duplicate file.
    def _by_sha256(self, sha256: str, insert_error: Exception | None) -> DocumentRecord:
        with Session(self.engine) as session:
            row = session.execute(
                _documents_with_versions(DocumentVersion.sha256 == sha256)
            ).first()
        if row is None:
            raise insert_error or DocumentNotFoundError(f"no version holds file {sha256}")
        return _record(row.Document, row.DocumentVersion)

    # One version with its document, or None if no version has this id.
    def get_version(self, version_id: str) -> DocumentRecord | None:
        with Session(self.engine) as session:
            row = session.execute(
                _documents_with_versions(DocumentVersion.id == version_id)
            ).first()
            if row is None:
                return None
            return _record(row.Document, row.DocumentVersion)

    # The ids of every version of a document, oldest first.
    def version_ids(self, document_id: str) -> list[str]:
        with Session(self.engine) as session:
            return list(
                session.scalars(
                    select(DocumentVersion.id)
                    .where(DocumentVersion.document_id == document_id)
                    .order_by(DocumentVersion.version_no)
                ).all()
            )

    # The versions older than the current one, which a newer ready version replaced.
    def superseded_version_ids(self, document_id: str) -> list[str]:
        with Session(self.engine) as session:
            current_no = session.scalar(
                select(DocumentVersion.version_no)
                .join(Document, Document.current_version_id == DocumentVersion.id)
                .where(Document.id == document_id)
            )
            if current_no is None:
                return []
            return list(
                session.scalars(
                    select(DocumentVersion.id)
                    .where(
                        DocumentVersion.document_id == document_id,
                        DocumentVersion.version_no < current_no,
                    )
                    .order_by(DocumentVersion.version_no)
                ).all()
            )

    # Hides a document from lists and retrieval at once; a purge job removes it later.
    # Deleting a deleted document again changes nothing.
    def soft_delete(self, document_id: str) -> None:
        with Session(self.engine) as session, session.begin():
            document = session.get(Document, document_id)
            if document is None:
                raise DocumentNotFoundError(f"no document with id {document_id}")
            if document.deleted_at is None:
                document.deleted_at = utc_now()
                document.updated_at = utc_now()

    # Removes one old version's row, after its chunks and file are gone. It must be marked
    # "deleting" and must not be the current version. A row already gone is fine.
    def delete_version(self, version_id: str) -> None:
        with Session(self.engine) as session, session.begin():
            version = session.get(DocumentVersion, version_id)
            if version is None:
                return
            document = session.get(Document, version.document_id)
            if document.current_version_id == version_id or version.status != "deleting":
                raise InvalidStatusTransitionError(
                    f"version {version_id} must be marked 'deleting' and not be current before"
                    " its row is removed"
                )
            session.delete(version)

    # Returns one document with its newest version, or None if no document has this id.
    # A document being deleted is still returned, with deleted_at set.
    def get(self, document_id: str) -> DocumentRecord | None:
        with Session(self.engine) as session:
            row = session.execute(
                _documents_with_latest_version(Document.id == document_id)
            ).first()
            if row is None:
                return None
            return _record(row.Document, row.DocumentVersion)

    # Returns every document not being deleted, the most recent upload first.
    def list_documents(self) -> list[DocumentRecord]:
        with Session(self.engine) as session:
            rows = session.execute(
                _documents_with_latest_version(Document.deleted_at.is_(None)).order_by(
                    Document.created_at.desc(), Document.id.desc()
                )
            ).all()
            records = []
            for row in rows:
                records.append(_record(row.Document, row.DocumentVersion))
            return records

    # Moves a version to a new status, if its current status allows it. "failed" needs an
    # error_message saying why; every other status clears the old message.
    def update_status(
        self, version_id: str, new_status: str, error_message: str | None = None
    ) -> None:
        if new_status not in ALLOWED_NEXT_STATUSES:
            raise ValueError(f"unknown status {new_status!r}")
        if new_status == "failed" and not error_message:
            raise ValueError("a 'failed' status needs an error_message saying why")
        if new_status != "failed" and error_message is not None:
            raise ValueError("error_message is only stored with the 'failed' status")
        with Session(self.engine) as session, session.begin():
            self._change_status(session, version_id, new_status, {"error_message": error_message})

    # Marks a version ready (only from "indexing"), records how it was ingested and makes it
    # the document's current version, all in one transaction.
    def mark_ready(
        self,
        version_id: str,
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
            "chunk_count": chunk_count,
            "parser_version": parser_version,
            "chunker_id": chunker_id,
            "embedding_model": embedding_model,
            "embedding_dim": embedding_dim,
            "collection_name": collection_name,
            "ready_at": utc_now(),
        }
        with Session(self.engine) as session, session.begin():
            self._change_status(session, version_id, "ready", details)
            document_id = session.scalar(
                select(DocumentVersion.document_id).where(DocumentVersion.id == version_id)
            )
            session.execute(
                update(Document)
                .where(Document.id == document_id)
                .values(title=title, current_version_id=version_id, updated_at=utc_now())
            )

    # Removes a document's rows. This is the last step of a delete, after its chunks and file
    # are gone, so the document must already be marked "deleting". A document that no longer
    # exists is fine, which makes repeating an interrupted delete safe.
    def delete(self, document_id: str) -> None:
        with Session(self.engine) as session, session.begin():
            statuses = session.scalars(
                select(DocumentVersion.status).where(DocumentVersion.document_id == document_id)
            ).all()
            for status in statuses:
                if status != "deleting":
                    raise InvalidStatusTransitionError(
                        f"document {document_id} must be marked 'deleting' before its rows are"
                        f" removed (it is '{status}')"
                    )
            session.execute(
                delete(DocumentVersion).where(DocumentVersion.document_id == document_id)
            )
            session.execute(delete(Document).where(Document.id == document_id))

    # Changes the status and the given columns in one UPDATE that only matches if the current
    # status allows the change, inside the caller's transaction.
    def _change_status(
        self, session: Session, version_id: str, new_status: str, column_values: dict
    ) -> None:
        statuses_allowed_before = []
        for status, next_statuses in ALLOWED_NEXT_STATUSES.items():
            if new_status in next_statuses:
                statuses_allowed_before.append(status)

        result = session.execute(
            update(DocumentVersion)
            .where(
                DocumentVersion.id == version_id,
                DocumentVersion.status.in_(statuses_allowed_before),
            )
            .values(status=new_status, **column_values, updated_at=utc_now())
        )
        if result.rowcount == 1:
            return
        current = session.scalar(
            select(DocumentVersion.status).where(DocumentVersion.id == version_id)
        )
        if current is None:
            raise DocumentNotFoundError(f"no document with id {version_id}")
        raise InvalidStatusTransitionError(
            f"document {version_id} cannot move from '{current}' to '{new_status}'"
        )


# Copies the Phase 1 registry file (data/registry.sqlite3) into the database, keeping every
# id, status and time, so documents already indexed in Chroma stay listed. It runs only while
# the database has no documents, and leaves the old file in place. Returns how many were copied.
def import_old_registry(engine: Engine, registry_path: Path) -> int:
    if not registry_path.exists():
        return 0
    with Session(engine) as session:
        if session.scalar(select(func.count()).select_from(Document)) > 0:
            return 0
    # mode=ro opens the old file read-only, so the import can never change it.
    connection = sqlite3.connect(f"file:{registry_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute("SELECT * FROM documents ORDER BY created_at").fetchall()
    finally:
        connection.close()

    with Session(engine) as session, session.begin():
        for row in rows:
            created_at = datetime.fromisoformat(row["created_at"])
            updated_at = datetime.fromisoformat(row["updated_at"])
            is_ready = row["status"] == "ready"
            session.add(
                Document(
                    id=row["id"],
                    tenant_id=DEFAULT_TENANT_ID,
                    title=row["title"],
                    current_version_id=row["id"] if is_ready else None,
                    created_at=created_at,
                    updated_at=updated_at,
                )
            )
            session.flush()
            session.add(
                DocumentVersion(
                    id=row["id"],
                    document_id=row["id"],
                    tenant_id=DEFAULT_TENANT_ID,
                    version_no=1,
                    filename=row["filename"],
                    sha256=row["sha256"],
                    size_bytes=row["size_bytes"],
                    page_count=row["page_count"],
                    chunk_count=row["chunk_count"],
                    status=row["status"],
                    error_message=row["error_message"],
                    parser_version=row["parser_version"],
                    chunker_id=row["chunker_id"],
                    embedding_model=row["embedding_model"],
                    embedding_dim=row["embedding_dim"],
                    collection_name=row["collection_name"],
                    created_at=created_at,
                    updated_at=updated_at,
                    ready_at=updated_at if is_ready else None,
                )
            )
    return len(rows)
