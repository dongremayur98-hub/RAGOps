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

Who may see a document (M5.3): its owner (the uploader), the tenant's admins, and the users,
groups and tenants it is granted to (document_acl). list_documents, readable_document_ids and
permission take the caller's AccessContext and filter in SQL. The other methods take ids the
system already holds (a job's version, a document the service checked) and do not filter by
tenant; on PostgreSQL, Row-Level Security limits them to the scope's tenant anyway.
"""

import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

from sqlalchemy import Engine, and_, delete, exists, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ragops.auth.access import AccessContext
from ragops.db.tables import (
    DEFAULT_TENANT_ID,
    VERSION_STATUSES,
    Document,
    DocumentAcl,
    DocumentVersion,
    iso_utc,
    utc_now,
)
from ragops.models import AclEntry, DocumentRecord, ValidatedFile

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
        tenant_id=document.tenant_id,
        owner_user_id=document.owner_user_id,
    )


# A where-clause for the documents this caller may read (permissions ("read", "write")) or
# write (("write",)): an admin every document of their tenant; anyone else the documents
# they own and those granted to them, to one of their groups or to their whole tenant.
def _allowed(access: AccessContext, permissions: tuple[str, ...]):
    in_tenant = Document.tenant_id == access.tenant_id
    if access.has_role("admin"):
        return in_tenant
    principals = [
        and_(DocumentAcl.principal_type == "user", DocumentAcl.principal_id == access.user_id),
        and_(DocumentAcl.principal_type == "tenant", DocumentAcl.principal_id == access.tenant_id),
    ]
    if access.group_ids:
        principals.append(
            and_(
                DocumentAcl.principal_type == "group",
                DocumentAcl.principal_id.in_(sorted(access.group_ids)),
            )
        )
    granted = exists().where(
        DocumentAcl.document_id == Document.id,
        DocumentAcl.tenant_id == access.tenant_id,
        DocumentAcl.permission.in_(permissions),
        or_(*principals),
    )
    return and_(in_tenant, or_(Document.owner_user_id == access.user_id, granted))


READ = ("read", "write")
WRITE = ("write",)


# Documents joined with every one of their versions, for the rows the where-clause selects.
def _documents_with_versions(*where):
    return (
        select(Document, DocumentVersion)
        .join(DocumentVersion, DocumentVersion.document_id == Document.id)
        .where(*where)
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
        .where(*where)
    )


class DocumentRepository:
    """Creates, reads, updates and deletes document records in the database."""

    # engine: a SQLAlchemy engine whose schema prepare_database has made current.
    def __init__(self, engine: Engine):
        self.engine = engine

    # Registers a validated upload in the owner's tenant, owned by them, or returns the
    # existing record if this exact file (same sha256) was uploaded to the tenant before.
    # created tells the caller which one happened. The unique (tenant, sha256) constraint
    # decides a race: the second insert fails and reads the first one's row.
    def create_or_get(
        self, filename: str, validated: ValidatedFile, owner: AccessContext
    ) -> tuple[DocumentRecord, bool]:
        document_id = str(uuid.uuid4())
        now = utc_now()
        try:
            with Session(self.engine) as session, session.begin():
                session.add(
                    Document(
                        id=document_id,
                        tenant_id=owner.tenant_id,
                        owner_user_id=owner.user_id,
                        created_at=now,
                        updated_at=now,
                    )
                )
                session.flush()  # the document row must exist before its version points at it
                session.add(
                    DocumentVersion(
                        id=document_id,
                        document_id=document_id,
                        tenant_id=owner.tenant_id,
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
        return self._by_sha256(owner.tenant_id, validated.sha256, insert_error), created

    # Registers an upload as the next version of an existing document. The same file already
    # stored (as this or any document's version) is returned instead, with created False.
    def add_version(
        self, document_id: str, filename: str, validated: ValidatedFile
    ) -> tuple[DocumentRecord, bool]:
        version_id = str(uuid.uuid4())
        now = utc_now()
        tenant_id = None
        try:
            with Session(self.engine) as session, session.begin():
                document = session.get(Document, document_id)
                if document is None or document.deleted_at is not None:
                    raise DocumentNotFoundError(f"no document with id {document_id}")
                tenant_id = document.tenant_id
                newest = session.scalar(
                    select(func.max(DocumentVersion.version_no)).where(
                        DocumentVersion.document_id == document_id
                    )
                )
                session.add(
                    DocumentVersion(
                        id=version_id,
                        document_id=document_id,
                        tenant_id=tenant_id,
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
        return self._by_sha256(tenant_id, validated.sha256, insert_error), created

    # The tenant's document and version holding this file. insert_error is raised when there
    # is none: an insert failed for another reason than a duplicate file.
    def _by_sha256(
        self, tenant_id: str, sha256: str, insert_error: Exception | None
    ) -> DocumentRecord:
        with Session(self.engine) as session:
            row = session.execute(
                _documents_with_versions(
                    DocumentVersion.sha256 == sha256, DocumentVersion.tenant_id == tenant_id
                )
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

    # The documents this caller may read and that are not being deleted, the most recent
    # upload first, each with its newest version (ready or not).
    def list_documents(self, access: AccessContext) -> list[DocumentRecord]:
        with Session(self.engine) as session:
            rows = session.execute(
                _documents_with_latest_version(
                    Document.deleted_at.is_(None), _allowed(access, READ)
                ).order_by(Document.created_at.desc(), Document.id.desc())
            ).all()
            records = []
            for row in rows:
                records.append(_record(row.Document, row.DocumentVersion))
            return records

    # The ids of the documents retrieval may search for this caller: readable, ready (they
    # have a current version) and not being deleted; only those in requested, when given.
    # shortcut: the ids go to the chunk index as one list, fine for thousands of documents
    # per user; past that, join the grants inside the pgvector query instead.
    def readable_document_ids(
        self, access: AccessContext, requested: list[str] | None = None
    ) -> frozenset[str]:
        return frozenset(self.readable_versions(access, requested))

    # The same documents, each with the id of its current version (the answer cache's key
    # changes when a version, a permission or a deletion does).
    def readable_versions(
        self, access: AccessContext, requested: list[str] | None = None
    ) -> dict[str, str]:
        query = select(Document.id, Document.current_version_id).where(
            _allowed(access, READ),
            Document.deleted_at.is_(None),
            Document.current_version_id.is_not(None),
        )
        if requested is not None:
            query = query.where(Document.id.in_(list(requested)))
        with Session(self.engine) as session:
            return {document_id: version_id for document_id, version_id in session.execute(query)}

    # What this caller may do with a document: "write", "read", or None when they may not
    # see it at all (another tenant's, not shared with them, unknown, or deleted unless
    # include_deleted). Changing a document also needs the editor role, which the caller checks.
    def permission(
        self, access: AccessContext, document_id: str, include_deleted: bool = False
    ) -> str | None:
        visible = [Document.id == document_id]
        if not include_deleted:
            visible.append(Document.deleted_at.is_(None))
        with Session(self.engine) as session:
            if session.scalar(select(Document.id).where(*visible, _allowed(access, READ))) is None:
                return None
            writable = session.scalar(select(Document.id).where(*visible, _allowed(access, WRITE)))
        return "read" if writable is None else "write"

    # A document's grants, in a stable order. The owner and the admins need none.
    def acl(self, document_id: str) -> list[AclEntry]:
        with Session(self.engine) as session:
            rows = session.scalars(
                select(DocumentAcl)
                .where(DocumentAcl.document_id == document_id)
                .order_by(
                    DocumentAcl.principal_type, DocumentAcl.principal_id, DocumentAcl.permission
                )
            ).all()
            return [AclEntry(row.principal_type, row.principal_id, row.permission) for row in rows]

    # Replaces a document's grants with these, in one transaction.
    def replace_acl(self, document_id: str, entries: list[AclEntry]) -> None:
        with Session(self.engine) as session, session.begin():
            document = session.get(Document, document_id)
            if document is None or document.deleted_at is not None:
                raise DocumentNotFoundError(f"no document with id {document_id}")
            session.execute(delete(DocumentAcl).where(DocumentAcl.document_id == document_id))
            for entry in set(entries):
                session.add(
                    DocumentAcl(
                        document_id=document_id,
                        tenant_id=document.tenant_id,
                        principal_type=entry.principal_type,
                        principal_id=entry.principal_id,
                        permission=entry.permission,
                    )
                )

    # Adds one grant, unless the document already has it.
    def grant(self, document_id: str, entry: AclEntry) -> None:
        with Session(self.engine) as session, session.begin():
            document = session.get(Document, document_id)
            if document is None:
                raise DocumentNotFoundError(f"no document with id {document_id}")
            session.merge(
                DocumentAcl(
                    document_id=document_id,
                    tenant_id=document.tenant_id,
                    principal_type=entry.principal_type,
                    principal_id=entry.principal_id,
                    permission=entry.permission,
                )
            )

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
