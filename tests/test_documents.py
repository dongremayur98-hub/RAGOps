"""Tests for ragops.db.documents: dedup, status rules, safe deletion and the old-registry import.
They run on SQLite, and on PostgreSQL too when RAGOPS_TEST_DATABASE_URL is set (CI)."""

import sqlite3

import pytest
from sqlalchemy.orm import Session

from ragops.auth.access import operator_access
from ragops.db.documents import (
    STATUSES,
    DocumentNotFoundError,
    DocumentRepository,
    InvalidStatusTransitionError,
    import_old_registry,
)
from ragops.db.engine import create_db_engine, prepare_database
from ragops.db.tables import Document
from ragops.models import ValidatedFile

OPERATOR = operator_access()

STAGES_BEFORE_READY = ["parsing", "chunking", "embedding", "indexing"]
READY_DETAILS = {
    "title": "Leave Policy",
    "chunk_count": 42,
    "parser_version": "pymupdf-2.2",
    "chunker_id": "sentence-512-64",
    "embedding_model": "gemini-embedding-2",
    "embedding_dim": 768,
    "collection_name": "chunks__gemini-embedding-2__768__sentence-512-64",
}


@pytest.fixture
def registry(database_engine):
    return DocumentRepository(database_engine)


# Builds the result of a successful upload validation; sha decides whether two are the same file.
def make_validated(sha="a" * 64):
    return ValidatedFile(sha256=sha, size_bytes=1234, page_count=20)


# Moves a new document through valid steps until it has the wanted status.
def move_to(registry, document_id, target_status):
    if target_status == "uploaded":
        return
    if target_status == "failed":
        registry.update_status(document_id, "failed", error_message="parse error")
        return
    if target_status == "deleting":
        registry.update_status(document_id, "deleting")
        return
    for stage in STAGES_BEFORE_READY:
        registry.update_status(document_id, stage)
        if stage == target_status:
            return
    registry.mark_ready(document_id, **READY_DETAILS)


# A new upload starts as "uploaded", with only the facts known at upload time filled in.
def test_create_returns_an_uploaded_record(registry):
    record, created = registry.create_or_get("leave.pdf", make_validated(), OPERATOR)

    assert created is True
    assert record.status == "uploaded"
    assert record.filename == "leave.pdf"
    assert record.sha256 == "a" * 64
    assert record.size_bytes == 1234
    assert record.page_count == 20
    assert record.title is None
    assert record.chunk_count is None
    assert record.created_at.endswith("+00:00")
    assert record.updated_at


# The same file uploaded again gives back the existing row, even while the first is mid-ingest.
def test_same_file_twice_gives_the_same_row(registry):
    first, _ = registry.create_or_get("leave.pdf", make_validated(), OPERATOR)
    registry.update_status(first.id, "parsing")

    second, created = registry.create_or_get("copy-of-leave.pdf", make_validated(), OPERATOR)

    assert created is False
    assert second.id == first.id
    assert second.status == "parsing"
    assert len(registry.list_documents(OPERATOR)) == 1


# Looking up an id that was never created returns None instead of raising.
def test_get_unknown_id_returns_none(registry):
    assert registry.get("no-such-id") is None


# The document list shows the most recent upload first.
def test_list_is_newest_first(registry):
    older, _ = registry.create_or_get("older.pdf", make_validated("a" * 64), OPERATOR)
    newer, _ = registry.create_or_get("newer.pdf", make_validated("b" * 64), OPERATOR)

    listed_ids = [record.id for record in registry.list_documents(OPERATOR)]

    assert listed_ids == [newer.id, older.id]


# The normal path: every stage in order, then ready with the ingestion details stored.
def test_full_walk_to_ready_records_details(registry):
    record, _ = registry.create_or_get("leave.pdf", make_validated(), OPERATOR)

    move_to(registry, record.id, "ready")

    ready = registry.get(record.id)
    assert ready.status == "ready"
    for field_name, value in READY_DETAILS.items():
        assert getattr(ready, field_name) == value
    assert ready.updated_at >= ready.created_at


# Becoming ready makes the version the one retrieval uses, in the same transaction.
def test_ready_switches_the_current_version(registry, database_engine):
    record, _ = registry.create_or_get("leave.pdf", make_validated(), OPERATOR)
    with Session(database_engine) as session:
        assert session.get(Document, record.id).current_version_id is None

    move_to(registry, record.id, "ready")

    with Session(database_engine) as session:
        assert session.get(Document, record.id).current_version_id == record.id


# Skipping stages or going backwards is refused.
def test_invalid_transitions_raise(registry):
    skipping, _ = registry.create_or_get("a.pdf", make_validated("a" * 64), OPERATOR)
    with pytest.raises(InvalidStatusTransitionError):
        registry.update_status(skipping.id, "ready")
    with pytest.raises(InvalidStatusTransitionError):
        registry.mark_ready(skipping.id, **READY_DETAILS)

    finished, _ = registry.create_or_get("b.pdf", make_validated("b" * 64), OPERATOR)
    move_to(registry, finished.id, "ready")
    with pytest.raises(InvalidStatusTransitionError):
        registry.update_status(finished.id, "parsing")


# A status that does not exist is a programming error, reported as such.
def test_unknown_status_raises(registry):
    record, _ = registry.create_or_get("leave.pdf", make_validated(), OPERATOR)

    with pytest.raises(ValueError, match="unknown status"):
        registry.update_status(record.id, "done")


# Updating a document that does not exist says so, instead of blaming the transition.
def test_update_unknown_document_raises_not_found(registry):
    with pytest.raises(DocumentNotFoundError):
        registry.update_status("no-such-id", "parsing")


# A failure must say why; retrying (failed -> parsing) clears the old message.
def test_failed_needs_a_message_and_retry_clears_it(registry):
    record, _ = registry.create_or_get("leave.pdf", make_validated(), OPERATOR)

    with pytest.raises(ValueError, match="error_message"):
        registry.update_status(record.id, "failed")
    registry.update_status(record.id, "failed", error_message="parse error")
    assert registry.get(record.id).error_message == "parse error"

    registry.update_status(record.id, "parsing")
    assert registry.get(record.id).error_message is None


# The rows are the last thing removed, after the chunks and the file, so they can only be
# deleted once the document is marked "deleting". Deleting twice is safe.
def test_delete_requires_deleting_status_and_is_safe_to_repeat(registry):
    record, _ = registry.create_or_get("leave.pdf", make_validated(), OPERATOR)

    with pytest.raises(InvalidStatusTransitionError):
        registry.delete(record.id)

    registry.update_status(record.id, "deleting")
    registry.delete(record.id)
    registry.delete(record.id)
    assert registry.get(record.id) is None


# Any document can be deleted, even one stuck mid-ingest after a crash.
@pytest.mark.parametrize("status", STATUSES)
def test_any_status_can_move_to_deleting(registry, status):
    record, _ = registry.create_or_get("leave.pdf", make_validated(), OPERATOR)
    move_to(registry, record.id, status)

    registry.update_status(record.id, "deleting")

    assert registry.get(record.id).status == "deleting"


# The database is a file on disk, so its rows are still there after a restart.
def test_records_survive_a_new_engine_on_the_same_file(tmp_path):
    url = f"sqlite:///{tmp_path / 'ragops.sqlite3'}"
    first_engine = create_db_engine(url)
    prepare_database(first_engine)
    record, _ = DocumentRepository(first_engine).create_or_get(
        "leave.pdf", make_validated(), OPERATOR
    )
    first_engine.dispose()

    reopened = create_db_engine(url)
    prepare_database(reopened)

    assert DocumentRepository(reopened).get(record.id) == record


# The Phase 1 registry table, frozen here so the import can be tested after its module is gone.
OLD_REGISTRY_SQL = """
CREATE TABLE documents (
    id TEXT PRIMARY KEY, filename TEXT NOT NULL, title TEXT, sha256 TEXT NOT NULL UNIQUE,
    size_bytes INTEGER NOT NULL, page_count INTEGER NOT NULL, chunk_count INTEGER,
    status TEXT NOT NULL, error_message TEXT, parser_version TEXT, chunker_id TEXT,
    embedding_model TEXT, embedding_dim INTEGER, collection_name TEXT,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
"""


# Writes an old registry file with one ready and one failed document.
def write_old_registry(path):
    connection = sqlite3.connect(path)
    connection.executescript(OLD_REGISTRY_SQL)
    connection.execute(
        "INSERT INTO documents VALUES (?, ?, ?, ?, 1000, 12, 30, 'ready', NULL, 'pymupdf-2.2',"
        " 'sentence-512-64', 'gemini-embedding-2', 768, 'chunks__x', ?, ?)",
        [
            "11111111-1111-4111-8111-111111111111",
            "leave.pdf",
            "Leave Policy",
            "a" * 64,
            "2026-12-14T10:00:00+00:00",
            "2026-12-14T10:05:00+00:00",
        ],
    )
    connection.execute(
        "INSERT INTO documents VALUES (?, 'big.pdf', NULL, ?, 9000, 80, NULL, 'failed',"
        " 'quota', NULL, NULL, NULL, NULL, NULL, ?, ?)",
        [
            "22222222-2222-4222-8222-222222222222",
            "b" * 64,
            "2026-12-15T09:00:00+00:00",
            "2026-12-15T09:01:00+00:00",
        ],
    )
    connection.commit()
    connection.close()


# Documents indexed before the database existed keep their ids, statuses and times, so their
# chunks in Chroma stay listed; the old file is left untouched.
def test_import_copies_the_old_registry_once(database_engine, tmp_path):
    old_path = tmp_path / "registry.sqlite3"
    write_old_registry(old_path)
    old_bytes = old_path.read_bytes()

    assert import_old_registry(database_engine, old_path) == 2
    assert import_old_registry(database_engine, old_path) == 0

    registry = DocumentRepository(database_engine)
    ready = registry.get("11111111-1111-4111-8111-111111111111")
    assert ready.status == "ready"
    assert ready.title == "Leave Policy"
    assert ready.chunk_count == 30
    assert ready.created_at == "2026-12-14T10:00:00+00:00"
    failed = registry.get("22222222-2222-4222-8222-222222222222")
    assert failed.status == "failed"
    assert failed.error_message == "quota"
    assert [record.filename for record in registry.list_documents(OPERATOR)] == [
        "big.pdf",
        "leave.pdf",
    ]
    with Session(database_engine) as session:
        assert session.get(Document, ready.id).current_version_id == ready.id
        assert session.get(Document, failed.id).current_version_id is None
    assert old_path.read_bytes() == old_bytes
    # An imported failed document can be retried like any other.
    registry.update_status(failed.id, "parsing")


# Without an old registry file there is nothing to import.
def test_import_without_an_old_file_does_nothing(database_engine, tmp_path):
    assert import_old_registry(database_engine, tmp_path / "missing.sqlite3") == 0


# A new upload for an existing document becomes its next version; until that version is
# ready, the old one stays current.
def test_add_version_numbers_versions_and_keeps_the_old_one_current(registry):
    first, _ = registry.create_or_get("leave.pdf", make_validated("a" * 64), OPERATOR)
    move_to(registry, first.id, "ready")

    second, created = registry.add_version(first.id, "leave-2027.pdf", make_validated("b" * 64))

    assert created is True
    assert second.id == first.id
    assert second.version_no == 2
    assert second.version_id != first.id
    assert second.status == "uploaded"
    assert second.filename == "leave-2027.pdf"
    assert second.current_version_id == first.id
    assert registry.get(first.id).version_id == second.version_id  # get shows the newest
    assert registry.get_version(first.id).status == "ready"
    assert registry.version_ids(first.id) == [first.id, second.version_id]
    assert registry.superseded_version_ids(first.id) == []


# The same file again, as any document's version, is returned instead of a new version.
def test_add_version_of_a_known_file_returns_it(registry):
    first, _ = registry.create_or_get("leave.pdf", make_validated("a" * 64), OPERATOR)

    again, created = registry.add_version(first.id, "copy.pdf", make_validated("a" * 64))

    assert created is False
    assert again.version_id == first.id
    assert registry.version_ids(first.id) == [first.id]


def test_add_version_needs_a_live_document(registry):
    with pytest.raises(DocumentNotFoundError):
        registry.add_version("no-such-id", "x.pdf", make_validated())
    record, _ = registry.create_or_get("leave.pdf", make_validated("a" * 64), OPERATOR)
    registry.soft_delete(record.id)
    with pytest.raises(DocumentNotFoundError):
        registry.add_version(record.id, "x.pdf", make_validated("b" * 64))


# Once the new version is ready it is current, and the old one is superseded. The old row is
# removed only after it is marked "deleting"; the current version's row never is.
def test_ready_new_version_supersedes_the_old_one(registry):
    first, _ = registry.create_or_get("leave.pdf", make_validated("a" * 64), OPERATOR)
    move_to(registry, first.id, "ready")
    second, _ = registry.add_version(first.id, "leave-2027.pdf", make_validated("b" * 64))

    move_to(registry, second.version_id, "ready")

    assert registry.get(first.id).current_version_id == second.version_id
    assert registry.superseded_version_ids(first.id) == [first.id]
    with pytest.raises(InvalidStatusTransitionError):
        registry.delete_version(first.id)  # not marked "deleting" yet
    registry.update_status(second.version_id, "deleting")
    with pytest.raises(InvalidStatusTransitionError):
        registry.delete_version(second.version_id)  # the current version
    registry.update_status(first.id, "deleting")
    registry.delete_version(first.id)
    registry.delete_version(first.id)  # already gone is fine
    assert registry.version_ids(first.id) == [second.version_id]


# A soft delete hides the document from the list at once; get still finds it, marked.
def test_soft_delete_hides_from_the_list(registry):
    kept, _ = registry.create_or_get("kept.pdf", make_validated("a" * 64), OPERATOR)
    deleted, _ = registry.create_or_get("gone.pdf", make_validated("b" * 64), OPERATOR)

    registry.soft_delete(deleted.id)
    registry.soft_delete(deleted.id)  # twice is fine

    assert [record.id for record in registry.list_documents(OPERATOR)] == [kept.id]
    assert registry.get(deleted.id).deleted_at is not None
    with pytest.raises(DocumentNotFoundError):
        registry.soft_delete("no-such-id")
