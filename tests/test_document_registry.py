"""Tests for ragops.storage.document_registry: dedup, status rules and safe deletion."""

import pytest

from ragops.models import ValidatedFile
from ragops.storage.document_registry import (
    STATUSES,
    DocumentNotFoundError,
    DocumentRegistry,
    InvalidStatusTransitionError,
)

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


# A registry in a folder that does not exist yet, to check the registry creates it.
@pytest.fixture
def registry(tmp_path):
    return DocumentRegistry(tmp_path / "db" / "registry.sqlite3")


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
    record, created = registry.create_or_get("leave.pdf", make_validated())

    assert created is True
    assert record.status == "uploaded"
    assert record.filename == "leave.pdf"
    assert record.sha256 == "a" * 64
    assert record.size_bytes == 1234
    assert record.page_count == 20
    assert record.title is None
    assert record.chunk_count is None
    assert record.created_at
    assert record.updated_at


# The same file uploaded again gives back the existing row, even while the first is mid-ingest.
def test_same_file_twice_gives_the_same_row(registry):
    first, _ = registry.create_or_get("leave.pdf", make_validated())
    registry.update_status(first.id, "parsing")

    second, created = registry.create_or_get("copy-of-leave.pdf", make_validated())

    assert created is False
    assert second.id == first.id
    assert second.status == "parsing"
    assert len(registry.list_documents()) == 1


# Looking up an id that was never created returns None instead of raising.
def test_get_unknown_id_returns_none(registry):
    assert registry.get("no-such-id") is None


# The document list shows the most recent upload first.
def test_list_is_newest_first(registry):
    older, _ = registry.create_or_get("older.pdf", make_validated("a" * 64))
    newer, _ = registry.create_or_get("newer.pdf", make_validated("b" * 64))

    listed_ids = [record.id for record in registry.list_documents()]

    assert listed_ids == [newer.id, older.id]


# The normal path: every stage in order, then ready with the ingestion details stored.
def test_full_walk_to_ready_records_details(registry):
    record, _ = registry.create_or_get("leave.pdf", make_validated())

    move_to(registry, record.id, "ready")

    ready = registry.get(record.id)
    assert ready.status == "ready"
    for field_name, value in READY_DETAILS.items():
        assert getattr(ready, field_name) == value
    assert ready.updated_at >= ready.created_at


# Skipping stages or going backwards is refused.
def test_invalid_transitions_raise(registry):
    skipping, _ = registry.create_or_get("a.pdf", make_validated("a" * 64))
    with pytest.raises(InvalidStatusTransitionError):
        registry.update_status(skipping.id, "ready")
    with pytest.raises(InvalidStatusTransitionError):
        registry.mark_ready(skipping.id, **READY_DETAILS)

    finished, _ = registry.create_or_get("b.pdf", make_validated("b" * 64))
    move_to(registry, finished.id, "ready")
    with pytest.raises(InvalidStatusTransitionError):
        registry.update_status(finished.id, "parsing")


# A status that does not exist is a programming error, reported as such.
def test_unknown_status_raises(registry):
    record, _ = registry.create_or_get("leave.pdf", make_validated())

    with pytest.raises(ValueError, match="unknown status"):
        registry.update_status(record.id, "done")


# Updating a document that does not exist says so, instead of blaming the transition.
def test_update_unknown_document_raises_not_found(registry):
    with pytest.raises(DocumentNotFoundError):
        registry.update_status("no-such-id", "parsing")


# A failure must say why; retrying (failed -> parsing) clears the old message.
def test_failed_needs_a_message_and_retry_clears_it(registry):
    record, _ = registry.create_or_get("leave.pdf", make_validated())

    with pytest.raises(ValueError, match="error_message"):
        registry.update_status(record.id, "failed")
    registry.update_status(record.id, "failed", error_message="parse error")
    assert registry.get(record.id).error_message == "parse error"

    registry.update_status(record.id, "parsing")
    assert registry.get(record.id).error_message is None


# The row is the last thing removed, after the chunks and the file, so it can only be
# deleted once the document is marked "deleting". Deleting twice is safe.
def test_delete_requires_deleting_status_and_is_safe_to_repeat(registry):
    record, _ = registry.create_or_get("leave.pdf", make_validated())

    with pytest.raises(InvalidStatusTransitionError):
        registry.delete(record.id)

    registry.update_status(record.id, "deleting")
    registry.delete(record.id)
    registry.delete(record.id)
    assert registry.get(record.id) is None


# Any document can be deleted, even one stuck mid-ingest after a crash.
@pytest.mark.parametrize("status", STATUSES)
def test_any_status_can_move_to_deleting(registry, status):
    record, _ = registry.create_or_get("leave.pdf", make_validated())
    move_to(registry, record.id, status)

    registry.update_status(record.id, "deleting")

    assert registry.get(record.id).status == "deleting"


# The registry is a file on disk, so its rows are still there after a restart.
def test_records_survive_a_new_registry_on_the_same_file(tmp_path):
    database_path = tmp_path / "registry.sqlite3"
    record, _ = DocumentRegistry(database_path).create_or_get("leave.pdf", make_validated())

    reopened = DocumentRegistry(database_path)

    assert reopened.get(record.id) == record
