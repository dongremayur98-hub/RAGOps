"""Integration tests for the ingestion pipeline: a real database, file store and Chroma index
in a temporary folder, with the FakeEmbedder instead of Gemini."""

from types import SimpleNamespace

import pytest

from ragops.auth.access import operator_access
from ragops.config import Settings
from ragops.db.documents import DocumentRepository
from ragops.ingestion.pdf_parser import PARSER_VERSION
from ragops.ingestion.pipeline import IngestionError, ingest_version, register_upload
from ragops.ingestion.sections import DOCX_PARSER_VERSION, MARKDOWN_SECTIONS_PARSER_VERSION
from ragops.ingestion.validation import InvalidFileError
from ragops.models import IngestionResult
from ragops.storage.file_store import FileStore
from ragops.storage.vector_index import VectorIndex

OPERATOR = operator_access()

COLLECTION = "chunks__gemini-embedding-2__768__sentence-512-64"
PAGE_TEXTS = [
    "Employees accrue annual leave every month.",
    "Sick leave requires a medical certificate.",
    "Unused leave can be carried over once.",
]


# Everything the pipeline needs, built in tmp_path, plus an ingest() helper.
@pytest.fixture
def parts(tmp_path, fake_embedder, sqlite_engine):
    settings = Settings(_env_file=None, gemini_api_key="fake-key", data_dir=tmp_path)
    registry = DocumentRepository(sqlite_engine)
    file_store = FileStore(tmp_path / "files")
    vector_index = VectorIndex(tmp_path / "chroma", COLLECTION)

    # Both halves of the pipeline, as a job runs them right after an upload.
    def ingest(path, original_filename=None, embed_documents=None):
        record, created, needs_ingest = register_upload(
            path,
            original_filename or path.name,
            owner=OPERATOR,
            settings=settings,
            registry=registry,
            file_store=file_store,
        )
        empty_pages, stage_seconds = 0, {}
        if needs_ingest:
            empty_pages, stage_seconds = ingest_version(
                record.version_id,
                settings=settings,
                registry=registry,
                file_store=file_store,
                vector_index=vector_index,
                embed_documents=embed_documents or fake_embedder.embed_documents,
            )
        return IngestionResult(
            record=registry.get_version(record.version_id),
            created=created,
            ingested=needs_ingest,
            empty_pages=empty_pages,
            stage_seconds=stage_seconds,
        )

    return SimpleNamespace(
        registry=registry,
        file_store=file_store,
        vector_index=vector_index,
        embedder=fake_embedder,
        ingest=ingest,
    )


# The page numbers of every chunk the embedder was asked to embed (ids are doc:page:n).
def embedded_page_numbers(embedder):
    page_numbers = set()
    for call in embedder.calls:
        for chunk_id in call:
            page_numbers.add(int(chunk_id.split(":")[1]))
    return page_numbers


def test_pdf_reaches_ready_with_every_chunk_indexed(parts, make_pdf):
    path = make_pdf(PAGE_TEXTS, title="Leave Policy")

    result = parts.ingest(path)

    record = result.record
    assert result.created is True
    assert result.ingested is True
    assert record.status == "ready"
    assert record.title == "Leave Policy"
    assert record.chunk_count == parts.vector_index.count(record.id)
    assert record.chunk_count >= 3
    assert embedded_page_numbers(parts.embedder) <= {1, 2, 3}
    assert set(result.stage_seconds) == {"parsing", "chunking", "embedding", "indexing"}
    assert record.parser_version == PARSER_VERSION
    assert record.chunker_id == "sentence-512-64"
    assert record.embedding_model == "gemini-embedding-2"
    assert record.embedding_dim == 768
    assert record.collection_name == COLLECTION


def test_missing_title_falls_back_to_the_filename(parts, make_pdf):
    path = make_pdf(PAGE_TEXTS, filename="leave-policy.pdf")

    result = parts.ingest(path)

    assert result.record.title == "leave-policy"


def test_blank_pages_are_counted_and_give_no_chunks(parts, make_pdf):
    path = make_pdf([PAGE_TEXTS[0], "", PAGE_TEXTS[2]])

    result = parts.ingest(path)

    assert result.empty_pages == 1
    assert embedded_page_numbers(parts.embedder) == {1, 3}


# Re-uploading the same file must not create new chunks or spend another embedding call.
def test_same_file_twice_is_not_ingested_again(parts, make_pdf):
    path = make_pdf(PAGE_TEXTS)
    first = parts.ingest(path)

    second = parts.ingest(path)

    assert second.created is False
    assert second.ingested is False
    assert second.record.id == first.record.id
    assert parts.vector_index.count(first.record.id) == first.record.chunk_count
    assert len(parts.embedder.calls) == 1


def test_embedding_failure_marks_failed_then_retry_succeeds(parts, make_pdf):
    path = make_pdf(PAGE_TEXTS)
    parts.embedder.error_to_raise = RuntimeError("quota exhausted")

    with pytest.raises(RuntimeError, match="quota exhausted"):
        parts.ingest(path)

    failed = parts.registry.list_documents(OPERATOR)[0]
    assert failed.status == "failed"
    assert failed.error_message == "RuntimeError: quota exhausted"
    assert parts.vector_index.count(failed.id) == 0

    parts.embedder.error_to_raise = None
    retried = parts.ingest(path)

    assert retried.created is False
    assert retried.ingested is True
    assert retried.record.status == "ready"
    assert retried.record.error_message is None


# Ctrl-C is a BaseException, not an Exception; it must still leave a clear status behind.
def test_ctrl_c_marks_failed_and_is_re_raised(parts, make_pdf):
    path = make_pdf(PAGE_TEXTS)
    parts.embedder.error_to_raise = KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        parts.ingest(path)

    record = parts.registry.list_documents(OPERATOR)[0]
    assert record.status == "failed"
    assert record.error_message == "KeyboardInterrupt"


# A failed document must never have searchable chunks, even if they were already written.
def test_failure_after_upsert_removes_the_chunks(parts, make_pdf, monkeypatch):
    path = make_pdf(PAGE_TEXTS)
    monkeypatch.setattr(parts.vector_index, "count", lambda document_id=None, version_id=None: 0)

    with pytest.raises(IngestionError):
        parts.ingest(path)

    assert parts.registry.list_documents(OPERATOR)[0].status == "failed"
    assert parts.vector_index.collection.count() == 0


def test_pdf_without_text_fails_with_a_clear_message(parts, make_pdf):
    path = make_pdf(["", ""])

    with pytest.raises(IngestionError):
        parts.ingest(path)

    record = parts.registry.list_documents(OPERATOR)[0]
    assert record.status == "failed"
    assert "no extractable text" in record.error_message


def test_invalid_file_leaves_nothing_stored(parts, tmp_path):
    path = tmp_path / "x.pdf"
    path.write_text("this is not a PDF")

    with pytest.raises(InvalidFileError):
        parts.ingest(path)

    assert parts.registry.list_documents(OPERATOR) == []
    assert not parts.file_store.root.exists()


# The same bytes are one document, which keeps the name it was first uploaded with.
def test_retry_keeps_the_first_upload_name(parts, make_pdf):
    path = make_pdf(PAGE_TEXTS)
    parts.embedder.error_to_raise = RuntimeError("quota exhausted")
    with pytest.raises(RuntimeError):
        parts.ingest(path, "first-name.pdf")
    parts.embedder.error_to_raise = None

    result = parts.ingest(path, "second-name.pdf")

    assert result.record.filename == "first-name.pdf"
    assert result.record.title == "first-name"


# If the document was moved to "deleting" meanwhile, it can't be marked failed, but the
# caller must still see the error that stopped the ingestion.
def test_document_deleted_mid_ingest_keeps_the_original_error(parts, make_pdf):
    path = make_pdf(PAGE_TEXTS)

    def delete_then_fail(chunks):
        parts.registry.update_status(chunks[0].document_id, "deleting")
        raise RuntimeError("quota exhausted")

    with pytest.raises(RuntimeError, match="quota exhausted") as raised:
        parts.ingest(path, embed_documents=delete_then_fail)

    assert any("failed" in note for note in raised.value.__notes__)
    assert parts.registry.list_documents(OPERATOR)[0].status == "deleting"


# The markdown chunker reads pages with the Markdown parser and records both.
def test_markdown_chunker_is_recorded(fake_service, make_pdf):
    fake_service.settings = fake_service.settings.model_copy(update={"chunker": "markdown"})

    result = fake_service.ingest(OPERATOR, make_pdf(["Leave accrues every month."]), "leave.pdf")

    assert result.record.chunker_id == "markdown-512-64"
    assert result.record.parser_version.startswith("pymupdf4llm-")
    assert result.record.status == "ready"


# A Word file is ingested section by section: kept as original.docx, chunk ids carry the
# section number, and the DOCX parser is recorded.
def test_docx_is_ingested_by_section(parts, make_docx):
    path = make_docx(
        [
            ("heading", 1, "Annual leave"),
            ("paragraph", "Employees get 20 days of annual leave."),
            ("heading", 1, "Sick leave"),
            ("paragraph", "A certificate is needed after 3 days."),
        ],
        filename="leave.docx",
    )

    record = parts.ingest(path).record

    assert record.status == "ready"
    assert record.page_count == 2
    assert record.title == "leave"
    assert record.parser_version == DOCX_PARSER_VERSION
    assert embedded_page_numbers(parts.embedder) == {1, 2}
    assert parts.file_store.path_for(record.version_id, ".docx").exists()


# A Markdown file is ingested the same way, with its first level-1 heading as the title.
def test_markdown_file_is_ingested_by_section(parts, tmp_path):
    path = tmp_path / "upload.tmp"
    path.write_text("# Leave Guide\n\nIntro.\n\n## Carry-over\n\nFive days.\n", encoding="utf-8")

    record = parts.ingest(path, original_filename="guide.md").record

    assert record.status == "ready"
    assert record.title == "Leave Guide"
    assert record.parser_version == MARKDOWN_SECTIONS_PARSER_VERSION
    assert embedded_page_numbers(parts.embedder) == {1, 2}
    assert parts.file_store.path_for(record.version_id, ".md").exists()
