"""The ingestion pipeline: one PDF in, a ready document with indexed chunks out.

Stages and statuses: validate → register → parsing → chunking → embedding → indexing → ready.
Each status change is recorded in the registry, so anyone can see how far a document got.

If anything fails after the document is registered, even Ctrl-C, its chunks are removed and
it is marked failed with the reason, then the error is raised again for the caller.
Uploading the same file again returns the existing document; a failed one is retried.
"""

import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from ragops.config import Settings
from ragops.ingestion.chunking import chunk_pages, chunker_id
from ragops.ingestion.cleaning import clean_text
from ragops.ingestion.pdf_parser import (
    MARKDOWN_PARSER_VERSION,
    PARSER_VERSION,
    parse_pdf,
    parse_pdf_markdown,
)
from ragops.ingestion.validation import validate_pdf
from ragops.models import Chunk, IngestionResult, PageText, ParsedPdf
from ragops.storage.document_registry import DocumentRegistry
from ragops.storage.file_store import FileStore
from ragops.storage.vector_index import VectorIndex


class IngestionError(Exception):
    """The document was registered but could not be ingested. The message is shown to users."""


# Ingests one uploaded file. original_filename is the name the user uploaded; path may be a
# temporary file. embed_documents turns chunks into vectors (Gemini, or a fake in tests).
def ingest_file(
    path: Path,
    original_filename: str,
    *,
    settings: Settings,
    registry: DocumentRegistry,
    file_store: FileStore,
    vector_index: VectorIndex,
    embed_documents: Callable[[list[Chunk]], list[list[float]]],
) -> IngestionResult:
    # An invalid file raises InvalidFileError here, before anything is stored.
    validated = validate_pdf(path, original_filename, settings.max_upload_mb, settings.max_pages)
    record, created = registry.create_or_get(original_filename, validated)

    # Ready, in progress or being deleted: hand back the existing document untouched.
    if not created and record.status != "failed":
        return IngestionResult(
            record=record, created=False, ingested=False, empty_pages=0, stage_seconds={}
        )

    try:
        empty_pages, stage_seconds = _run_stages(
            path,
            record.id,
            record.filename,
            settings,
            registry,
            file_store,
            vector_index,
            embed_documents,
        )
    except BaseException as error:  # BaseException, so Ctrl-C is recorded too
        _record_failure(record.id, error, registry, vector_index)
        raise

    return IngestionResult(
        record=registry.get(record.id),
        created=created,
        ingested=True,
        empty_pages=empty_pages,
        stage_seconds=stage_seconds,
    )


# Runs parsing to indexing and marks the document ready. Returns the number of empty pages
# and the seconds spent in each stage. filename is the registry's name for the document,
# which stays the name of its first upload.
def _run_stages(
    path: Path,
    document_id: str,
    filename: str,
    settings: Settings,
    registry: DocumentRegistry,
    file_store: FileStore,
    vector_index: VectorIndex,
    embed_documents: Callable[[list[Chunk]], list[list[float]]],
) -> tuple[int, dict[str, float]]:
    stage_seconds = {}

    started = time.perf_counter()
    registry.update_status(document_id, "parsing")
    stored_path = file_store.save(document_id, path)
    title, cleaned_pages, empty_pages = read_clean_pages(stored_path, filename, settings)
    stage_seconds["parsing"] = time.perf_counter() - started

    started = time.perf_counter()
    registry.update_status(document_id, "chunking")
    chunks = make_chunks(document_id, filename, title, cleaned_pages, settings)
    stage_seconds["chunking"] = time.perf_counter() - started

    started = time.perf_counter()
    registry.update_status(document_id, "embedding")
    vectors = embed_documents(chunks)
    stage_seconds["embedding"] = time.perf_counter() - started

    started = time.perf_counter()
    registry.update_status(document_id, "indexing")
    vector_index.delete_document(document_id)  # leftovers of an earlier failed attempt
    vector_index.upsert(chunks, vectors)
    indexed_count = vector_index.count(document_id)
    if indexed_count != len(chunks):
        raise IngestionError(
            f"the index holds {indexed_count} chunks for this document; expected {len(chunks)}"
        )
    stage_seconds["indexing"] = time.perf_counter() - started

    registry.mark_ready(
        document_id,
        title=title,
        chunk_count=len(chunks),
        parser_version=parser_version(settings),
        chunker_id=settings_chunker_id(settings),
        embedding_model=settings.embedding_model,
        embedding_dim=settings.embedding_dimensions,
        collection_name=vector_index.collection_name,
    )
    return empty_pages, stage_seconds


# The parser the configured chunker needs: Markdown pages for "markdown", plain text otherwise.
def parser_version(settings: Settings) -> str:
    return MARKDOWN_PARSER_VERSION if settings.chunker == "markdown" else PARSER_VERSION


# The chunker id of the configured chunking setup, for example "sentence-512-64".
def settings_chunker_id(settings: Settings) -> str:
    return chunker_id(settings.chunk_size_tokens, settings.chunk_overlap_tokens, settings.chunker)


# Reads a stored PDF with the parser the configured chunker needs and cleans every page.
# Returns the title (the PDF's, else the file name without extension), the cleaned pages and
# how many of them are empty. scripts/reindex.py uses it too.
def read_clean_pages(
    stored_path: Path, filename: str, settings: Settings
) -> tuple[str, list[PageText], int]:
    parsed: ParsedPdf
    if settings.chunker == "markdown":
        parsed = parse_pdf_markdown(stored_path)
    else:
        parsed = parse_pdf(stored_path)
    cleaned_pages = []
    empty_pages = 0
    for page in parsed.pages:
        cleaned_page = replace(page, text=clean_text(page.text))
        cleaned_pages.append(cleaned_page)
        if not cleaned_page.text:
            empty_pages += 1
    title = parsed.title or Path(filename).stem
    return title, cleaned_pages, empty_pages


# Splits the cleaned pages into chunks; a document with no text at all is an error.
def make_chunks(
    document_id: str, filename: str, title: str, pages: list[PageText], settings: Settings
) -> list[Chunk]:
    chunks = chunk_pages(
        document_id,
        filename,
        title,
        pages,
        settings.chunk_size_tokens,
        settings.chunk_overlap_tokens,
        settings.chunker,
    )
    if not chunks:
        raise IngestionError("no extractable text (scanned PDF?)")
    return chunks


# Removes the document's chunks and marks it failed. Each step is best effort: if one fails
# (for example the document was moved to "deleting" meanwhile), a note is added to the
# original error instead of replacing it, so the caller still sees what went wrong first.
def _record_failure(
    document_id: str,
    error: BaseException,
    registry: DocumentRegistry,
    vector_index: VectorIndex,
) -> None:
    message = type(error).__name__
    if str(error):
        message += f": {error}"

    try:
        vector_index.delete_document(document_id)
    except Exception as cleanup_error:
        error.add_note(f"Removing the chunks also failed: {cleanup_error!r}")
    try:
        registry.update_status(document_id, "failed", message)
    except Exception as cleanup_error:
        error.add_note(f"Marking the document failed also failed: {cleanup_error!r}")
