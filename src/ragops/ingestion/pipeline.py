"""The ingestion pipeline: one PDF, DOCX or Markdown file in, a ready document version with
indexed chunks out.

It has two halves, so an upload can return before the slow work (M4.3):
- register_upload validates the file, registers the document (or a new version of one) and
  keeps the original. Uploading the same file again returns the existing document.
- ingest_version runs the stages on the stored original, normally inside a worker's job:
  parsing → chunking → embedding → indexing → ready. Each status change is recorded, so anyone
  can see how far a version got.

If anything fails after registration, even Ctrl-C, the version's chunks are removed and it is
marked failed with the reason, then the error is raised again for the caller. A failed version
is retried by uploading the same file again.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from ragops.auth.access import AccessContext
from ragops.config import Settings
from ragops.db.assets import AssetDraft, AssetRepository
from ragops.db.documents import DocumentRepository
from ragops.ingestion.assets import (
    describe_figures,
    extract_table_assets,
    label_ocr_chunks,
    transcribe_scanned_pages,
    transcribed_pages,
)
from ragops.ingestion.chunking import chunk_pages, chunker_id, figure_chunks, table_chunks
from ragops.ingestion.cleaning import clean_text
from ragops.ingestion.pdf_parser import (
    MARKDOWN_PARSER_VERSION,
    PARSER_VERSION,
    parse_pdf,
    parse_pdf_markdown,
)
from ragops.ingestion.sections import (
    DOCX_PARSER_VERSION,
    MARKDOWN_SECTIONS_PARSER_VERSION,
    parse_docx,
    parse_markdown,
)
from ragops.ingestion.validation import MARKDOWN_SUFFIXES, validate_upload
from ragops.models import Chunk, DocumentRecord, PageText, ParsedPdf
from ragops.storage.chunk_index import ChunkIndex
from ragops.storage.file_store import FileStore

logger = logging.getLogger(__name__)


class IngestionError(Exception):
    """The document was registered but could not be ingested. The message is shown to users."""


# Validates and registers an upload, and keeps the original if it needs ingesting.
# document_id, when given, makes the file that document's next version. Returns the record,
# whether a new document or version was registered, and whether it needs ingesting (new, or a
# failed one to retry). original_filename is the name the user uploaded; path may be a
# temporary file. A new document belongs to owner's tenant and is owned by them; the caller
# checks that owner may write document_id first.
def register_upload(
    path: Path,
    original_filename: str,
    *,
    owner: AccessContext,
    settings: Settings,
    registry: DocumentRepository,
    file_store: FileStore,
    document_id: str | None = None,
) -> tuple[DocumentRecord, bool, bool]:
    # An invalid file raises InvalidFileError here, before anything is stored.
    validated = validate_upload(path, original_filename, settings.max_upload_mb, settings.max_pages)
    if document_id is None:
        record, created = registry.create_or_get(original_filename, validated, owner)
    else:
        record, created = registry.add_version(document_id, original_filename, validated)
    if record.deleted_at is not None:
        raise IngestionError(
            "this file belongs to a document that is being deleted; upload it again once the"
            " delete has finished"
        )
    needs_ingest = created or record.status == "failed"
    if needs_ingest:
        file_store.save(record.version_id, path, file_suffix(original_filename))
    return record, created, needs_ingest


# Ingests one registered version from its stored original and marks it ready, which makes it
# the document's current version. Returns the number of empty pages and the seconds spent in
# each stage. embed_documents turns chunks into vectors (Gemini, or a fake in tests).
def ingest_version(
    version_id: str,
    *,
    settings: Settings,
    registry: DocumentRepository,
    file_store: FileStore,
    vector_index: ChunkIndex,
    embed_documents: Callable[[list[Chunk]], list[list[float]]],
    assets: AssetRepository | None = None,
    read_image_json: Callable | None = None,
) -> tuple[int, dict[str, float]]:
    record = registry.get_version(version_id)
    if record is None:
        raise IngestionError(f"no document version with id {version_id}")
    try:
        return _run_stages(
            record,
            settings,
            registry,
            file_store,
            vector_index,
            embed_documents,
            assets,
            read_image_json,
        )
    except BaseException as error:  # BaseException, so Ctrl-C is recorded too
        _record_failure(record.id, version_id, error, registry, vector_index, assets, file_store)
        raise


# Runs parsing to indexing on the stored original and marks the version ready. The version's
# file name is the one it was uploaded with.
def _run_stages(
    record: DocumentRecord,
    settings: Settings,
    registry: DocumentRepository,
    file_store: FileStore,
    vector_index: ChunkIndex,
    embed_documents: Callable[[list[Chunk]], list[list[float]]],
    assets: AssetRepository | None,
    read_image_json: Callable | None,
) -> tuple[int, dict[str, float]]:
    document_id = record.id
    version_id = record.version_id
    stage_seconds = {}

    started = time.perf_counter()
    registry.update_status(version_id, "parsing")
    stored_path = file_store.path_for(version_id, file_suffix(record.filename))
    title, cleaned_pages, empty_pages = read_clean_pages(stored_path, record.filename, settings)
    stage_seconds["parsing"] = time.perf_counter() - started

    drafts: list[AssetDraft] = []
    if file_suffix(record.filename) == ".pdf" and settings.ocr_scanned_pages:
        if read_image_json is None:
            raise IngestionError("reading scanned pages needs a vision model")
        started = time.perf_counter()
        cleaned_pages, page_drafts, ocr_stats = transcribe_scanned_pages(
            stored_path, cleaned_pages, settings, read_image_json
        )
        drafts.extend(page_drafts)
        if ocr_stats["ocr_pages_skipped"]:
            # The cap is per document, so one long scan cannot spend the day's vision calls.
            logger.warning(
                "scanned pages left unread by max_ocr_pages_per_document",
                extra={"fields": {"document_id": document_id, **ocr_stats}},
            )
        empty_pages = sum(1 for page in cleaned_pages if not page.text)
        stage_seconds["ocr"] = time.perf_counter() - started
    if file_suffix(record.filename) == ".pdf" and settings.extract_tables:
        started = time.perf_counter()
        drafts.extend(extract_table_assets(stored_path, settings))
        stage_seconds["tables"] = time.perf_counter() - started
    if file_suffix(record.filename) == ".pdf" and settings.describe_figures:
        if read_image_json is None:
            raise IngestionError("describing figures needs a vision model")
        started = time.perf_counter()
        figure_drafts, figure_stats = describe_figures(stored_path, settings, read_image_json)
        drafts.extend(figure_drafts)
        if figure_stats["figures_skipped"]:
            logger.warning(
                "figures left undescribed by max_figures_per_document",
                extra={"fields": {"document_id": document_id, **figure_stats}},
            )
        stage_seconds["figures"] = time.perf_counter() - started
    if assets is not None:
        _store_assets(record, drafts, assets, file_store)

    started = time.perf_counter()
    registry.update_status(version_id, "chunking")
    chunks = chunks_with_assets(record, title, cleaned_pages, drafts, settings)
    stage_seconds["chunking"] = time.perf_counter() - started

    started = time.perf_counter()
    registry.update_status(version_id, "embedding")
    vectors = embed_documents(chunks)
    stage_seconds["embedding"] = time.perf_counter() - started

    started = time.perf_counter()
    registry.update_status(version_id, "indexing")
    vector_index.delete_version(document_id, version_id)  # leftovers of a failed attempt
    vector_index.upsert(chunks, vectors, tenant_id=record.tenant_id)
    indexed_count = vector_index.count(document_id, version_id)
    if indexed_count != len(chunks):
        raise IngestionError(
            f"the index holds {indexed_count} chunks for this version; expected {len(chunks)}"
        )
    stage_seconds["indexing"] = time.perf_counter() - started

    registry.mark_ready(
        version_id,
        title=title,
        chunk_count=len(chunks),
        parser_version=parser_version(settings, record.filename)
        + extraction_suffix(settings, record.filename),
        chunker_id=settings_chunker_id(settings),
        embedding_model=settings.embedding_model,
        embedding_dim=settings.embedding_dimensions,
        collection_name=vector_index.collection_name,
    )
    return empty_pages, stage_seconds


# The file's lowercase extension, which picks its parser and its stored name: ".pdf", ".docx",
# ".md" or ".markdown".
def file_suffix(filename: str) -> str:
    return Path(filename).suffix.lower()


# The parser this file needs: by type for DOCX and Markdown; for a PDF, Markdown pages when the
# chunker is "markdown" and plain text otherwise.
def parser_version(settings: Settings, filename: str) -> str:
    suffix = file_suffix(filename)
    if suffix == ".docx":
        return DOCX_PARSER_VERSION
    if suffix in MARKDOWN_SUFFIXES:
        return MARKDOWN_SECTIONS_PARSER_VERSION
    return MARKDOWN_PARSER_VERSION if settings.chunker == "markdown" else PARSER_VERSION


# What ran besides the parser, recorded after its version: "+ocr" when scanned pages were
# transcribed, "+tables" when tables were extracted. The models and methods are recorded on
# each asset (produced_by).
def extraction_suffix(settings: Settings, filename: str) -> str:
    if file_suffix(filename) != ".pdf":
        return ""
    suffix = ""
    if settings.ocr_scanned_pages:
        suffix += "+ocr"
    if settings.extract_tables:
        suffix += "+tables"
    if settings.describe_figures:
        suffix += "+figures"
    return suffix


# Stores a version's assets: images in its folder of the file store, rows in the database
# (replacing those of an earlier attempt).
def _store_assets(
    record: DocumentRecord,
    drafts: list[AssetDraft],
    assets: AssetRepository,
    file_store: FileStore,
) -> None:
    file_store.delete_asset_images(record.version_id)
    for draft in drafts:
        if draft.image_png is not None:
            file_store.save_asset_image(record.version_id, draft.id, draft.image_png)
    assets.replace_for_version(record.tenant_id, record.id, record.version_id, drafts)


# The chunker id of the configured chunking setup, for example "sentence-512-64", with
# "-tables" and "-figures" when table or figure chunks are added (another set of chunks, so
# another collection).
def settings_chunker_id(settings: Settings) -> str:
    name = chunker_id(settings.chunk_size_tokens, settings.chunk_overlap_tokens, settings.chunker)
    if settings.extract_tables:
        name += "-tables"
    if settings.describe_figures:
        name += "-figures"
    return name


# Reads a stored original with the parser its type needs (for a PDF, the one the configured
# chunker needs) and cleans every page or section. Returns the title (the file's own, else the
# file name without extension), the cleaned pages and how many of them are empty.
# scripts/reindex.py uses it too.
def read_clean_pages(
    stored_path: Path, filename: str, settings: Settings
) -> tuple[str, list[PageText], int]:
    parsed: ParsedPdf
    suffix = file_suffix(stored_path.name)
    if suffix == ".docx":
        parsed = parse_docx(stored_path)
    elif suffix in MARKDOWN_SUFFIXES:
        parsed = parse_markdown(stored_path)
    elif settings.chunker == "markdown":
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


# Splits the cleaned pages into chunks whose ids start with the version id; a document with
# no text at all is an error.
def make_chunks(
    document_id: str,
    version_id: str,
    filename: str,
    title: str,
    pages: list[PageText],
    settings: Settings,
) -> list[Chunk]:
    chunks = chunk_pages(
        document_id,
        filename,
        title,
        pages,
        settings.chunk_size_tokens,
        settings.chunk_overlap_tokens,
        settings.chunker,
        version_id=version_id,
    )
    if not chunks:
        raise IngestionError(
            "no extractable text (an empty file, or a scanned PDF while"
            " RAGOPS_OCR_SCANNED_PAGES is off?)"
        )
    return chunks


# A version's chunks: its pages' text chunks, with those of transcribed scanned pages marked
# "ocr" and pointing at their page image, then each page's table chunks (extract_tables) and
# figure chunks (describe_figures) after them. assets are AssetDrafts during ingestion, or
# the stored AssetRecords when a version is re-chunked (scripts/reindex.py).
def chunks_with_assets(
    record: DocumentRecord, title: str, pages: list[PageText], assets: list, settings: Settings
) -> list[Chunk]:
    chunks = make_chunks(record.id, record.version_id, record.filename, title, pages, settings)
    chunks = label_ocr_chunks(chunks, transcribed_pages(assets))
    if settings.extract_tables:
        tables = [asset for asset in assets if asset.kind == "table"]
        chunks = chunks + table_chunks(
            record.id,
            record.filename,
            title,
            tables,
            settings.chunk_size_tokens,
            _next_chunk_index(chunks),
            version_id=record.version_id,
        )
    if settings.describe_figures:
        figures = [asset for asset in assets if asset.kind == "figure"]
        chunks = chunks + figure_chunks(
            record.id,
            record.filename,
            title,
            figures,
            settings.chunk_size_tokens,
            settings.chunk_overlap_tokens,
            _next_chunk_index(chunks),
            version_id=record.version_id,
        )
    return chunks


# page number -> the first free chunk index on that page.
def _next_chunk_index(chunks: list[Chunk]) -> dict[int, int]:
    next_index = {}
    for chunk in chunks:
        next_index[chunk.page_number] = max(
            next_index.get(chunk.page_number, 0), chunk.chunk_index + 1
        )
    return next_index


# Removes the version's chunks and marks it failed. Each step is best effort: if one fails
# (for example the version was moved to "deleting" meanwhile), a note is added to the
# original error instead of replacing it, so the caller still sees what went wrong first.
def _record_failure(
    document_id: str,
    version_id: str,
    error: BaseException,
    registry: DocumentRepository,
    vector_index: ChunkIndex,
    assets: AssetRepository | None = None,
    file_store: FileStore | None = None,
) -> None:
    message = error_summary(error)
    try:
        vector_index.delete_version(document_id, version_id)
    except Exception as cleanup_error:
        error.add_note(f"Removing the chunks also failed: {cleanup_error!r}")
    if assets is not None:
        try:
            assets.delete_for_version(version_id)
            if file_store is not None:
                file_store.delete_asset_images(version_id)
        except Exception as cleanup_error:
            error.add_note(f"Removing the assets also failed: {cleanup_error!r}")
    try:
        registry.update_status(version_id, "failed", message)
    except Exception as cleanup_error:
        error.add_note(f"Marking the document failed also failed: {cleanup_error!r}")


# "RuntimeError: quota exhausted": the error's type and message, as stored and shown.
def error_summary(error: BaseException) -> str:
    message = type(error).__name__
    if str(error):
        message += f": {error}"
    return message
