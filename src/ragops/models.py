"""RAGOps' own data shapes, passed between modules instead of any library's objects.

Frozen dataclasses cannot be changed after they are created, so a stage that wants different
values makes a new object (dataclasses.replace) instead of quietly editing a shared one.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PageText:
    """The text of one PDF page."""

    page_number: int  # 1-based, the number a citation shows
    text: str
    # Too little text: probably a scanned image that needs OCR (handled in Phase 6).
    needs_ocr: bool = False
    # Set when this page's text could not be read; the page keeps its place with empty text.
    extraction_error: str | None = None


@dataclass(frozen=True)
class ParsedPdf:
    """Everything read from a PDF: its metadata title and one PageText per page, in order."""

    title: str | None  # None when the PDF's metadata has no title
    pages: list[PageText]


@dataclass(frozen=True)
class Chunk:
    """A piece of one page's text, small enough to embed, with its document's metadata."""

    id: str  # "{document_id}:{page_number}:{chunk_index}", the same on every run
    document_id: str
    filename: str
    title: str
    page_number: int  # the page this text comes from; a chunk never spans two pages
    chunk_index: int  # 0-based position of this chunk within its page
    text: str


@dataclass(frozen=True)
class ValidatedFile:
    """A file that passed every upload check, with the facts the document registry stores."""

    sha256: str  # fingerprint of the file's bytes; the same file uploaded twice is detected by it
    size_bytes: int
    page_count: int


@dataclass(frozen=True)
class DocumentRecord:
    """One row of the document registry: what a document is and how far ingestion got."""

    id: str
    filename: str  # the name the user uploaded; shown in citations, never used as a path
    title: str | None
    sha256: str  # unique: the same file uploaded twice is one document
    size_bytes: int
    page_count: int
    chunk_count: int | None
    status: str  # uploaded, parsing, chunking, embedding, indexing, ready, failed or deleting
    error_message: str | None  # why ingestion failed; set only while status is "failed"
    # How the document was ingested, recorded when it becomes ready.
    parser_version: str | None
    chunker_id: str | None
    embedding_model: str | None
    embedding_dim: int | None
    collection_name: str | None
    created_at: str  # ISO 8601 time in UTC
    updated_at: str


@dataclass(frozen=True)
class IngestionResult:
    """What ingesting one file did, for the script or UI that asked for it."""

    record: DocumentRecord  # the document's registry row after this call
    created: bool  # a new registry row was made (False for a file uploaded before)
    # This call ran the pipeline (a new file, or a retry of a failed one). False when an
    # existing record was returned unchanged, for example a file that is already ready.
    ingested: bool
    empty_pages: int  # pages with no text after cleaning; they give no chunks
    stage_seconds: dict[str, float]  # time spent in parsing, chunking, embedding, indexing
