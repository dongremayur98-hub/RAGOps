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
class ValidatedFile:
    """A file that passed every upload check, with the facts the document registry stores."""

    sha256: str  # fingerprint of the file's bytes; the same file uploaded twice is detected by it
    size_bytes: int
    page_count: int
