"""Reads text from PDFs, one page at a time, with PyMuPDF.

This is the only module that imports pymupdf (ADR-0006). Everything else receives RAGOps' own
PageText and ParsedPdf objects, so swapping the PDF library later touches this one file.
"""

from pathlib import Path

import pymupdf

from ragops.models import PageText, ParsedPdf

# Stored with each document, so we know which parser produced its text if we ever re-ingest.
PARSER_VERSION = f"pymupdf-{pymupdf.__version__}"
# The Markdown reader (pymupdf4llm, shipped with PyMuPDF) for the section-aware chunker.
MARKDOWN_PARSER_VERSION = f"pymupdf4llm-{pymupdf.__version__}"

# A page with fewer visible characters than this is flagged as needing OCR. Blank and cover
# pages are flagged too; that is harmless, because Phase 1 only reports the flag.
MIN_CHARACTERS_FOR_TEXT_PAGE = 20


class UnreadablePdfError(Exception):
    """The file cannot be read as a PDF: it is damaged, not a PDF, or needs a password."""


# Opens a file as a PDF, turning PyMuPDF's errors into our own, so callers never see pymupdf.
def _open_pdf(path: Path) -> pymupdf.Document:
    try:
        document = pymupdf.open(path, filetype="pdf")
    except RuntimeError as error:  # PyMuPDF's FileDataError is a RuntimeError
        raise UnreadablePdfError("the file is damaged or is not a PDF") from error
    # needs_pass is only true when a password is required to open the file. A PDF with only an
    # owner password (printing or copying restricted) opens normally and is accepted.
    if document.needs_pass:
        document.close()
        raise UnreadablePdfError("the PDF is password-protected")
    return document


# Counts a PDF's pages without reading their text; validation uses it to enforce the page limit.
def count_pages(path: Path) -> int:
    with _open_pdf(path) as document:
        return document.page_count


# Reads the metadata title and the text of every page, numbering pages from 1.
# A page whose text cannot be read keeps its place with empty text, so no page is lost
# and the page numbers after it stay correct.
def parse_pdf(path: Path) -> ParsedPdf:
    with _open_pdf(path) as document:
        title = (document.metadata.get("title") or "").strip() or None

        pages = []
        for page_index in range(document.page_count):
            page_number = page_index + 1  # PyMuPDF counts from 0; citations count from 1
            try:
                # Loading the page is inside the try too: a damaged page object fails here.
                text = document.load_page(page_index).get_text()
            except RuntimeError as error:
                pages.append(
                    PageText(
                        page_number=page_number,
                        text="",
                        extraction_error=f"{type(error).__name__}: {error}",
                    )
                )
                continue

            visible_character_count = len("".join(text.split()))
            pages.append(
                PageText(
                    page_number=page_number,
                    text=text,
                    needs_ocr=visible_character_count < MIN_CHARACTERS_FOR_TEXT_PAGE,
                )
            )

    return ParsedPdf(title=title, pages=pages)


# Reads every page as Markdown: headings become "#" lines, so the section-aware chunker can
# split at them. Page numbers and the title work as in parse_pdf. Page headers and footers
# are kept: dropping them can drop real text at the top of a page. OCR stays off until P6.
def parse_pdf_markdown(path: Path) -> ParsedPdf:
    # Imported here: loading its layout model takes about a second, and only this chunker
    # needs it.
    import pymupdf4llm

    with _open_pdf(path) as document:
        title = (document.metadata.get("title") or "").strip() or None
        page_count = document.page_count
        page_results = pymupdf4llm.to_markdown(
            document, page_chunks=True, use_ocr=False, show_progress=False
        )

    text_by_page = {}
    for page_result in page_results:
        text_by_page[page_result["metadata"]["page_number"]] = page_result["text"]
    pages = []
    for page_number in range(1, page_count + 1):
        text = text_by_page.get(page_number, "")
        visible_character_count = len("".join(text.split()))
        pages.append(
            PageText(
                page_number=page_number,
                text=text,
                needs_ocr=visible_character_count < MIN_CHARACTERS_FOR_TEXT_PAGE,
            )
        )
    return ParsedPdf(title=title, pages=pages)
