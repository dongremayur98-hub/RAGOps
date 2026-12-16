"""Reads text from PDFs, one page at a time, with PyMuPDF.

This is the only module that imports pymupdf (ADR-0006). Everything else receives RAGOps' own
PageText, ParsedPdf and PageTable objects, so swapping the PDF library later touches this one
file. Besides text it finds tables (P6) and renders pages or parts of them as PNG images.
"""

import re
from pathlib import Path

import pymupdf

from ragops.models import PageTable, PageText, ParsedPdf

# Stored with each document, so we know which parser produced its text if we ever re-ingest.
PARSER_VERSION = f"pymupdf-{pymupdf.__version__}"
# The Markdown reader (pymupdf4llm, shipped with PyMuPDF) for the section-aware chunker.
MARKDOWN_PARSER_VERSION = f"pymupdf4llm-{pymupdf.__version__}"

# A page with fewer visible characters than this is flagged as needing OCR. Blank and cover
# pages are flagged too; that is harmless, because Phase 1 only reports the flag.
MIN_CHARACTERS_FOR_TEXT_PAGE = 20

# Recorded as produced_by on table assets: the parser and the method that found them.
TABLE_FINDER_VERSION = f"{PARSER_VERSION} find_tables"
# How far above a table (in PDF points, 72 to an inch) its caption may start.
CAPTION_SEARCH_POINTS = 36
CAPTION_START = re.compile(r"(table|figure|chart|exhibit|worksheet|schedule)\b", re.IGNORECASE)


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


# A table cell's text on one line: line breaks inside a cell become spaces; an empty cell
# (None) becomes "".
def _cell_text(cell) -> str:
    if cell is None:
        return ""
    return " ".join(str(cell).split())


# Picks a table's caption from the text lines just above it, nearest last: the nearest line
# that starts like a caption ("Table 3-1. ..."), else the nearest line unless it ends like a
# sentence (then it is the paragraph before the table, not a caption), else "".
def pick_caption(lines_above: list[str]) -> str:
    lines = [line.strip() for line in lines_above if line.strip()]
    for line in reversed(lines):
        if CAPTION_START.match(line):
            return line
    if lines and not lines[-1].endswith((".", ",", ";", ")")):
        return lines[-1]
    return ""


# The caption in the band just above the table (and above its header, when the header is a
# line outside the table's cells).
def _caption_above(page, top: float) -> str:
    band = pymupdf.Rect(0, max(0.0, top - CAPTION_SEARCH_POINTS), page.rect.width, top)
    return pick_caption(page.get_text("text", clip=band).splitlines())


# Finds the tables of every page with PyMuPDF's table finder (ruling lines and text
# alignment). A table needs at least 2 columns and one non-empty body row; anything smaller
# is usually a box drawn around text. A page the finder cannot read is skipped: its text was
# already read by parse_pdf, so nothing is lost but its tables.
def find_tables(path: Path) -> list[PageTable]:
    found = []
    with _open_pdf(path) as document:
        for page_index in range(document.page_count):
            try:
                page = document.load_page(page_index)
                tables = page.find_tables().tables
            except (RuntimeError, ValueError):
                continue
            for table in tables:
                rows = []
                for row in table.extract():
                    rows.append([_cell_text(cell) for cell in row])
                if not table.header.external and rows:
                    rows = rows[1:]  # the header is the table's first row
                body = [row for row in rows if any(row)]
                if table.col_count < 2 or not body:
                    continue
                header = [_cell_text(name) for name in table.header.names]
                top = min(table.bbox[1], table.header.bbox[1])
                found.append(
                    PageTable(
                        page_number=page_index + 1,
                        bbox=[round(value, 2) for value in table.bbox],
                        header=header,
                        rows=body,
                        caption=_caption_above(page, top),
                    )
                )
    return found


# A page rendered as a PNG image at this resolution, as shown (rotation applied), for a model
# to read (a scanned page) and for thumbnails. clip limits it to a rectangle in PDF points.
def render_page_png(
    path: Path, page_number: int, dpi: int, clip: list[float] | None = None
) -> bytes:
    with _open_pdf(path) as document:
        page = document.load_page(page_number - 1)
        pixmap = page.get_pixmap(dpi=dpi, clip=None if clip is None else pymupdf.Rect(clip))
        return pixmap.tobytes("png")


# Writes a copy of source in which the given pages (all when pages is None) are pictures of
# themselves at this resolution, with no text layer, as a scanner makes them; the other pages
# are copied unchanged. Returns how many pages were pictured. For the scanned golden subset.
def write_scanned_copy(source: Path, destination: Path, pages: set[int] | None, dpi: int) -> int:
    pictured = 0
    with _open_pdf(source) as original, pymupdf.open() as copy:
        for index in range(original.page_count):
            page_number = index + 1
            if pages is not None and page_number not in pages:
                copy.insert_pdf(original, from_page=index, to_page=index)
                continue
            page = original.load_page(index)
            picture = page.get_pixmap(dpi=dpi)
            scanned_page = copy.new_page(width=page.rect.width, height=page.rect.height)
            scanned_page.insert_image(scanned_page.rect, pixmap=picture)
            pictured += 1
        copy.set_metadata({"title": original.metadata.get("title") or ""})
        destination.parent.mkdir(parents=True, exist_ok=True)
        copy.save(destination, garbage=3, deflate=True)
    return pictured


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
