"""Reads text from PDFs, one page at a time, with PyMuPDF.

This is the only module that imports pymupdf (ADR-0006). Everything else receives RAGOps' own
PageText, ParsedPdf and PageTable objects, so swapping the PDF library later touches this one
file. Besides text it finds tables (P6) and renders pages or parts of them as PNG images.
"""

import dataclasses
import json
import logging
import re
import subprocess
import sys
from pathlib import Path

import pymupdf

from ragops.models import PageFigure, PageTable, PageText, ParsedPdf

logger = logging.getLogger(__name__)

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
# A "table" whose only row has a cell longer than this is a block of the page (an index or a
# contents page with dot leaders) read as one row, not a table.
MAX_CELL_OF_ONE_ROW_TABLE = 300
# A picture or a cluster of vector graphics whose area is more than this share words is a
# background, a framed text box or a table, not a figure.
MAX_TEXT_COVERAGE_OF_DRAWING = 0.2
# Of two overlapping figure candidates, the smaller is dropped when more than this share of
# it lies inside the larger (a picture inside a framed chart).
MAX_FIGURE_OVERLAP = 0.5
# Larger candidates are page backgrounds and frames; a picture on more pages than this is a
# banner or logo.
MAX_FIGURE_AREA_RATIO = 0.8
MAX_PAGES_OF_A_FIGURE = 3
# Charts drawn as vector graphics end at their axes; their labels sit just outside. A figure's
# box is widened by this much (in points, within the page) so its picture includes them.
FIGURE_PADDING_POINTS = 24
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


# The tables of one page. use_layout lets PyMuPDF's layout model (pymupdf.layout, ONNX) keep
# only the tables it also sees, which finds borderless tables and drops boxes of text; off,
# ruling lines and text alignment decide alone. A table needs at least 2 columns and one
# non-empty body row, and a one-row table no giant cell. A page the finder cannot read has
# none (its text was read already).
def _page_tables(document, page_index: int, use_layout: bool) -> list[PageTable]:
    try:
        page = document.load_page(page_index)
        tables = page.find_tables(use_layout=use_layout).tables
    except (RuntimeError, ValueError):
        return []
    found = []
    for table in tables:
        rows = []
        for row in table.extract():
            rows.append([_cell_text(cell) for cell in row])
        if not table.header.external and rows:
            rows = rows[1:]  # the header is the table's first row
        body = [row for row in rows if any(row)]
        if table.col_count < 2 or not body:
            continue
        if len(body) == 1 and max(len(cell) for cell in body[0]) > MAX_CELL_OF_ONE_ROW_TABLE:
            continue  # a block of the page read as one row (an index, a contents page)
        top = min(table.bbox[1], table.header.bbox[1])
        found.append(
            PageTable(
                page_number=page_index + 1,
                bbox=[round(value, 2) for value in table.bbox],
                header=[_cell_text(name) for name in table.header.names],
                rows=body,
                caption=_caption_above(page, top),
            )
        )
    return found


# Runs in the child process: finds the tables of every page from start_page on and prints
# one JSON line before each page ({"started": n}) and one after it ({"page": n, "tables":
# [...]}), then {"done": true}. Pages in without_layout are read without the layout model.
def _tables_child(path: str, start_page: int, without_layout: list[int]) -> None:
    with _open_pdf(Path(path)) as document:
        for page_index in range(start_page - 1, document.page_count):
            page_number = page_index + 1
            print(json.dumps({"started": page_number}), flush=True)
            tables = _page_tables(document, page_index, page_number not in without_layout)
            found = [dataclasses.asdict(table) for table in tables]
            print(json.dumps({"page": page_number, "tables": found}), flush=True)
    print(json.dumps({"done": True}), flush=True)


# Runs the child on the PDF from start_page (python -I -m ragops.ingestion.pdf_parser, so it
# depends on nothing in the calling program) and reads what it prints. Returns the tables and
# the page it was reading when it died, or None when it finished.
def _tables_in_child(
    path: Path, start_page: int, without_layout: set[int]
) -> tuple[list[PageTable], int | None]:
    command = [sys.executable, "-I", "-m", "ragops.ingestion.pdf_parser", "tables", str(path)]
    command += [str(start_page), ",".join(str(page) for page in sorted(without_layout))]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    tables = []
    reading = None
    for line in completed.stdout.splitlines():
        message = json.loads(line)
        if "started" in message:
            reading = message["started"]
        elif "page" in message:
            tables.extend(PageTable(**table) for table in message["tables"])
            reading = None
        elif message.get("done"):
            return tables, None
    if reading is None:
        detail = completed.stderr.strip().splitlines()[-1:] or ["no output"]
        raise RuntimeError(
            f"table detection stopped (exit code {completed.returncode}): {detail[0]}"
        )
    return tables, reading


# Finds the tables of every page, in a child process: the layout model can crash the whole
# process on some pages (a segfault on page 87 of the OPM leave handbook), and a crafted PDF
# could do it on purpose. When the child dies, the page it was reading is read again without
# the layout model, and the rest of the document after it; a page that crashes even then is
# skipped. run_child is _tables_in_child, or a fake in tests.
def find_tables(path: Path, run_child=None) -> list[PageTable]:
    run_child = run_child or _tables_in_child
    found = []
    start_page = 1
    without_layout = set()
    while True:
        tables, crashed_on = run_child(path, start_page, without_layout)
        found.extend(tables)
        if crashed_on is None:
            return found
        with_layout = crashed_on not in without_layout
        logger.warning(
            "table detection crashed on a page",
            extra={"fields": {"page": crashed_on, "layout_model": with_layout}},
        )
        if crashed_on in without_layout:
            start_page = crashed_on + 1  # crashed without the layout model too: skip the page
        else:
            without_layout.add(crashed_on)
            start_page = crashed_on


# The share of a rectangle covered by the words inside it.
def _text_coverage(page, rect) -> float:
    area = rect.width * rect.height
    if area <= 0:
        return 1.0
    covered = 0.0
    for word in page.get_text("words", clip=rect):
        covered += (word[2] - word[0]) * (word[3] - word[1])
    return covered / area


# A figure's caption: the nearest caption-like line just below it (figure captions usually
# sit under the figure), else one picked from the lines just above it.
def _figure_caption(page, rect) -> str:
    below = pymupdf.Rect(0, rect.y1, page.rect.width, min(page.rect.height, rect.y1 + 36))
    for line in page.get_text("text", clip=below).splitlines():
        if CAPTION_START.match(line.strip()):
            return line.strip()
    above = pymupdf.Rect(0, max(0.0, rect.y0 - CAPTION_SEARCH_POINTS), page.rect.width, rect.y0)
    return pick_caption(page.get_text("text", clip=above).splitlines())


# Keeps the larger of two candidates that overlap: largest first, a candidate is dropped when
# more than MAX_FIGURE_OVERLAP of it lies inside one already kept. Candidates are tuples whose
# second item is the rectangle.
def _without_overlaps(candidates: list) -> list:
    kept = []
    for candidate in sorted(candidates, key=lambda c: -c[1].width * c[1].height):
        rect = candidate[1]
        area = rect.width * rect.height
        overlapping = False
        for kept_candidate in kept:
            inside = rect & kept_candidate[1]
            if not inside.is_empty and inside.width * inside.height > MAX_FIGURE_OVERLAP * area:
                overlapping = True
                break
        if not overlapping:
            kept.append(candidate)
    return kept


def _padding() -> tuple:
    pad = FIGURE_PADDING_POINTS
    return (-pad, -pad, pad, pad)


# Finds the figures of every page: embedded pictures and clusters of vector graphics (charts,
# diagrams), when words cover little of them. Left out: anything under min_area_ratio of its
# page (logos, icons, rules) or over MAX_FIGURE_AREA_RATIO (page backgrounds and frames),
# pictures repeated on more than MAX_PAGES_OF_A_FIGURE pages (banners), and pages with almost
# no text (scans: OCR reads them whole). Figures come top to bottom on each page.
def find_figures(path: Path, min_area_ratio: float) -> list[PageFigure]:
    candidates = []  # (page number, source, rect, image digest or None, caption)
    pages_of_image = {}  # by content (digest), since copies of one picture can differ in xref
    with _open_pdf(path) as document:
        for page_index in range(document.page_count):
            try:
                page = document.load_page(page_index)
                if len("".join(page.get_text().split())) < MIN_CHARACTERS_FOR_TEXT_PAGE:
                    continue
                on_page = []
                for info in page.get_image_info(hashes=True):
                    rect = pymupdf.Rect(info["bbox"]) & page.rect
                    pages_of_image.setdefault(info["digest"], set()).add(page_index)
                    # A picture under text is a background; a chart's labels are in its pixels.
                    if _text_coverage(page, rect) < MAX_TEXT_COVERAGE_OF_DRAWING:
                        on_page.append(("image", rect, info["digest"]))
                for rect in page.cluster_drawings():
                    rect = pymupdf.Rect(rect) & page.rect
                    if _text_coverage(page, rect) < MAX_TEXT_COVERAGE_OF_DRAWING:
                        on_page.append(("drawing", rect, None))
                page_area = page.rect.width * page.rect.height
                sized = []
                for source, rect, digest in on_page:
                    share = 0.0 if rect.is_empty else rect.width * rect.height / page_area
                    if min_area_ratio <= share <= MAX_FIGURE_AREA_RATIO:
                        sized.append((source, rect, digest))
                for source, rect, digest in sorted(_without_overlaps(sized), key=lambda c: c[1].y0):
                    if source == "drawing":
                        rect = (rect + _padding()) & page.rect
                    candidates.append(
                        (page_index + 1, source, rect, digest, _figure_caption(page, rect))
                    )
            except (RuntimeError, ValueError):
                continue
    found = []
    for page_number, source, rect, digest, caption in candidates:
        if digest is not None and len(pages_of_image[digest]) > MAX_PAGES_OF_A_FIGURE:
            continue
        found.append(
            PageFigure(
                page_number=page_number,
                bbox=[round(value, 2) for value in rect],
                source=source,
                caption=caption,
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


# The table child process: python -m ragops.ingestion.pdf_parser tables <pdf> <first page>
# <pages without the layout model, comma-separated>.
if __name__ == "__main__" and len(sys.argv) == 5 and sys.argv[1] == "tables":
    skipped = [int(page) for page in sys.argv[4].split(",") if page]
    _tables_child(sys.argv[2], int(sys.argv[3]), skipped)
