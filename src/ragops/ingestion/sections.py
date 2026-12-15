"""Reads DOCX and Markdown files as numbered sections (M4.5).

These files have no pages, so a citation points at a section instead: the text from one
heading to the next, numbered 1, 2, 3 in reading order (text before the first heading is
section 1). Each section becomes one PageText whose page_number is the section number, so
the rest of the pipeline, which never lets a chunk cross a page, never lets one cross a
section either. Headings are kept at the top of their section's text, as Markdown headings.

shortcut: citations say "section 4", not the heading's words; a heading field on chunks and
citations would let them say "section 4 (Annual leave)" when users need it.
"""

import re
from importlib.metadata import version
from pathlib import Path

import docx
from docx.table import Table

from ragops.models import PageText, ParsedPdf

DOCX_PARSER_VERSION = f"python-docx-{version('python-docx')}"
MARKDOWN_SECTIONS_PARSER_VERSION = "markdown-sections-v1"

_MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+\S")
_DOCX_HEADING_LEVEL = re.compile(r"^Heading (\d)$")


# "page" for a PDF, "section" for a DOCX or Markdown file: the word in front of a citation's
# number, and in "12 pages" / "4 sections".
def location_noun(filename: str) -> str:
    return "page" if Path(filename).suffix.lower() == ".pdf" else "section"


class UnreadableDocumentError(Exception):
    """The file could not be read as DOCX or Markdown. The message is shown to users."""


# The sections that hold any text, numbered from 1.
def _numbered(sections: list[list[str]], joiner: str) -> list[PageText]:
    pages = []
    for lines in sections:
        text = joiner.join(lines).strip()
        if text:
            pages.append(PageText(page_number=len(pages) + 1, text=text))
    return pages


# A paragraph's heading level: 1 for the Title style, 1-6 for Heading 1-6, else None.
def _heading_level(paragraph) -> int | None:
    style_name = paragraph.style.name if paragraph.style is not None else ""
    if style_name == "Title":
        return 1
    match = _DOCX_HEADING_LEVEL.match(style_name)
    return int(match.group(1)) if match else None


# A table as text: one line per row, cells separated by " | ".
def _table_text(table: Table) -> str:
    rows = []
    for row in table.rows:
        cells = []
        for cell in row.cells:
            cells.append(" ".join(cell.text.split()))
        rows.append(" | ".join(cells))
    return "\n".join(rows)


# Reads a DOCX file's paragraphs and tables in document order, split at headings.
def parse_docx(path: Path) -> ParsedPdf:
    try:
        document = docx.Document(str(path))
    except Exception as error:  # python-docx raises several types for a broken file
        raise UnreadableDocumentError("the file could not be read as a Word document") from error
    sections: list[list[str]] = [[]]
    for block in document.iter_inner_content():
        if isinstance(block, Table):
            sections[-1].append(_table_text(block))
            continue
        text = block.text.strip()
        level = _heading_level(block)
        if level is not None:
            if sections[-1]:
                sections.append([])  # a heading starts a new section
            if text:
                sections[-1].append("#" * level + " " + text)
        elif text:
            sections[-1].append(text)
    title = (document.core_properties.title or "").strip() or None
    return ParsedPdf(title=title, pages=_numbered(sections, "\n\n"))


# Reads a UTF-8 Markdown file, split at its headings. A "#" line inside a fenced code block
# (``` or ~~~) is code, not a heading. The first level-1 heading is the title.
def parse_markdown(path: Path) -> ParsedPdf:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise UnreadableDocumentError("the Markdown file is not UTF-8 text") from error
    sections: list[list[str]] = [[]]
    title = None
    in_code_block = False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_code_block = not in_code_block
        heading = None if in_code_block else _MARKDOWN_HEADING.match(line)
        if heading is not None:
            if title is None and len(heading.group(1)) == 1:
                title = line.lstrip("#").strip()
            if any(existing.strip() for existing in sections[-1]):
                sections.append([])
        sections[-1].append(line)
    return ParsedPdf(title=title, pages=_numbered(sections, "\n"))
