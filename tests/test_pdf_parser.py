"""Tests for ragops.ingestion.pdf_parser: page numbers, text, title and unreadable files."""

import pymupdf
import pytest

from ragops.ingestion.pdf_parser import UnreadablePdfError, count_pages, parse_pdf


# Citations depend on this: page N of the file must come back as page_number N, with its own text.
def test_pages_are_numbered_from_one_with_their_own_text(make_pdf):
    path = make_pdf(["This is page 1", "This is page 2", "This is page 3"])

    parsed = parse_pdf(path)

    page_numbers = []
    for page in parsed.pages:
        page_numbers.append(page.page_number)
    assert page_numbers == [1, 2, 3]
    assert "This is page 2" in parsed.pages[1].text


# The title stored in the PDF's metadata is used when there is one.
def test_title_comes_from_metadata(make_pdf):
    path = make_pdf(["Some text"], title="Leave Policy")

    assert parse_pdf(path).title == "Leave Policy"


# A missing or blank title becomes None, so the pipeline can fall back to the filename.
@pytest.mark.parametrize("title", [None, "   "])
def test_missing_or_blank_title_is_none(make_pdf, title):
    path = make_pdf(["Some text"], title=title)

    assert parse_pdf(path).title is None


# A page with almost no text is probably a scanned image, so it is flagged for OCR (Phase 6).
def test_page_with_almost_no_text_needs_ocr(make_pdf):
    path = make_pdf(["A full sentence with plenty of text.", ""])

    pages = parse_pdf(path).pages

    assert pages[0].needs_ocr is False
    assert pages[1].needs_ocr is True


# A PDF that needs a password to open cannot be read.
def test_password_protected_pdf_is_unreadable(make_pdf):
    path = make_pdf(["Secret text"], user_password="secret")

    with pytest.raises(UnreadablePdfError, match="password"):
        parse_pdf(path)


# A text file with a .pdf name is not a PDF.
def test_non_pdf_file_is_unreadable(tmp_path):
    path = tmp_path / "fake.pdf"
    path.write_text("plain text")

    with pytest.raises(UnreadablePdfError, match="damaged or is not a PDF"):
        parse_pdf(path)


# One broken page must not hide the others or shift their page numbers.
def test_failed_page_keeps_its_place(make_pdf, monkeypatch):
    path = make_pdf(["Page one text", "Page two text", "Page three text"])
    original_get_text = pymupdf.Page.get_text

    def get_text_failing_on_second_page(page, *arguments, **keyword_arguments):
        if page.number == 1:  # PyMuPDF counts pages from 0
            raise RuntimeError("broken")
        return original_get_text(page, *arguments, **keyword_arguments)

    monkeypatch.setattr(pymupdf.Page, "get_text", get_text_failing_on_second_page)

    pages = parse_pdf(path).pages

    assert len(pages) == 3
    assert pages[1].text == ""
    assert "broken" in pages[1].extraction_error
    assert pages[0].extraction_error is None
    assert "Page three text" in pages[2].text


# A page that cannot even be loaded (a damaged page object) also keeps its place.
def test_page_that_fails_to_load_keeps_its_place(make_pdf, monkeypatch):
    path = make_pdf(["Page one text", "Page two text", "Page three text"])
    original_load_page = pymupdf.Document.load_page

    def load_page_failing_on_second_page(document, page_index=0):
        if page_index == 1:
            raise RuntimeError("damaged page object")
        return original_load_page(document, page_index)

    monkeypatch.setattr(pymupdf.Document, "load_page", load_page_failing_on_second_page)

    pages = parse_pdf(path).pages

    assert [page.page_number for page in pages] == [1, 2, 3]
    assert "damaged page object" in pages[1].extraction_error
    assert "Page three text" in pages[2].text


# Validation uses count_pages to enforce the page limit before parsing.
def test_count_pages(make_pdf):
    path = make_pdf(["One", "Two"])

    assert count_pages(path) == 2


# The Markdown reader keeps every page in place, numbered from 1, with its text.
def test_markdown_parser_keeps_pages_and_text(make_pdf):
    from ragops.ingestion.pdf_parser import parse_pdf_markdown

    parsed = parse_pdf_markdown(make_pdf(["Payroll taxes are withheld.", "", "Leave accrues."]))

    assert [page.page_number for page in parsed.pages] == [1, 2, 3]
    assert "Payroll taxes are withheld." in parsed.pages[0].text
    assert parsed.pages[1].needs_ocr is True  # an empty page
    assert "Leave accrues." in parsed.pages[2].text
