"""Tests for ragops.ingestion.sections: DOCX and Markdown files read as numbered sections."""

import pytest

from ragops.ingestion.sections import (
    UnreadableDocumentError,
    location_noun,
    parse_docx,
    parse_markdown,
)


# Each heading starts a new section; text before the first heading is section 1, and a
# table stays in its section, in document order, one line per row.
def test_docx_is_split_at_headings_with_tables_in_place(make_docx):
    path = make_docx(
        [
            ("paragraph", "Introduction before any heading."),
            ("heading", 1, "Annual leave"),
            ("paragraph", "Employees get 20 days."),
            ("table", [["Years", "Days"], ["5", "25"]]),
            ("paragraph", "After the table."),
            ("heading", 2, "Sick leave"),
            ("paragraph", "A certificate is needed after 3 days."),
        ],
        title="Leave Policy",
    )

    parsed = parse_docx(path)

    assert parsed.title == "Leave Policy"
    assert [page.page_number for page in parsed.pages] == [1, 2, 3]
    assert parsed.pages[0].text == "Introduction before any heading."
    assert parsed.pages[1].text == (
        "# Annual leave\n\nEmployees get 20 days.\n\nYears | Days\n5 | 25\n\nAfter the table."
    )
    assert parsed.pages[2].text == "## Sick leave\n\nA certificate is needed after 3 days."


# A document with no title in its properties has None, so the file name is used instead.
def test_docx_without_a_title_has_none(make_docx):
    parsed = parse_docx(make_docx([("paragraph", "Text.")]))

    assert parsed.title is None
    assert len(parsed.pages) == 1


# Headings in a row give no empty sections: only sections with text are numbered.
def test_docx_empty_sections_are_not_numbered(make_docx):
    path = make_docx([("heading", 1, "Part A"), ("heading", 2, "A.1"), ("paragraph", "Body.")])

    parsed = parse_docx(path)

    assert [page.text for page in parsed.pages] == ["# Part A", "## A.1\n\nBody."]


# A file that is not a Word document raises the error validation turns into a user message.
def test_broken_docx_is_unreadable(tmp_path):
    path = tmp_path / "broken.docx"
    path.write_bytes(b"PK\x03\x04 not really a zip")

    with pytest.raises(UnreadableDocumentError, match="Word document"):
        parse_docx(path)


# Markdown splits at ATX headings; "#" lines inside a code fence are code, not headings;
# the first level-1 heading is the title.
def test_markdown_is_split_at_headings_outside_code_fences(tmp_path):
    path = tmp_path / "guide.md"
    path.write_text(
        "Preface line.\n\n# Leave Guide\n\nIntro.\n\n## Requests\n\n```bash\n# not a heading\n"
        "echo hi\n```\n\nDone.\n#hashtag is not a heading\n",
        encoding="utf-8",
    )

    parsed = parse_markdown(path)

    assert parsed.title == "Leave Guide"
    assert [page.page_number for page in parsed.pages] == [1, 2, 3]
    assert parsed.pages[0].text == "Preface line."
    assert parsed.pages[1].text == "# Leave Guide\n\nIntro."
    assert parsed.pages[2].text.startswith("## Requests")
    assert "# not a heading" in parsed.pages[2].text
    assert parsed.pages[2].text.endswith("#hashtag is not a heading")


# A Markdown file that is not UTF-8 is refused with a reason.
def test_markdown_that_is_not_utf8_is_unreadable(tmp_path):
    path = tmp_path / "latin1.md"
    path.write_bytes("caf\xe9".encode("latin-1"))

    with pytest.raises(UnreadableDocumentError, match="UTF-8"):
        parse_markdown(path)


# Citations say "page" for PDFs and "section" for everything else.
def test_location_noun_depends_on_the_file_type():
    assert location_noun("policy.PDF") == "page"
    assert location_noun("policy.docx") == "section"
    assert location_noun("notes.md") == "section"
