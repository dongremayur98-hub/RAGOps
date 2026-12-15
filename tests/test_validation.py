"""Tests for ragops.ingestion.validation: which uploads are accepted, and why not."""

import hashlib
import zipfile

import pytest

from ragops.ingestion.validation import (
    InvalidFileError,
    file_sha256,
    validate_pdf,
    validate_upload,
)


# Runs validation with the default limits unless a test overrides one.
def validate(path, original_filename=None, max_upload_mb=25, max_pages=500):
    if original_filename is None:
        original_filename = path.name
    return validate_pdf(path, original_filename, max_upload_mb=max_upload_mb, max_pages=max_pages)


# A good PDF comes back with the facts the document registry stores.
def test_valid_pdf_returns_fingerprint_size_and_pages(make_pdf):
    path = make_pdf(["Page one", "Page two"])

    validated = validate(path)

    assert validated.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert validated.size_bytes == path.stat().st_size
    assert validated.page_count == 2


# File extensions are compared without regard to case.
def test_uppercase_extension_is_accepted(make_pdf):
    path = make_pdf(["Some text"])

    assert validate(path, original_filename="REPORT.PDF").page_count == 1


# An owner password only restricts printing or copying; the text is readable, so it is accepted.
def test_owner_password_only_pdf_is_accepted(make_pdf):
    path = make_pdf(["Some text"], owner_password="owner")

    assert validate(path).page_count == 1


# validate_pdf accepts PDFs only; validate_upload sends other types to their own checks.
def test_rejects_wrong_extension(make_pdf):
    path = make_pdf(["Some text"])

    with pytest.raises(InvalidFileError, match="only PDF, Word"):
        validate(path, original_filename="notes.docx")


# A text file renamed to .pdf is caught by its first bytes, which are not %PDF-.
def test_rejects_text_file_named_pdf(tmp_path):
    path = tmp_path / "notes.pdf"
    path.write_text("plain text, not a PDF")

    with pytest.raises(InvalidFileError, match="does not start with %PDF-"):
        validate(path)


# A file that starts like a PDF but cannot be opened is reported as damaged.
def test_rejects_garbage_with_pdf_header(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.7\ngarbage\n")

    with pytest.raises(InvalidFileError, match="damaged"):
        validate(path)


# A PDF that needs a password to open cannot be read, so it is rejected.
def test_rejects_password_protected_pdf(make_pdf):
    path = make_pdf(["Secret"], user_password="secret")

    with pytest.raises(InvalidFileError, match="password-protected"):
        validate(path)


# The page limit protects the embedding budget from very long documents.
def test_rejects_too_many_pages(make_pdf):
    path = make_pdf(["One", "Two", "Three"])

    with pytest.raises(InvalidFileError, match="3 pages"):
        validate(path, max_pages=2)


# The size check runs before the file is opened, so a huge file is never parsed.
def test_rejects_file_over_size_limit_before_opening_it(tmp_path):
    path = tmp_path / "huge.pdf"
    path.write_bytes(b"%PDF-" + b"0" * (1024 * 1024))

    with pytest.raises(InvalidFileError, match="larger than 1 MB"):
        validate(path, max_upload_mb=1)


# The fingerprint must match the standard SHA-256 of the file's bytes.
def test_file_sha256_matches_known_value(tmp_path):
    sample_file = tmp_path / "sample.bin"
    sample_file.write_bytes(b"abc")
    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert file_sha256(sample_file) == expected


# The validate_upload checks for every supported type, from the name the user uploaded.
def check_upload(path, original_filename=None, max_upload_mb=25, max_pages=500):
    return validate_upload(
        path, original_filename or path.name, max_upload_mb=max_upload_mb, max_pages=max_pages
    )


# PDFs still go through every PDF check.
def test_upload_of_a_pdf_counts_pages(make_pdf):
    assert check_upload(make_pdf(["One", "Two"])).page_count == 2


# A Word file is accepted, and its page count is its number of sections.
def test_upload_of_a_docx_counts_sections(make_docx):
    path = make_docx([("heading", 1, "A"), ("paragraph", "a"), ("heading", 1, "B")])

    validated = check_upload(path)

    assert validated.page_count == 2
    assert validated.sha256 == file_sha256(path)


# A Markdown file is accepted under .md or .markdown, in any case.
@pytest.mark.parametrize("filename", ["notes.md", "NOTES.MARKDOWN"])
def test_upload_of_markdown_counts_sections(tmp_path, filename):
    path = tmp_path / "upload.tmp"
    path.write_text("# One\n\ntext\n\n# Two\n\nmore\n", encoding="utf-8")

    assert check_upload(path, original_filename=filename).page_count == 2


# Any other type is refused before the file is opened.
def test_upload_of_another_type_is_refused(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("plain text")

    with pytest.raises(InvalidFileError, match="only PDF, Word"):
        check_upload(path)


# A text file renamed to .docx is caught by its first bytes.
def test_upload_of_a_fake_docx_is_refused(tmp_path):
    path = tmp_path / "fake.docx"
    path.write_text("not a zip")

    with pytest.raises(InvalidFileError, match="not a zip archive"):
        check_upload(path)


# A zip that is not a Word document is refused with a reason.
def test_upload_of_a_zip_that_is_not_a_docx_is_refused(tmp_path):
    path = tmp_path / "archive.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("readme.txt", "hello")

    with pytest.raises(InvalidFileError, match="Word document"):
        check_upload(path)


# A "zip bomb" (small on disk, huge unpacked) is refused before anything unpacks it.
def test_upload_of_a_zip_bomb_is_refused(tmp_path):
    path = tmp_path / "bomb.docx"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", b"\0" * (11 * 1024 * 1024))
    assert path.stat().st_size < 1024 * 1024

    with pytest.raises(InvalidFileError, match="unpacks to far more"):
        check_upload(path, max_upload_mb=1)


# Size and section limits apply to every type.
def test_upload_limits_apply_to_markdown(tmp_path):
    path = tmp_path / "long.md"
    path.write_text("# A\n\na\n\n# B\n\nb\n\n# C\n\nc\n", encoding="utf-8")

    with pytest.raises(InvalidFileError, match="3 sections; the limit is 2"):
        check_upload(path, max_pages=2)
    path.write_text("x" * (1024 * 1024 + 1), encoding="utf-8")
    with pytest.raises(InvalidFileError, match="larger than 1 MB"):
        check_upload(path, max_upload_mb=1)


# A file with no text at all is refused.
def test_upload_of_empty_markdown_is_refused(tmp_path):
    path = tmp_path / "empty.md"
    path.write_text("\n\n", encoding="utf-8")

    with pytest.raises(InvalidFileError, match="no text"):
        check_upload(path)
