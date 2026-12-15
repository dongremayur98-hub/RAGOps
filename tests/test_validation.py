"""Tests for ragops.ingestion.validation: which uploads are accepted, and why not."""

import hashlib

import pytest

from ragops.ingestion.validation import InvalidFileError, file_sha256, validate_pdf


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


# A real PDF with a Word filename is rejected: only PDFs are supported.
def test_rejects_wrong_extension(make_pdf):
    path = make_pdf(["Some text"])

    with pytest.raises(InvalidFileError, match="only PDF files"):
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
