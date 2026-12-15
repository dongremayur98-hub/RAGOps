"""Checks an uploaded file before anything is stored: is it a readable PDF, Word (.docx) or
Markdown file within our limits?

Cheap checks run first (name, size, first bytes), so a bad or huge file is rejected before
it is ever opened. Every rejection raises InvalidFileError with a reason a user can read.
A DOCX or Markdown file's "pages" are its sections (see ingestion/sections.py).
"""

import hashlib
import zipfile
from pathlib import Path

from ragops.ingestion.pdf_parser import UnreadablePdfError, count_pages
from ragops.ingestion.sections import UnreadableDocumentError, parse_docx, parse_markdown
from ragops.models import ValidatedFile

PDF_MAGIC_BYTES = b"%PDF-"  # every PDF file starts with these bytes
ZIP_MAGIC_BYTES = b"PK\x03\x04"  # a DOCX file is a zip archive
MARKDOWN_SUFFIXES = (".md", ".markdown")
SUPPORTED_SUFFIXES = (".pdf", ".docx", *MARKDOWN_SUFFIXES)
UNSUPPORTED_MESSAGE = "only PDF, Word (.docx) and Markdown (.md) files are supported"
# A DOCX may unpack to at most this many times the upload limit. Real documents compress a few
# times; a "zip bomb" (a tiny file that unpacks to gigabytes) is far past it. Python's zipfile
# never unpacks more than an entry's declared size, so checking the declared sizes is enough.
MAX_DOCX_EXPANSION = 10
MAX_DOCX_ENTRIES = 2000


# Checks an upload of any supported type and returns its fingerprint, size and page count
# (section count for DOCX and Markdown).
def validate_upload(
    path: Path, original_filename: str, max_upload_mb: int, max_pages: int
) -> ValidatedFile:
    suffix = Path(original_filename).suffix.lower()
    if suffix == ".pdf":
        return validate_pdf(path, original_filename, max_upload_mb, max_pages)
    if suffix not in SUPPORTED_SUFFIXES:
        raise InvalidFileError(UNSUPPORTED_MESSAGE)
    size_bytes = _checked_size(path, max_upload_mb)
    if suffix == ".docx":
        _check_docx_archive(path, max_upload_mb)
        reader = parse_docx
    else:
        reader = parse_markdown
    try:
        section_count = len(reader(path).pages)
    except UnreadableDocumentError as error:
        raise InvalidFileError(str(error)) from error
    if section_count < 1:
        raise InvalidFileError("the file has no text")
    if section_count > max_pages:
        raise InvalidFileError(f"the file has {section_count} sections; the limit is {max_pages}")
    return ValidatedFile(sha256=file_sha256(path), size_bytes=size_bytes, page_count=section_count)


# The file's size in bytes, or InvalidFileError when it is over the upload limit.
def _checked_size(path: Path, max_upload_mb: int) -> int:
    # stat() reads the size from the file system without reading the file itself.
    size_bytes = path.stat().st_size
    if size_bytes > max_upload_mb * 1024 * 1024:
        raise InvalidFileError(f"the file is larger than {max_upload_mb} MB")
    return size_bytes


# Rejects a DOCX that is not a zip archive, or that would unpack to far more than it weighs.
def _check_docx_archive(path: Path, max_upload_mb: int) -> None:
    with open(path, "rb") as opened_file:
        first_bytes = opened_file.read(len(ZIP_MAGIC_BYTES))
    if first_bytes != ZIP_MAGIC_BYTES:
        raise InvalidFileError("the file is not a Word document (it is not a zip archive)")
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
    except zipfile.BadZipFile as error:
        raise InvalidFileError("the file is not a Word document (a damaged zip archive)") from error
    unpacked_bytes = 0
    for entry in entries:
        unpacked_bytes += entry.file_size
    limit_bytes = MAX_DOCX_EXPANSION * max_upload_mb * 1024 * 1024
    if len(entries) > MAX_DOCX_ENTRIES or unpacked_bytes > limit_bytes:
        raise InvalidFileError("the Word document unpacks to far more than its size")


class InvalidFileError(Exception):
    """An upload that cannot be ingested. The message is shown to the user."""


# Runs every upload check in order and returns the file's fingerprint, size and page count.
# original_filename is the name the user uploaded, because the file on disk may be a temp file.
def validate_pdf(
    path: Path, original_filename: str, max_upload_mb: int, max_pages: int
) -> ValidatedFile:
    if Path(original_filename).suffix.lower() != ".pdf":
        raise InvalidFileError(UNSUPPORTED_MESSAGE)
    size_bytes = _checked_size(path, max_upload_mb)

    # The extension can be faked; the first bytes show what the file really contains.
    with open(path, "rb") as opened_file:
        first_bytes = opened_file.read(len(PDF_MAGIC_BYTES))
    if first_bytes != PDF_MAGIC_BYTES:
        raise InvalidFileError("the file is not a PDF (it does not start with %PDF-)")

    try:
        page_count = count_pages(path)
    except UnreadablePdfError as error:
        raise InvalidFileError(str(error)) from error
    if page_count < 1 or page_count > max_pages:
        raise InvalidFileError(f"the PDF has {page_count} pages; the limit is 1 to {max_pages}")

    return ValidatedFile(sha256=file_sha256(path), size_bytes=size_bytes, page_count=page_count)


# Computes a file's SHA-256 fingerprint, reading in blocks so large PDFs don't fill memory.
def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as opened_file:
        for block in iter(lambda: opened_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
