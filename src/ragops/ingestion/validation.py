"""Checks an uploaded file before anything is stored: is it a readable PDF within our limits?

Cheap checks run first (name, size, first bytes), so a bad or huge file is rejected before
it is ever opened. Every rejection raises InvalidFileError with a reason a user can read.
"""

import hashlib
from pathlib import Path

from ragops.ingestion.pdf_parser import UnreadablePdfError, count_pages
from ragops.models import ValidatedFile

PDF_MAGIC_BYTES = b"%PDF-"  # every PDF file starts with these bytes


class InvalidFileError(Exception):
    """An upload that cannot be ingested. The message is shown to the user."""


# Runs every upload check in order and returns the file's fingerprint, size and page count.
# original_filename is the name the user uploaded, because the file on disk may be a temp file.
def validate_pdf(
    path: Path, original_filename: str, max_upload_mb: int, max_pages: int
) -> ValidatedFile:
    if Path(original_filename).suffix.lower() != ".pdf":
        raise InvalidFileError("only PDF files are supported")

    # stat() reads the size from the file system without reading the file itself.
    size_bytes = path.stat().st_size
    if size_bytes > max_upload_mb * 1024 * 1024:
        raise InvalidFileError(f"the file is larger than {max_upload_mb} MB")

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
