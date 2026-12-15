"""Keeps the original uploaded files, one folder per document.

Originals are kept so documents can be re-ingested later (for example with a new chunker)
without asking users to upload them again. The user's filename is stored only in the
document registry and is never used as a path, so a name like "../../x.pdf" cannot make
us write outside this store's folder.
"""

import shutil
import uuid
from pathlib import Path

# shortcut: every original is saved as original.pdf because Phase 1 accepts PDFs only;
# when Phase 4 adds DOCX and Markdown, keep the file's real extension instead.
ORIGINAL_FILENAME = "original.pdf"


class FileStore:
    """Saves and deletes original files under <root>/<document_id>/original.pdf."""

    # root is the folder that holds one subfolder per document; it is created when needed.
    def __init__(self, root: Path):
        self.root = root

    # Returns where a document's original is (or will be) stored. Only canonical UUIDs are
    # accepted as ids, so the path always stays inside the root folder.
    def path_for(self, document_id: str) -> Path:
        try:
            is_canonical_uuid = str(uuid.UUID(document_id)) == document_id
        except ValueError:
            is_canonical_uuid = False
        if not is_canonical_uuid:
            raise ValueError(f"{document_id!r} is not a valid document id")
        return self.root / document_id / ORIGINAL_FILENAME

    # Copies the uploaded file into the store. The source is left alone; the caller removes
    # its temporary file when it no longer needs it.
    def save(self, document_id: str, source_path: Path) -> Path:
        destination = self.path_for(document_id)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, destination)
        return destination

    # Removes the document's folder. Doing nothing when it is already gone makes a repeated
    # (for example interrupted) delete safe.
    def delete(self, document_id: str) -> None:
        folder = self.path_for(document_id).parent
        if folder.exists():
            shutil.rmtree(folder)
