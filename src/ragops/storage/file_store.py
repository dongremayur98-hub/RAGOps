"""Keeps the original uploaded files, one folder per document.

Originals are kept so documents can be re-ingested later (for example with a new chunker)
without asking users to upload them again. The user's filename is stored only in the
document registry and is never used as a path, so a name like "../../x.pdf" cannot make
us write outside this store's folder.
"""

import re
import shutil
import uuid
from pathlib import Path

# An original keeps its file type: original.pdf, original.docx or original.md. The parser is
# chosen by this extension, which comes from the uploaded name only after validation.
ORIGINAL_STEM = "original"
_SAFE_SUFFIX = re.compile(r"\.[a-z0-9]{1,10}")


class FileStore:
    """Saves and deletes original files under <root>/<document_id>/original.<extension>."""

    # root is the folder that holds one subfolder per document; it is created when needed.
    def __init__(self, root: Path):
        self.root = root

    # Returns where a document's original with this extension (".pdf", ".docx", ".md") is
    # or will be stored. Only canonical UUIDs and short lowercase extensions are accepted, so
    # the path always stays inside the root folder.
    def path_for(self, document_id: str, suffix: str = ".pdf") -> Path:
        try:
            is_canonical_uuid = str(uuid.UUID(document_id)) == document_id
        except ValueError:
            is_canonical_uuid = False
        if not is_canonical_uuid:
            raise ValueError(f"{document_id!r} is not a valid document id")
        if not _SAFE_SUFFIX.fullmatch(suffix):
            raise ValueError(f"{suffix!r} is not a valid file extension")
        return self.root / document_id / (ORIGINAL_STEM + suffix)

    # Copies the uploaded file into the store. The source is left alone; the caller removes
    # its temporary file when it no longer needs it.
    def save(self, document_id: str, source_path: Path, suffix: str = ".pdf") -> Path:
        destination = self.path_for(document_id, suffix)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, destination)
        return destination

    # Where an asset's image is or will be stored: <root>/<version id>/assets/<asset id>.png.
    # Both ids must be canonical UUIDs, so the path stays inside the version's folder.
    def asset_path(self, version_id: str, asset_id: str) -> Path:
        folder = self.path_for(version_id).parent
        try:
            is_canonical_uuid = str(uuid.UUID(asset_id)) == asset_id
        except ValueError:
            is_canonical_uuid = False
        if not is_canonical_uuid:
            raise ValueError(f"{asset_id!r} is not a valid asset id")
        return folder / "assets" / f"{asset_id}.png"

    # Stores an asset's PNG image in its version's folder, which a delete removes with it.
    def save_asset_image(self, version_id: str, asset_id: str, png: bytes) -> Path:
        destination = self.asset_path(version_id, asset_id)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(png)
        return destination

    # Removes a version's asset images (a retried or failed ingestion); safe to repeat.
    def delete_asset_images(self, version_id: str) -> None:
        folder = self.path_for(version_id).parent / "assets"
        if folder.exists():
            shutil.rmtree(folder)

    # Removes the document's folder. Doing nothing when it is already gone makes a repeated
    # (for example interrupted) delete safe.
    def delete(self, document_id: str) -> None:
        folder = self.path_for(document_id).parent
        if folder.exists():
            shutil.rmtree(folder)
