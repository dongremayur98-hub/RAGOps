"""Tests for ragops.storage.file_store.FileStore: where uploaded originals are kept."""

import pytest

from ragops.storage.file_store import FileStore

DOCUMENT_ID = "3f2b8c1e-4d5a-4f6b-9c7d-8e9f0a1b2c3d"


# The original is copied into a folder named after the document; the source file stays.
def test_save_copies_the_file_under_its_document_folder(tmp_path):
    source = tmp_path / "upload.tmp"
    source.write_bytes(b"%PDF-1.7 example bytes")
    store = FileStore(tmp_path / "files")

    saved_path = store.save(DOCUMENT_ID, source)

    assert saved_path == tmp_path / "files" / DOCUMENT_ID / "original.pdf"
    assert saved_path.read_bytes() == b"%PDF-1.7 example bytes"
    assert source.exists()


# Deleting removes the document's folder, and deleting again is not an error, so an
# interrupted delete can simply be repeated.
def test_delete_removes_the_folder_and_is_safe_to_repeat(tmp_path):
    source = tmp_path / "upload.tmp"
    source.write_bytes(b"%PDF-1.7")
    store = FileStore(tmp_path / "files")
    store.save(DOCUMENT_ID, source)

    store.delete(DOCUMENT_ID)
    store.delete(DOCUMENT_ID)

    assert not (tmp_path / "files" / DOCUMENT_ID).exists()


# Only canonical UUIDs are accepted as document ids, so an id like "../evil" can never
# point outside the store's folder.
@pytest.mark.parametrize("bad_document_id", ["../evil", "x", DOCUMENT_ID.upper()])
def test_rejects_document_ids_that_are_not_uuids(tmp_path, bad_document_id):
    source = tmp_path / "upload.tmp"
    source.write_bytes(b"%PDF-1.7")
    store = FileStore(tmp_path / "files")

    with pytest.raises(ValueError, match="not a valid document id"):
        store.path_for(bad_document_id)
    with pytest.raises(ValueError, match="not a valid document id"):
        store.save(bad_document_id, source)
    with pytest.raises(ValueError, match="not a valid document id"):
        store.delete(bad_document_id)
    assert not (tmp_path / "files").exists()


# An original keeps its extension, and an extension that could leave the folder is refused.
def test_original_keeps_its_extension(tmp_path):
    source = tmp_path / "upload.tmp"
    source.write_bytes(b"PK\x03\x04")
    store = FileStore(tmp_path / "files")

    saved_path = store.save(DOCUMENT_ID, source, ".docx")

    assert saved_path == tmp_path / "files" / DOCUMENT_ID / "original.docx"
    for bad_suffix in ["/../x", ".DOCX", "docx", ""]:
        with pytest.raises(ValueError, match="not a valid file extension"):
            store.path_for(DOCUMENT_ID, bad_suffix)


ASSET_ID = "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d"


# An asset's image goes in its version's folder, so deleting the version removes it too.
def test_asset_images_live_in_the_version_folder(tmp_path):
    store = FileStore(tmp_path / "files")

    saved_path = store.save_asset_image(DOCUMENT_ID, ASSET_ID, b"\x89PNG data")

    assert saved_path == tmp_path / "files" / DOCUMENT_ID / "assets" / f"{ASSET_ID}.png"
    assert saved_path.read_bytes() == b"\x89PNG data"
    store.delete_asset_images(DOCUMENT_ID)
    assert not saved_path.exists()
    store.delete_asset_images(DOCUMENT_ID)  # safe to repeat


@pytest.mark.parametrize("bad_asset_id", ["../original", "x.png", ASSET_ID.upper(), ""])
def test_rejects_asset_ids_that_are_not_uuids(tmp_path, bad_asset_id):
    store = FileStore(tmp_path / "files")

    with pytest.raises(ValueError, match="not a valid asset id"):
        store.asset_path(DOCUMENT_ID, bad_asset_id)
