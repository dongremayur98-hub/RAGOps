"""Tests for ragops.db.assets.AssetRepository on both database backends (P6)."""

import uuid

import pytest

from ragops.auth.access import operator_access
from ragops.db.assets import AssetDraft, AssetRepository
from ragops.db.documents import DocumentRepository
from ragops.models import ValidatedFile

OPERATOR = operator_access()


@pytest.fixture
def version(database_engine):
    registry = DocumentRepository(database_engine)
    record, _ = registry.create_or_get(
        "scan.pdf", ValidatedFile(sha256="b" * 64, size_bytes=10, page_count=3), OPERATOR
    )
    return record


def draft(kind, page_number, text=None, image=None):
    return AssetDraft(
        id=str(uuid.uuid4()),
        kind=kind,
        page_number=page_number,
        bbox=[10.0, 20.0, 300.0, 400.0] if kind != "page_image" else None,
        image_png=image,
        extracted_markdown=text,
        description=None,
        sha256=None,
        produced_by="test",
    )


def test_assets_are_stored_and_read_back_by_page(database_engine, version):
    repository = AssetRepository(database_engine)
    table = draft("table", 2, text="| a | b |")
    page = draft("page_image", 1, text="Scanned text.", image=b"png")

    repository.replace_for_version(version.tenant_id, version.id, version.version_id, [table, page])

    stored = repository.for_version(version.version_id)
    assert [(asset.kind, asset.page_number) for asset in stored] == [
        ("page_image", 1),
        ("table", 2),
    ]
    assert stored[0].has_image is True and stored[1].has_image is False
    assert stored[1].bbox == [10.0, 20.0, 300.0, 400.0]
    assert repository.get(table.id).extracted_markdown == "| a | b |"
    assert repository.get(str(uuid.uuid4())) is None


# A retried ingestion replaces the assets of its earlier attempt.
def test_replacing_drops_the_earlier_assets(database_engine, version):
    repository = AssetRepository(database_engine)
    first = draft("table", 1, text="old")
    repository.replace_for_version(version.tenant_id, version.id, version.version_id, [first])

    second = draft("table", 1, text="new")
    repository.replace_for_version(version.tenant_id, version.id, version.version_id, [second])

    assert [asset.id for asset in repository.for_version(version.version_id)] == [second.id]
    repository.delete_for_version(version.version_id)
    assert repository.for_version(version.version_id) == []
    repository.delete_for_version(version.version_id)  # safe to repeat


def test_an_unknown_kind_is_refused(database_engine, version):
    repository = AssetRepository(database_engine)

    with pytest.raises(Exception, match="asset_kind_known"):
        repository.replace_for_version(
            version.tenant_id, version.id, version.version_id, [draft("chart", 1)]
        )


# Tables added later (scripts/reindex.py) replace only the version's tables.
def test_replacing_one_kind_keeps_the_others(database_engine, version):
    repository = AssetRepository(database_engine)
    page = draft("page_image", 1, text="Scanned text.")
    old_table = draft("table", 1, text="| old |")
    repository.replace_for_version(
        version.tenant_id, version.id, version.version_id, [page, old_table]
    )

    new_table = draft("table", 2, text="| new |")
    repository.replace_for_version(
        version.tenant_id, version.id, version.version_id, [new_table], kinds=("table",)
    )

    stored = repository.for_version(version.version_id)
    assert [asset.id for asset in stored] == [page.id, new_table.id]
