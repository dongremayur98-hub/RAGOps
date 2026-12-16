"""Document assets (P6): scanned page images with their transcription, tables, figures.

Assets are the middle layer of three: the original file stays as uploaded, assets hold what
was extracted from it (versioned by produced_by), and chunks made from assets are embedded
like any other. Rows belong to a document version and go with it (ON DELETE CASCADE); their
images live in the version's folder of the file store. Reading an asset is checked by the
caller (RagService) against the document's permissions.
"""

from dataclasses import dataclass

from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session

from ragops.db.tables import DocumentAsset, iso_utc, utc_now
from ragops.models import AssetRecord


class AssetNotFoundError(LookupError):
    """No asset has this id, or the caller may not read its document."""


@dataclass(frozen=True)
class AssetDraft:
    """An asset made during ingestion, before it is stored."""

    id: str
    kind: str  # page_image, table or figure
    page_number: int
    bbox: list[float] | None
    image_png: bytes | None  # stored as assets/<id>.png in the version's folder
    extracted_markdown: str | None
    description: str | None
    sha256: str | None
    produced_by: str


def _asset_record(asset: DocumentAsset) -> AssetRecord:
    return AssetRecord(
        id=asset.id,
        tenant_id=asset.tenant_id,
        document_id=asset.document_id,
        document_version_id=asset.document_version_id,
        kind=asset.kind,
        page_number=asset.page_number,
        bbox=None if asset.bbox is None else list(asset.bbox),
        has_image=asset.has_image,
        extracted_markdown=asset.extracted_markdown,
        description=asset.description,
        sha256=asset.sha256,
        produced_by=asset.produced_by,
        created_at=iso_utc(asset.created_at),
    )


# Sort key: page, kind, top of the bounding box (none first), then id for a stable order.
def _reading_order(asset: AssetRecord) -> tuple:
    top = asset.bbox[1] if asset.bbox else -1.0
    return (asset.page_number, asset.kind, top, asset.id)


class AssetRepository:
    """Stores and reads the assets of document versions."""

    def __init__(self, engine: Engine):
        self.engine = engine

    # Replaces a version's assets with these drafts (a retried ingestion starts clean), or
    # only those of the given kinds (tables added to a version later, by scripts/reindex.py).
    def replace_for_version(
        self,
        tenant_id: str,
        document_id: str,
        version_id: str,
        drafts: list[AssetDraft],
        kinds: tuple[str, ...] | None = None,
    ) -> None:
        now = utc_now()
        with Session(self.engine) as session, session.begin():
            statement = delete(DocumentAsset).where(DocumentAsset.document_version_id == version_id)
            if kinds is not None:
                statement = statement.where(DocumentAsset.kind.in_(kinds))
            session.execute(statement)
            for draft in drafts:
                session.add(
                    DocumentAsset(
                        id=draft.id,
                        tenant_id=tenant_id,
                        document_id=document_id,
                        document_version_id=version_id,
                        kind=draft.kind,
                        page_number=draft.page_number,
                        bbox=draft.bbox,
                        has_image=draft.image_png is not None,
                        extracted_markdown=draft.extracted_markdown,
                        description=draft.description,
                        sha256=draft.sha256,
                        produced_by=draft.produced_by,
                        created_at=now,
                    )
                )

    # Removes a version's assets (a failed ingestion); safe to repeat.
    def delete_for_version(self, version_id: str) -> None:
        with Session(self.engine) as session, session.begin():
            session.execute(
                delete(DocumentAsset).where(DocumentAsset.document_version_id == version_id)
            )

    # A version's assets in reading order: by page, kind, then top to bottom on the page.
    def for_version(self, version_id: str) -> list[AssetRecord]:
        with Session(self.engine) as session:
            assets = session.scalars(
                select(DocumentAsset).where(DocumentAsset.document_version_id == version_id)
            ).all()
            records = [_asset_record(asset) for asset in assets]
        return sorted(records, key=_reading_order)

    # One asset, or None.
    def get(self, asset_id: str) -> AssetRecord | None:
        with Session(self.engine) as session:
            asset = session.get(DocumentAsset, asset_id)
            return None if asset is None else _asset_record(asset)
