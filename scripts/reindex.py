"""Builds the vector collection of a chunking experiment from the stored originals (M3.1).

    uv run python scripts/reindex.py --config eval/configs/chunk-256-32.toml --dry-run
    uv run python scripts/reindex.py --config eval/configs/chunk-256-32.toml

Chunking experiments need the same documents indexed once per chunking setup. Each setup has
its own collection (its name holds the chunker id, for example
chunks__gemini-embedding-2__768__sentence-256-32), so experiments never mix with the default
index or with each other. The registry tracks the default index and is not changed.

--dry-run chunks every ready document locally and counts the texts the embedding cache does
not hold yet: that is what the run will cost (the free tier allows 1,000 texts a day). The
real run is resumable: a document already in the collection is skipped, and a document
stopped by a cap or the daily quota is embedded again from its cached batches. Scanned pages
are re-chunked from the transcriptions stored with the version (P6), never read again. With
extract_tables, a version's tables are found once and stored as its table assets (not on a
dry run), then reused; with describe_figures, its figures are described once by the vision
model (one call each; a dry run counts the calls instead) and stored the same way.
Then evaluate it: uv run python scripts/run_eval.py --config <the same config>
"""

import argparse
import sys
from pathlib import Path

from ragops.auth.access import operator_access
from ragops.config import Settings
from ragops.db.assets import AssetDraft
from ragops.db.tenancy import tenant_scope
from ragops.evaluation.runner import load_config, resolve_settings
from ragops.ingestion.assets import (
    describe_figures,
    extract_table_assets,
    pages_with_stored_transcriptions,
)
from ragops.ingestion.pdf_parser import find_figures
from ragops.ingestion.pipeline import chunks_with_assets, file_suffix, read_clean_pages
from ragops.providers.gemini import UsageLimitError, document_text_for_embedding
from ragops.service import RagService, build_service
from ragops.storage.embedding_cache import EmbeddingCache


# Indexes every ready document into the service's collection, or with dry_run only counts.
# Returns the totals; stops at the first UsageLimitError and says so in "stopped_by".
# shortcut: covers the operator's (default) tenant only; loop over tenants once there are more.
def reindex(
    service: RagService, embedding_cache: EmbeddingCache | None = None, dry_run: bool = False
) -> dict:
    operator = operator_access()
    with tenant_scope(operator.tenant_id):
        return _reindex(service, operator, embedding_cache, dry_run)


def _reindex(service, operator, embedding_cache, dry_run) -> dict:
    settings = service.settings
    totals = {"documents": 0, "already_indexed": 0, "chunks": 0, "uncached_texts": 0}
    totals["figure_calls"] = 0  # vision calls made (or, on a dry run, at most needed)
    totals["stopped_by"] = None
    for listed in service.list_documents(operator):
        if listed.current_version_id is None:
            continue  # no ready version yet
        record = service.registry.get_version(listed.current_version_id)
        totals["documents"] += 1
        if service.vector_index.count(record.id, record.version_id) > 0:
            totals["already_indexed"] += 1
            continue
        stored_path = service.file_store.path_for(record.version_id, file_suffix(record.filename))
        title, pages, _empty_pages = read_clean_pages(stored_path, record.filename, settings)
        # Scanned pages come back from their stored transcriptions: no vision model calls.
        stored_assets = service.assets.for_version(record.version_id)
        pages = pages_with_stored_transcriptions(pages, stored_assets)
        if settings.extract_tables and not any(a.kind == "table" for a in stored_assets):
            stored_assets = stored_assets + _add_tables(service, record, stored_path, dry_run)
        if settings.describe_figures and not any(a.kind == "figure" for a in stored_assets):
            try:
                figures, calls = _add_figures(service, record, stored_path, dry_run)
            except UsageLimitError as error:
                totals["stopped_by"] = f"{record.filename}: {type(error).__name__}: {error}"
                break
            stored_assets = stored_assets + figures
            totals["figure_calls"] += calls
        chunks = chunks_with_assets(record, title, pages, stored_assets, settings)
        totals["chunks"] += len(chunks)
        if embedding_cache is not None:
            texts = {document_text_for_embedding(chunk) for chunk in chunks}
            found = embedding_cache.get_many(
                settings.embedding_model, settings.embedding_dimensions, sorted(texts)
            )
            totals["uncached_texts"] += len(texts) - len(found)
        if dry_run:
            continue
        try:
            vectors = service.embed_documents(chunks)
        except UsageLimitError as error:
            totals["stopped_by"] = f"{record.filename}: {type(error).__name__}: {error}"
            break
        service.vector_index.delete_version(record.id, record.version_id)
        service.vector_index.upsert(chunks, vectors, tenant_id=record.tenant_id)
        print(f"indexed {record.filename}: {len(chunks)} chunks")
    return totals


# Finds a version's tables and, unless dry_run, stores them as its table assets (once: later
# runs and other experiments reuse them). Returns them.
def _add_tables(service, record, stored_path, dry_run) -> list[AssetDraft]:
    if file_suffix(record.filename) != ".pdf":
        return []
    tables = extract_table_assets(stored_path, service.settings)
    if dry_run:
        return tables
    for table in tables:
        service.file_store.save_asset_image(record.version_id, table.id, table.image_png)
    service.assets.replace_for_version(
        record.tenant_id, record.id, record.version_id, tables, kinds=("table",)
    )
    return tables


# Describes a version's figures with the vision model and stores them as its figure assets
# (once: later runs reuse them). A dry run only counts the figures, at most the per-document
# cap: the calls the real run would make. Returns the figures and the calls (made or needed).
def _add_figures(service, record, stored_path, dry_run) -> tuple[list[AssetDraft], int]:
    if file_suffix(record.filename) != ".pdf":
        return [], 0
    settings = service.settings
    if dry_run:
        found = find_figures(stored_path, settings.min_figure_area_ratio)
        return [], min(len(found), settings.max_figures_per_document)
    if service.read_image_json is None:
        raise RuntimeError("describing figures needs a vision model")
    figures, stats = describe_figures(stored_path, settings, service.read_image_json)
    for figure in figures:
        service.file_store.save_asset_image(record.version_id, figure.id, figure.image_png)
    service.assets.replace_for_version(
        record.tenant_id, record.id, record.version_id, figures, kinds=("figure",)
    )
    return figures, stats["figure_calls"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build an experiment's vector collection.")
    parser.add_argument("--config", type=Path, required=True, help="eval/configs/<name>.toml")
    parser.add_argument("--dry-run", action="store_true", help="count, embed nothing")
    arguments = parser.parse_args()

    settings = resolve_settings(Settings(), load_config(arguments.config).settings)
    service = build_service(settings)
    embedding_cache = EmbeddingCache(settings.data_dir / "embedding_cache.sqlite3")
    print(f"collection {service.vector_index.collection_name}")
    totals = reindex(service, embedding_cache, dry_run=arguments.dry_run)
    print(totals)
    if totals["stopped_by"]:
        print("stopped early; run the same command again after the reset")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
