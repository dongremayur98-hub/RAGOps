"""What every evaluation run records, so runs are compared only when they share a setup.

Two runs with the same dataset and collection can still differ in which documents were
indexed, so each summary lists those too. summary.json is committed; items.jsonl (per-item
ids and scores) is ignored by git.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

from ragops.auth.access import operator_access
from ragops.config import Settings
from ragops.ingestion.validation import file_sha256
from ragops.service import RagService


# The file names of the documents that are ready, i.e. searchable.
def indexed_filenames(service: RagService) -> set[str]:
    filenames = set()
    for record in service.list_documents(operator_access()):
        if record.status == "ready":
            filenames.add(record.filename)
    return filenames


# The run id (UTC time + kind) and everything that must match before two runs are compared.
def describe_run(service: RagService, settings: Settings, dataset: Path, kind: str) -> dict:
    return {
        "run_id": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + kind,
        "dataset": str(dataset),
        "dataset_sha256": file_sha256(dataset),
        "collection": service.vector_index.collection_name,
        "vector_store": settings.vector_store,
        "indexed_documents": sorted(indexed_filenames(service)),
        "embedding_model": settings.embedding_model,
        "embedding_dimensions": settings.embedding_dimensions,
        "chunk_size_tokens": settings.chunk_size_tokens,
        "chunk_overlap_tokens": settings.chunk_overlap_tokens,
        "retrieval_strategy": settings.retrieval_strategy,
        "retrieval_top_k": settings.retrieval_top_k,
        "fusion_candidates": settings.fusion_candidates,
        "rrf_k": settings.rrf_k,
        "fusion_alpha": settings.fusion_alpha,
        "chunker": settings.chunker,
        "query_transform": settings.query_transform,
        "multi_query_count": settings.multi_query_count,
        "follow_up_rewriting": settings.follow_up_rewriting,
        "context_expansion": settings.context_expansion,
        "reranker": settings.reranker,
        "rerank_model": settings.rerank_model if settings.reranker != "none" else None,
        "rerank_candidates": settings.rerank_candidates if settings.reranker != "none" else None,
    }


# Writes summary.json and items.jsonl into runs_dir/<run id>/ and returns that folder.
def write_run(runs_dir: Path, summary: dict, rows: list[dict]) -> Path:
    run_folder = runs_dir / summary["run_id"]
    run_folder.mkdir(parents=True, exist_ok=True)
    (run_folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with open(run_folder / "items.jsonl", "w", encoding="utf-8") as items_file:
        for row in rows:
            items_file.write(json.dumps(row) + "\n")
    return run_folder
