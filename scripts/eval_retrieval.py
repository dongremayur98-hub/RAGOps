"""Measures retrieval on a golden dataset: does the search find each question's evidence pages?

Run from the repo root (needs the key; one query embedding per answerable question):
    uv run python scripts/eval_retrieval.py --dataset eval/datasets/golden_v0.jsonl

A retrieved chunk is relevant when its file and page are one of the item's evidence pages.
Writes eval/runs/<run id>/summary.json (committed) and items.jsonl (ignored by git).
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from ragops.config import Settings
from ragops.evaluation.golden import GoldenItem, load_golden_items
from ragops.evaluation.retrieval_metrics import hit_rate_at_k, mean, recall_at_k, reciprocal_rank
from ragops.ingestion.validation import file_sha256
from ragops.service import RagService, build_service

HIT_RATE_KS = (1, 3, 5, 10)
RECALL_KS = (5, 10)


# Computes every metric of one item from its retrieved pages and its evidence pages.
def item_metrics(retrieved_pages: list[tuple[str, int]], evidence_pages: set) -> dict:
    relevance = [page in evidence_pages for page in retrieved_pages]
    metrics = {}
    for k in HIT_RATE_KS:
        metrics[f"hit@{k}"] = hit_rate_at_k(relevance, k)
    for k in RECALL_KS:
        metrics[f"recall@{k}"] = recall_at_k(retrieved_pages, evidence_pages, k)
    metrics["mrr"] = reciprocal_rank(relevance)
    return metrics


# Averages each metric over a group of items; None when the group is empty.
def averages(rows: list[dict]) -> dict:
    names = [f"hit@{k}" for k in HIT_RATE_KS] + [f"recall@{k}" for k in RECALL_KS] + ["mrr"]
    result = {}
    for name in names:
        value = mean([row["metrics"][name] for row in rows])
        result[name] = None if value is None else round(value, 4)
    result["items"] = len(rows)
    return result


# The file names of the documents that are ready, i.e. searchable.
def indexed_filenames(service: RagService) -> set[str]:
    filenames = set()
    for record in service.list_documents():
        if record.status == "ready":
            filenames.add(record.filename)
    return filenames


# Searches once per item (one query embedding each) and scores the results against the
# item's evidence pages. evidence_indexed is False when an evidence file isn't searchable,
# so a run on a partly ingested corpus shows it instead of just scoring low.
def evaluate_items(service: RagService, items: list[GoldenItem], top_k: int) -> list[dict]:
    indexed = indexed_filenames(service)
    rows = []
    for item in items:
        query_vector = service.embed_query(item.question)
        retrieved = service.vector_index.search(query_vector, top_k)
        retrieved_pages = [(chunk.filename, chunk.page_number) for chunk in retrieved]
        evidence_pages = {(Path(evidence.file).name, evidence.page) for evidence in item.evidence}
        evidence_indexed = True
        for filename, _page in evidence_pages:
            if filename not in indexed:
                evidence_indexed = False
        rows.append(
            {
                "id": item.id,
                "type": item.type,
                "evidence_indexed": evidence_indexed,
                "retrieved": [chunk.chunk_id for chunk in retrieved],
                "similarities": [round(chunk.similarity, 4) for chunk in retrieved],
                "metrics": item_metrics(retrieved_pages, evidence_pages),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure retrieval on a golden dataset.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--runs-dir", type=Path, default=Path("eval/runs"))
    arguments = parser.parse_args()

    settings = Settings()
    service = build_service(settings)
    items = load_golden_items(arguments.dataset)
    answerable_items = [item for item in items if item.answerable]

    rows = evaluate_items(service, answerable_items, arguments.top_k)
    not_indexed = sum(1 for row in rows if not row["evidence_indexed"])

    by_type = {}
    for question_type in sorted({row["type"] for row in rows}):
        by_type[question_type] = averages([row for row in rows if row["type"] == question_type])
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-retrieval"
    summary = {
        "run_id": run_id,
        "dataset": str(arguments.dataset),
        "dataset_sha256": file_sha256(arguments.dataset),
        "collection": service.vector_index.collection_name,
        "top_k": arguments.top_k,
        "embedding_model": settings.embedding_model,
        "embedding_dimensions": settings.embedding_dimensions,
        "chunk_size_tokens": settings.chunk_size_tokens,
        "chunk_overlap_tokens": settings.chunk_overlap_tokens,
        "unanswerable_items_skipped": len(items) - len(answerable_items),
        # Runs are comparable only on the same documents: the collection name alone can't tell.
        "indexed_documents": sorted(indexed_filenames(service)),
        "items_with_evidence_not_indexed": not_indexed,
        "overall": averages(rows),
        "by_type": by_type,
    }

    run_folder = arguments.runs_dir / run_id
    run_folder.mkdir(parents=True, exist_ok=True)
    (run_folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with open(run_folder / "items.jsonl", "w", encoding="utf-8") as items_file:
        for row in rows:
            items_file.write(json.dumps(row) + "\n")

    print(f"run {run_id}: {len(rows)} answerable items, collection {summary['collection']}")
    print("| group | items | hit@1 | hit@3 | hit@5 | hit@10 | recall@5 | recall@10 | MRR |")
    print("|---|---|---|---|---|---|---|---|---|")
    for group_name, values in [("all", summary["overall"]), *by_type.items()]:
        cells = [values[name] for name in ("hit@1", "hit@3", "hit@5", "hit@10")]
        cells += [values["recall@5"], values["recall@10"], values["mrr"]]
        formatted = " | ".join("-" if cell is None else f"{cell:.3f}" for cell in cells)
        print(f"| {group_name} | {values['items']} | {formatted} |")
    if not_indexed:
        print(f"\nwarning: {not_indexed} items cite a document that is not indexed; they score 0")
    print(f"\nwritten to {run_folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
