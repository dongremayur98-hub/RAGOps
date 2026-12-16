"""Measures answers on a golden dataset: valid citations, and abstaining only when it should.

Run from the repo root (needs the key; per item one query embedding and at most one LLM
call, none when the item scores below the threshold):
    uv run python scripts/eval_answers.py --dataset eval/datasets/golden_v0.jsonl

Writes eval/runs/<run id>/summary.json (committed) and items.jsonl (ignored by git). Each
item's best similarity is recorded, for calibrating RAGOPS_MIN_SIMILARITY_TO_ANSWER.
"""

import argparse
import sys
from pathlib import Path

from ragops.auth.access import operator_access
from ragops.config import Settings
from ragops.evaluation.answer_metrics import answer_metrics, citations_are_valid, context_metrics
from ragops.evaluation.golden import GoldenItem, load_golden_items
from ragops.evaluation.runs import describe_run, write_run
from ragops.generation.prompts import PROMPT_VERSION
from ragops.service import RagService, build_service


# Asks every item (answerable or not) and records what the system did, with no text.
def evaluate_answers(service: RagService, items: list[GoldenItem]) -> list[dict]:
    rows = []
    for item in items:
        answer = service.ask(operator_access(), item.question)
        top_similarity = None
        if answer.sources:
            top_similarity = round(max(chunk.similarity for chunk in answer.sources), 4)
        precision, recall = context_metrics(item, answer)
        rows.append(
            {
                "id": item.id,
                "type": item.type,
                "answerable": item.answerable,
                "answer_found": answer.answer_found,
                "abstain_reason": answer.abstain_reason,
                "citations_valid": citations_are_valid(answer) if answer.answer_found else None,
                "citation_problems": answer.citation_problems,
                "top_similarity": top_similarity,
                "context_precision": precision,
                "context_recall": recall,
                "trace_id": answer.trace_id,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure answers on a golden dataset.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("eval/runs"))
    arguments = parser.parse_args()

    settings = Settings()
    service = build_service(settings)
    items = load_golden_items(arguments.dataset)
    summary = describe_run(service, settings, arguments.dataset, "answers")
    rows = evaluate_answers(service, items)
    metrics = answer_metrics(rows)
    summary.update(
        {
            "generation_model": settings.generation_model,
            "prompt_version": PROMPT_VERSION,
            "retrieval_top_k": settings.retrieval_top_k,
            "min_similarity_to_answer": settings.min_similarity_to_answer,
            "metrics": metrics,
        }
    )
    run_folder = write_run(arguments.runs_dir, summary, rows)

    print(f"run {summary['run_id']}: {len(rows)} items, collection {summary['collection']}")
    print(f"citation validity: {metrics['citation_validity']} (must be 1.0)")
    print(f"answered with citation problems: {metrics['answered_with_citation_problems']}")
    print(f"unanswerable abstained: {metrics['unanswerable_abstained']} (acceptance: >= 0.667)")
    print(f"answerable answered: {metrics['answerable_answered']}")
    print(f"context precision: {metrics['context_precision']}")
    print(f"context recall: {metrics['context_recall']}")
    print(f"abstain reasons: {metrics['abstain_reasons']}")
    print(f"top similarity, answerable: {metrics['top_similarities']['answerable']}")
    print(f"top similarity, unanswerable: {metrics['top_similarities']['unanswerable']}")
    print(f"threshold now: {settings.min_similarity_to_answer}")
    print(f"\nwritten to {run_folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
