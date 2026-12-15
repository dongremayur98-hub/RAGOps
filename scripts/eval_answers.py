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

from ragops.config import Settings
from ragops.evaluation.golden import GoldenItem, load_golden_items
from ragops.evaluation.relevance import matched_evidence
from ragops.evaluation.retrieval_metrics import context_precision, context_recall, mean
from ragops.evaluation.runs import describe_run, write_run
from ragops.generation.prompts import PROMPT_VERSION, source_id
from ragops.models import Answer
from ragops.service import RagService, build_service


# Blueprint §8.4: every delivered sentence cites at least one source, and every cited id is
# one of the sources the model was given. The validator should make this always true.
def citations_are_valid(answer: Answer) -> bool:
    provided_ids = set()
    for position in range(len(answer.sources)):
        provided_ids.add(source_id(position))
    for sentence in answer.sentences:
        if not sentence.source_ids:
            return False
        for cited_id in sentence.source_ids:
            if cited_id not in provided_ids:
                return False
    return True


# Asks every item (answerable or not) and records what the system did, with no text.
def evaluate_answers(service: RagService, items: list[GoldenItem]) -> list[dict]:
    rows = []
    for item in items:
        answer = service.ask(item.question)
        top_similarity = None
        if answer.sources:
            top_similarity = round(max(chunk.similarity for chunk in answer.sources), 4)
        # Context metrics only where there is evidence and the model was actually called
        # (an abstention before the LLM sent no context).
        precision = None
        recall = None
        if item.answerable and answer.abstain_reason not in ("no_sources", "low_similarity"):
            matches = matched_evidence(answer.sources, item.evidence)
            precision = context_precision(matches)
            recall = context_recall(matches, len(item.evidence))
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


# A share of 1.0/0.0 values, rounded; None when there is nothing to average.
def share(values: list[float]) -> float | None:
    value = mean(values)
    return None if value is None else round(value, 4)


# The answer-level numbers of a run. Shares are None when their group is empty.
def answer_metrics(rows: list[dict]) -> dict:
    answered = [row for row in rows if row["answer_found"]]
    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]

    abstain_reasons = {}
    for row in rows:
        if row["abstain_reason"] is not None:
            reason = row["abstain_reason"]
            abstain_reasons[reason] = abstain_reasons.get(reason, 0) + 1

    top_similarities = {"answerable": [], "unanswerable": []}
    for row in rows:
        if row["top_similarity"] is not None:
            group = "answerable" if row["answerable"] else "unanswerable"
            top_similarities[group].append(row["top_similarity"])

    return {
        "items": len(rows),
        "citation_validity": share([1.0 if row["citations_valid"] else 0.0 for row in answered]),
        "answered_with_citation_problems": sum(1 for row in answered if row["citation_problems"]),
        "answerable_answered": share([1.0 if row["answer_found"] else 0.0 for row in answerable]),
        "unanswerable_abstained": share(
            [0.0 if row["answer_found"] else 1.0 for row in unanswerable]
        ),
        "context_precision": share(
            [row["context_precision"] for row in rows if row["context_precision"] is not None]
        ),
        "context_recall": share(
            [row["context_recall"] for row in rows if row["context_recall"] is not None]
        ),
        "abstain_reasons": abstain_reasons,
        "top_similarities": {
            "answerable": sorted(top_similarities["answerable"]),
            "unanswerable": sorted(top_similarities["unanswerable"]),
        },
    }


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
