"""Answer-level metrics: valid citations, abstention, and context precision and recall.

Pure functions over per-item rows, shared by scripts/eval_answers.py and the runner.
"""

from ragops.evaluation.golden import GoldenItem
from ragops.evaluation.relevance import matched_evidence
from ragops.evaluation.retrieval_metrics import context_precision, context_recall, mean
from ragops.generation.prompts import source_id
from ragops.models import Answer

# Abstentions decided before the LLM call: no context was sent, so there is none to measure.
ABSTAINED_BEFORE_THE_LLM = ("no_sources", "low_similarity")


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


# Context precision and recall of one answer (the chunks actually sent to the model), or
# (None, None) when the item has no evidence or no context was sent.
def context_metrics(item: GoldenItem, answer: Answer) -> tuple[float | None, float | None]:
    if not item.answerable or answer.abstain_reason in ABSTAINED_BEFORE_THE_LLM:
        return None, None
    matches = matched_evidence(answer.sources, item.evidence)
    return context_precision(matches), context_recall(matches, len(item.evidence))


# A share of 1.0/0.0 values, rounded; None when there is nothing to average.
def share(values: list[float]) -> float | None:
    value = mean(values)
    return None if value is None else round(value, 4)


# The answer-level numbers of a run. Shares are None when their group is empty.
def answer_metrics(rows: list[dict]) -> dict:
    answered = [row for row in rows if row["answer_found"]]
    answerable = [row for row in rows if row["answerable"]]
    # A question that used up the agent's budget didn't abstain on purpose, so it is not
    # credited as a correct abstention; it is counted on its own.
    unanswerable = [row for row in rows if not row["answerable"] and not row.get("budget_exceeded")]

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
        "budget_exceeded": sum(1 for row in rows if row.get("budget_exceeded")),
        "abstain_reasons": abstain_reasons,
        "top_similarities": {
            "answerable": sorted(top_similarities["answerable"]),
            "unanswerable": sorted(top_similarities["unanswerable"]),
        },
    }
