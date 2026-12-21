"""Answers saved in an evaluation run's folder, so a resumed run does not ask again.

A judged item has two paid steps: the answer, then the judges. If a judge call fails (a quota,
an overload), the run stops after the answer was already paid for. This store keeps that
answer in the run folder (answers.jsonl, next to items.jsonl) so --resume judges it without
another model call. It is keyed by the item id plus a hash of the question, so an edited
question never reuses an old answer. The file holds document text (the sources), so git
ignores it, like items.jsonl.
"""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from ragops.models import Answer, AnswerSentence, Citation, RetrievedChunk

# What RagService.ask_with_details returns: the answer, the chunks found, the stage times.
AnswerTriple = tuple[Answer, list[RetrievedChunk], dict[str, float]]


# A short fingerprint of a question, so a changed question is a different entry.
def _question_hash(question: str) -> str:
    return hashlib.sha256(question.encode("utf-8")).hexdigest()


# Rebuilds an Answer (and its nested parts) from the plain dictionary saved on disk.
def _answer_from_dict(data: dict) -> Answer:
    return Answer(
        **{
            **data,
            "sentences": [AnswerSentence(**sentence) for sentence in data["sentences"]],
            "citations": [Citation(**citation) for citation in data["citations"]],
            "sources": [RetrievedChunk(**source) for source in data["sources"]],
        }
    )


class AnswerStore:
    """One JSON line per answered item; the latest line for an item wins."""

    def __init__(self, path: Path):
        self.path = path

    # Saves one item's answer, with what was found and how long each stage took.
    def put(self, item_id: str, question: str, triple: AnswerTriple) -> None:
        answer, retrieved, stage_seconds = triple
        record = {
            "id": item_id,
            "question_sha256": _question_hash(question),
            "answer": asdict(answer),
            "retrieved": [asdict(chunk) for chunk in retrieved],
            "stage_seconds": stage_seconds,
        }
        with open(self.path, "a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Returns the saved answer for this item and question, or None when there is none.
    def get(self, item_id: str, question: str) -> AnswerTriple | None:
        if not self.path.exists():
            return None
        wanted_hash = _question_hash(question)
        found = None
        for line in self.path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["id"] == item_id and record["question_sha256"] == wanted_hash:
                found = record  # keep reading: a later line replaces an earlier one
        if found is None:
            return None
        return (
            _answer_from_dict(found["answer"]),
            [RetrievedChunk(**chunk) for chunk in found["retrieved"]],
            found["stage_seconds"],
        )
