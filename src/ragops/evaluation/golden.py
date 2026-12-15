"""The golden dataset: questions with known answers and evidence, used to measure RAGOps.

Evidence points to a file, a page and a quote, never to chunk ids, so results stay comparable
when chunk sizes or vector stores change.
"""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from ragops.evaluation.corpus import Department

QuestionType = Literal[
    "factoid",
    "numeric",
    "table",
    "multi-page",
    "multi-document",
    "follow-up",
    "unanswerable",
    "ambiguous",
]


class Evidence(BaseModel):
    """Where the answer is written: a corpus file, a 1-based page and a short exact quote."""

    file: str = Field(min_length=1)
    page: int = Field(ge=1)
    quote: str = Field(min_length=1)


class GoldenItem(BaseModel):
    """One evaluation question and its ground truth."""

    id: str = Field(pattern=r"^[a-z]+-\d{3}$")
    question: str = Field(min_length=1)
    answerable: bool
    reference_answer: str
    evidence: list[Evidence]
    department: Department
    type: QuestionType
    difficulty: Literal["easy", "medium", "hard"]
    # "human" = written by a person; "synthetic" = drafted by a model (needs human review).
    source: Literal["human", "synthetic"]
    reviewed: bool

    # Keeps the ground truth consistent: what an item claims must match what it contains.
    @model_validator(mode="after")
    def check_evidence_matches_the_item(self):
        if self.answerable:
            if self.type == "unanswerable":
                raise ValueError(f"{self.id}: an answerable item can't have type 'unanswerable'")
            if not self.evidence or not self.reference_answer.strip():
                raise ValueError(f"{self.id}: answerable items need evidence and an answer")
        else:
            if self.type != "unanswerable":
                raise ValueError(f"{self.id}: unanswerable items must have type 'unanswerable'")
            if self.evidence:
                raise ValueError(f"{self.id}: unanswerable items must have no evidence")

        distinct_pages = set()
        distinct_files = set()
        for evidence in self.evidence:
            distinct_pages.add((evidence.file, evidence.page))
            distinct_files.add(evidence.file)
        if self.type == "multi-page" and len(distinct_pages) < 2:
            raise ValueError(f"{self.id}: 'multi-page' needs evidence on at least 2 pages")
        if self.type == "multi-document" and len(distinct_files) < 2:
            raise ValueError(f"{self.id}: 'multi-document' needs evidence in at least 2 files")
        return self


# Reads a golden JSONL file (one item per line). Errors name the line, and ids must be unique.
def load_golden_items(path: Path) -> list[GoldenItem]:
    items = []
    seen_ids = set()
    with open(path, encoding="utf-8") as golden_file:
        for line_number, line in enumerate(golden_file, start=1):
            if not line.strip():
                continue
            try:
                item = GoldenItem(**json.loads(line))
            except (json.JSONDecodeError, ValidationError, TypeError) as error:
                raise ValueError(f"{path}, line {line_number}: {error}") from error
            if item.id in seen_ids:
                raise ValueError(f"{path}, line {line_number}: duplicate id '{item.id}'")
            seen_ids.add(item.id)
            items.append(item)
    return items
