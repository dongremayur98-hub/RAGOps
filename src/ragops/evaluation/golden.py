"""The golden dataset: questions with known answers and evidence, used to measure RAGOps.

Evidence points to a file, a page and a quote, never to chunk ids, so results stay comparable
when chunk sizes or vector stores change.
"""

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from ragops.evaluation.corpus import Department

CHARACTER_REPLACEMENTS = {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"}


# Turns text into a comparable form, so an evidence quote matches its page however the PDF
# broke lines, hyphenated words, curled quotes or drew dot leaders, and in any letter case.
def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    for original, replacement in CHARACTER_REPLACEMENTS.items():
        text = text.replace(original, replacement)
    text = re.sub(r"(?:\s*\.){3,}", " ", text)  # dot leaders such as "1,000 to 1,999 . . . 850"
    text = re.sub(r"-\s+", "", text)  # words split across lines: "com-\nmuter" -> "commuter"
    text = text.replace("-", "")  # so "self-employed" matches however it was split
    return " ".join(text.split()).lower()


# The share of each question type kept for test: decisions at the end of a phase only.
TEST_SHARE = 0.3

QuestionType = Literal[
    "factoid",
    "numeric",
    "table",
    "multi-page",
    "multi-document",
    "comparison",  # two facts set side by side, often with arithmetic (P7)
    "multi-hop",  # the first fact says where to look for the second (P7)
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
    # "dev" for everyday tuning, "test" for end-of-phase decisions; None in golden_v0.
    split: Literal["dev", "test"] | None = None
    # The conversation's earlier questions, oldest first (M3.4). Required for "follow-up"
    # items, which only make sense after them; empty for every other item.
    history: list[str] = Field(default_factory=list)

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
        if self.type == "follow-up" and not self.history:
            raise ValueError(f"{self.id}: 'follow-up' items need the earlier questions (history)")
        if self.type in ("comparison", "multi-hop") and len(self.evidence) < 2:
            raise ValueError(f"{self.id}: '{self.type}' needs at least 2 evidence quotes")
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


# Gives a split to every item without one, so that about TEST_SHARE of each question type is
# test. Items are taken in order of their id's SHA-256, so the result is the same on every
# run, and an item that already has a split keeps it (a test item that became dev would
# have been tuned on).
def assign_splits(items: list[GoldenItem]) -> list[GoldenItem]:
    result = list(items)
    indexes_by_type = {}
    for index, item in enumerate(result):
        indexes_by_type.setdefault(item.type, []).append(index)

    for indexes in indexes_by_type.values():
        target_test_count = int(TEST_SHARE * len(indexes) + 0.5)  # rounds half up
        test_count = 0
        unassigned = []
        for index in indexes:
            if result[index].split == "test":
                test_count += 1
            elif result[index].split is None:
                unassigned.append(index)
        unassigned.sort(key=lambda index: hashlib.sha256(result[index].id.encode()).hexdigest())
        for index in unassigned:
            split = "test" if test_count < target_test_count else "dev"
            if split == "test":
                test_count += 1
            result[index] = result[index].model_copy(update={"split": split})
    return result


# Writes items as JSONL, one per line, in UTF-8 so quotes like ’ stay readable.
def write_golden_items(path: Path, items: list[GoldenItem]) -> None:
    with open(path, "w", encoding="utf-8") as golden_file:
        for item in items:
            golden_file.write(json.dumps(item.model_dump(mode="json"), ensure_ascii=False) + "\n")
