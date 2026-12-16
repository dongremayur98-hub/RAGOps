"""Tests for scripts/make_scanned_subset.py: scanned copies of corpus PDFs and their subset."""

import importlib.util
import json
import sys
from pathlib import Path

from ragops.evaluation.golden import GoldenItem, load_golden_items
from ragops.ingestion.pdf_parser import parse_pdf

SCRIPT_PATH = Path(__file__).parent.parent / "scripts" / "make_scanned_subset.py"


def load_script():
    spec = importlib.util.spec_from_file_location("make_scanned_subset", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def item(item_id, evidence, answerable=True):
    return {
        "id": item_id,
        "question": f"Question {item_id}?",
        "answerable": answerable,
        "reference_answer": "An answer." if answerable else "",
        "evidence": [{"file": file, "page": page, "quote": "text"} for file, page in evidence],
        "department": "hr",
        "type": "factoid" if answerable else "unanswerable",
        "difficulty": "easy",
        "source": "human",
        "reviewed": True,
        "split": "dev",
    }


def test_only_cited_pages_become_pictures_and_the_subset_keeps_their_items(
    tmp_path, make_pdf, monkeypatch
):
    corpus = tmp_path / "corpus"
    (corpus / "hr").mkdir(parents=True)
    page_texts = [f"Page {n} says leave accrues monthly, section {n}." for n in (1, 2, 3)]
    make_pdf(page_texts, title="Leave Guide", filename="corpus/hr/leave.pdf")
    make_pdf(["Other text."], filename="corpus/hr/other.pdf")
    dataset = tmp_path / "golden.jsonl"
    rows = [
        item("hr-001", [("hr/leave.pdf", 2)]),
        item("hr-002", [("hr/leave.pdf", 3)]),
        item("hr-003", [("hr/other.pdf", 1)]),
        item("hr-004", [], answerable=False),
    ]
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))
    subset = tmp_path / "scanned.jsonl"
    output = tmp_path / "scanned"
    arguments = ["x", "--dataset", str(dataset), "--subset", str(subset)]
    arguments += ["--corpus-dir", str(corpus), "--output-dir", str(output)]
    monkeypatch.setattr(sys, "argv", arguments + ["--files", "hr/leave.pdf", "--dpi", "72"])

    assert load_script().main() == 0

    parsed = parse_pdf(output / "hr" / "leave.pdf")
    assert parsed.title == "Leave Guide"
    assert [page.needs_ocr for page in parsed.pages] == [False, True, True]
    assert parsed.pages[0].text.startswith("Page 1 says")
    assert [kept.id for kept in load_golden_items(subset)] == ["hr-001", "hr-002"]


def test_the_most_cited_files_are_chosen_by_default():
    items = [
        GoldenItem(**item("hr-001", [("hr/b.pdf", 1)])),
        GoldenItem(**item("hr-002", [("hr/b.pdf", 2), ("hr/a.pdf", 1)])),
        GoldenItem(**item("hr-003", [("hr/a.pdf", 4)])),
        GoldenItem(**item("hr-004", [("hr/c.pdf", 1)])),
    ]

    assert load_script().most_cited_files(items, 2) == ["hr/a.pdf", "hr/b.pdf"]
