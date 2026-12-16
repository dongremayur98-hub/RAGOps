"""Tests for scripts/eval_answers.py on a temporary index with fake Gemini parts."""

import importlib.util
import json
from pathlib import Path

import pytest

from ragops.auth.access import operator_access
from ragops.evaluation.golden import GoldenItem
from ragops.generation.answer import ModelAnswer, ModelSentence

OPERATOR = operator_access()

SCRIPT_PATH = Path(__file__).parent.parent / "scripts" / "eval_answers.py"
LEAVE_TEXT = "Employees accrue annual leave every month."


# Loads the script as a module, since scripts/ is not a package. Its main() does not run.
def load_script():
    spec = importlib.util.spec_from_file_location("eval_answers", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def answerable_item():
    return GoldenItem(
        id="hr-001",
        question=LEAVE_TEXT,
        answerable=True,
        reference_answer="-",
        evidence=[{"file": "hr/leave.pdf", "page": 1, "quote": LEAVE_TEXT}],
        department="hr",
        type="factoid",
        difficulty="easy",
        source="human",
        reviewed=True,
    )


def unanswerable_item():
    return GoldenItem(
        id="hr-002",
        question="What is the dress code on Fridays?",
        answerable=False,
        reference_answer="-",
        evidence=[],
        department="hr",
        type="unanswerable",
        difficulty="easy",
        source="human",
        reviewed=True,
    )


# The question equals the chunk's text, so the chunk is found with similarity 1.0 and given
# to the fake LLM as S1, which its preset answer cites.
def test_answered_item_has_valid_citations(fake_service, make_pdf):
    fake_service.ingest(OPERATOR, make_pdf([LEAVE_TEXT]), "leave.pdf")

    rows = load_script().evaluate_answers(fake_service, [answerable_item()])

    assert rows[0]["answer_found"] is True
    assert rows[0]["citations_valid"] is True
    assert rows[0]["citation_problems"] == []
    assert rows[0]["top_similarity"] == pytest.approx(1.0)
    assert rows[0]["context_precision"] == 1.0  # the one chunk sent holds the quote
    assert rows[0]["context_recall"] == 1.0


# The model cites S7, which was never provided: the validator drops that sentence, so the
# delivered answer is still valid, and the repair is counted as a problem.
def test_citation_of_an_unprovided_source_is_counted(fake_service, fake_llm, make_pdf):
    fake_service.ingest(OPERATOR, make_pdf([LEAVE_TEXT]), "leave.pdf")
    fake_llm.answer = ModelAnswer(
        answer_found=True,
        sentences=[
            ModelSentence(text="Leave accrues monthly.", source_ids=["S1"]),
            ModelSentence(text="Also on Sundays.", source_ids=["S7"]),
        ],
    )

    rows = load_script().evaluate_answers(fake_service, [answerable_item()])

    assert rows[0]["answer_found"] is True
    assert rows[0]["citations_valid"] is True
    assert rows[0]["citation_problems"] != []


# An unrelated question scores far below the threshold, so it abstains before any LLM call.
def test_unrelated_unanswerable_item_abstains_without_an_llm_call(fake_service, fake_llm, make_pdf):
    fake_service.ingest(OPERATOR, make_pdf([LEAVE_TEXT]), "leave.pdf")

    rows = load_script().evaluate_answers(fake_service, [unanswerable_item()])

    assert rows[0]["answer_found"] is False
    assert rows[0]["abstain_reason"] == "low_similarity"
    assert rows[0]["citations_valid"] is None
    assert rows[0]["context_precision"] is None  # no evidence and no context sent
    assert fake_llm.prompts == []


def make_row(answerable, answer_found, similarity, problems=None, reason=None, context=None):
    precision, recall = context or (None, None)
    return {
        "context_precision": precision,
        "context_recall": recall,
        "answerable": answerable,
        "answer_found": answer_found,
        "citations_valid": True if answer_found else None,
        "citation_problems": problems or [],
        "abstain_reason": reason,
        "top_similarity": similarity,
    }


def test_answer_metrics_by_hand():
    rows = [
        make_row(True, True, 0.8, context=(0.5, 1.0)),
        make_row(True, False, 0.5, reason="low_similarity"),
        make_row(True, False, 0.6, reason="model_found_no_answer", context=(0.0, 0.0)),
        make_row(False, False, 0.3, reason="low_similarity"),
        make_row(False, True, 0.6, problems=["sentence 2 cited unknown source 'S7'"]),
        make_row(False, False, None, reason="no_sources"),
    ]

    metrics = load_script().answer_metrics(rows)

    assert metrics["citation_validity"] == 1.0
    assert metrics["answered_with_citation_problems"] == 1
    assert metrics["answerable_answered"] == 0.3333
    assert metrics["context_precision"] == 0.25  # averaged where context was sent
    assert metrics["context_recall"] == 0.5
    assert metrics["unanswerable_abstained"] == 0.6667  # 2 of 3, rounded to 4 places
    assert metrics["abstain_reasons"] == {
        "low_similarity": 2,
        "model_found_no_answer": 1,
        "no_sources": 1,
    }
    assert metrics["top_similarities"] == {
        "answerable": [0.5, 0.6, 0.8],
        "unanswerable": [0.3, 0.6],
    }


# "Nothing answered" must not be reported as 0% or 100% valid.
def test_citation_validity_is_none_when_nothing_was_answered():
    rows = [make_row(True, False, 0.2, reason="low_similarity")]

    assert load_script().answer_metrics(rows)["citation_validity"] is None


# The whole run with the fake service: a summary with the metrics, the threshold and the
# comparability fields, and one line per item.
def test_main_writes_summary_and_items(fake_service, make_pdf, tmp_path, monkeypatch, capsys):
    fake_service.ingest(OPERATOR, make_pdf([LEAVE_TEXT]), "leave.pdf")
    dataset = tmp_path / "golden.jsonl"
    lines = [answerable_item().model_dump_json(), unanswerable_item().model_dump_json()]
    dataset.write_text("\n".join(lines) + "\n")
    script = load_script()
    monkeypatch.setattr(script, "Settings", lambda: fake_service.settings)
    monkeypatch.setattr(script, "build_service", lambda settings: fake_service)
    runs_dir = tmp_path / "runs"
    monkeypatch.setattr(
        "sys.argv", ["eval_answers.py", "--dataset", str(dataset), "--runs-dir", str(runs_dir)]
    )

    assert script.main() == 0

    (run_folder,) = runs_dir.iterdir()
    assert run_folder.name.endswith("-answers")
    summary = json.loads((run_folder / "summary.json").read_text())
    assert summary["metrics"]["citation_validity"] == 1.0
    assert summary["metrics"]["unanswerable_abstained"] == 1.0
    assert summary["metrics"]["answerable_answered"] == 1.0
    assert summary["min_similarity_to_answer"] == 0.55
    assert summary["indexed_documents"] == ["leave.pdf"]
    assert summary["prompt_version"] == "answer-v1"
    assert len(summary["dataset_sha256"]) == 64
    assert len((run_folder / "items.jsonl").read_text().splitlines()) == 2
    assert "citation validity" in capsys.readouterr().out
