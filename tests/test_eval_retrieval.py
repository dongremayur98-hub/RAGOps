"""Tests for scripts/eval_retrieval.py on a temporary index with fake Gemini parts."""

import importlib.util
from pathlib import Path

from ragops.evaluation.golden import GoldenItem

SCRIPT_PATH = Path(__file__).parent.parent / "scripts" / "eval_retrieval.py"
PAYROLL_TEXT = "Payroll taxes are withheld from every paycheck."
LEAVE_TEXT = "Employees accrue annual leave every month."


# Loads the script as a module, since scripts/ is not a package. Its main() does not run.
def load_script():
    spec = importlib.util.spec_from_file_location("eval_retrieval", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# An answerable golden item with one evidence page; the quote is the question itself.
def make_item(question, evidence_file, page):
    return GoldenItem(
        id="hr-001",
        question=question,
        answerable=True,
        reference_answer="-",
        evidence=[{"file": evidence_file, "page": page, "quote": question}],
        department="hr",
        type="factoid",
        difficulty="easy",
        source="human",
        reviewed=True,
    )


# The fake embedder gives a question equal to a chunk's text that chunk's own vector, so the
# leave question finds page 2 first. Evidence names "hr/leave.pdf"; only the base name counts.
def test_evidence_page_found_first_scores_full_marks(fake_service, make_pdf):
    fake_service.ingest(make_pdf([PAYROLL_TEXT, LEAVE_TEXT]), "leave.pdf")
    item = make_item(LEAVE_TEXT, "hr/leave.pdf", 2)

    rows = load_script().evaluate_items(fake_service, [item])

    assert rows[0]["metrics"]["hit@1"] == 1.0
    assert rows[0]["metrics"]["mrr"] == 1.0
    assert rows[0]["evidence_indexed"] is True
    assert rows[0]["stage_seconds"]["total"] >= rows[0]["stage_seconds"]["embed_query"]


# Evidence in a file that was never ingested scores 0 and is flagged, instead of crashing,
# so a run on a partly ingested corpus is visible as such.
def test_evidence_in_a_document_not_indexed_scores_zero_and_is_flagged(fake_service, make_pdf):
    fake_service.ingest(make_pdf([LEAVE_TEXT]), "leave.pdf")
    item = make_item(LEAVE_TEXT, "hr/missing.pdf", 1)

    rows = load_script().evaluate_items(fake_service, [item])

    assert rows[0]["metrics"]["hit@10"] == 0.0
    assert rows[0]["evidence_indexed"] is False


# The whole run, with the fake service in place of the real one: a summary that records the
# dataset hash and the indexed documents, one line per answerable item, unanswerable skipped.
def test_main_writes_summary_and_items(fake_service, make_pdf, tmp_path, monkeypatch, capsys):
    import json

    fake_service.ingest(make_pdf([LEAVE_TEXT]), "leave.pdf")
    unanswerable = make_item("What is the dress code?", "hr/leave.pdf", 1).model_copy(
        update={"id": "hr-002", "answerable": False, "evidence": [], "type": "unanswerable"}
    )
    dataset = tmp_path / "golden.jsonl"
    lines = [
        make_item(LEAVE_TEXT, "hr/leave.pdf", 1).model_dump_json(),
        unanswerable.model_dump_json(),
    ]
    dataset.write_text("\n".join(lines) + "\n")
    script = load_script()
    # --top-k reaches Settings as retrieval_top_k, which retrieve() uses.
    monkeypatch.setattr(
        script, "Settings", lambda **values: fake_service.settings.model_copy(update=values)
    )
    monkeypatch.setattr(script, "build_service", lambda settings: fake_service)
    runs_dir = tmp_path / "runs"
    monkeypatch.setattr(
        "sys.argv", ["eval_retrieval.py", "--dataset", str(dataset), "--runs-dir", str(runs_dir)]
    )

    assert script.main() == 0

    (run_folder,) = runs_dir.iterdir()
    summary = json.loads((run_folder / "summary.json").read_text())
    assert summary["overall"]["items"] == 1
    assert summary["overall"]["hit@1"] == 1.0
    assert summary["unanswerable_items_skipped"] == 1
    assert summary["indexed_documents"] == ["leave.pdf"]
    assert summary["items_with_evidence_not_indexed"] == 0
    assert len(summary["dataset_sha256"]) == 64
    assert summary["retrieval_strategy"] == "vector"
    assert summary["retrieval_top_k"] == 10
    assert summary["seconds_p95"]["total"] >= summary["seconds_p50"]["total"] > 0
    assert len((run_folder / "items.jsonl").read_text().splitlines()) == 1
    assert "| all | 1 | 1.000" in capsys.readouterr().out


# Nearest rank: p95 of 20 values is the 19th smallest; one value is its own every percentile.
def test_percentile_uses_the_nearest_rank():
    script = load_script()

    assert script.percentile([float(value) for value in range(20, 0, -1)], 0.95) == 19.0
    assert script.percentile([1.0, 2.0, 3.0, 4.0], 0.50) == 2.0
    assert script.percentile([5.0], 0.95) == 5.0


# The right page is not enough: a chunk that doesn't hold the quote's words is not evidence.
def test_chunk_on_the_evidence_page_without_the_quote_is_not_a_hit(fake_service, make_pdf):
    fake_service.ingest(make_pdf([LEAVE_TEXT]), "leave.pdf")
    item = make_item(LEAVE_TEXT, "hr/leave.pdf", 1)
    item.evidence[0].quote = "Payroll taxes are withheld."

    rows = load_script().evaluate_items(fake_service, [item])

    assert rows[0]["metrics"]["hit@10"] == 0.0
