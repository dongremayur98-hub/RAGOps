"""Tests for scripts/draft_candidates.py: real storage, a fake model, no network."""

import importlib.util
import json
from pathlib import Path

import pytest

from ragops.auth.access import operator_access
from ragops.evaluation.candidates import DraftedQuestion
from ragops.providers.gemini import DailyQuotaExceededError

OPERATOR = operator_access()

SCRIPT_PATH = Path(__file__).parent.parent / "scripts" / "draft_candidates.py"
# Several short lines, because insert_text doesn't wrap and a long line runs off the page.
PAGE_LINES = [
    "Eligible employees can take up to 12 workweeks of unpaid leave",
    "in a 12-month period for specified family and medical reasons.",
    "The employer must continue group health coverage during leave",
    "on the same terms as if the employee had continued to work.",
    "Employees must give 30 days of advance notice when the need",
    "for leave is foreseeable, or notice as soon as practicable.",
]
MANIFEST_HEADER = "file,department,title,publisher,url,license,sha256,pages,tags,notes\n"
MANIFEST_ROW = (
    "hr/leave.pdf,hr,Leave guide,Agency,https://example.gov/leave.pdf,Public domain,"
    + "a" * 64
    + ",3,text,\n"
)


# Loads the script as a module: scripts/ is not a package.
def load_script():
    spec = importlib.util.spec_from_file_location("draft_candidates", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def script(monkeypatch, fake_service, fake_llm, make_pdf, tmp_path):
    page_text = "\n".join(PAGE_LINES)
    fake_service.ingest(OPERATOR, make_pdf([page_text, page_text, page_text]), "leave.pdf")
    fake_llm.answer = DraftedQuestion(
        usable=True,
        question="How many weeks of leave can an eligible employee take?",
        reference_answer="Up to 12 workweeks in a 12-month period.",
        quote="up to 12 workweeks of unpaid leave",
        type="numeric",
        difficulty="easy",
    )
    module = load_script()
    monkeypatch.setattr(module, "Settings", lambda: None)
    monkeypatch.setattr(module, "build_service", lambda settings: fake_service)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(MANIFEST_HEADER + MANIFEST_ROW, encoding="utf-8")
    return module, manifest, tmp_path / "candidates.jsonl"


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_main_drafts_pending_candidates_then_resumes_without_drafting_again(script, fake_llm):
    module, manifest, out = script
    arguments = ["--per-document", "2", "--manifest", str(manifest), "--out", str(out)]

    assert module.main(arguments) == 0
    candidates = read_lines(out)
    assert len(candidates) == 2
    assert {candidate["status"] for candidate in candidates} == {"pending"}
    assert {candidate["file"] for candidate in candidates} == {"hr/leave.pdf"}
    assert len(fake_llm.prompts) == 2

    assert module.main(arguments) == 0
    assert len(read_lines(out)) == 2
    assert len(fake_llm.prompts) == 2


def test_main_stops_at_a_usage_limit_and_keeps_what_it_drafted(script, fake_llm):
    module, manifest, out = script
    fake_llm.error_to_raise = DailyQuotaExceededError("daily quota reached")

    exit_code = module.main(["--manifest", str(manifest), "--out", str(out)])

    assert exit_code == 1
    assert len(fake_llm.prompts) == 1
    assert not out.exists() or read_lines(out) == []
