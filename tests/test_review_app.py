"""Tests for the golden-set review page, run headless with Streamlit's AppTest.

The page reads the candidates and golden file paths from the session state when they are
set, so tests use temporary files instead of the real ones.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from ragops.evaluation.candidates import Candidate, load_candidates, write_candidates
from ragops.evaluation.golden import load_golden_items

APP_PATH = str(Path(__file__).parent.parent / "app" / "review_app.py")
GOLDEN_V1_PATH = Path(__file__).parent.parent / "eval" / "datasets" / "golden_v1.jsonl"
HOSTILE_SOURCE = (
    "Employees may take up to 12 workweeks of leave. ![x](http://evil.example/a.png) <b>now</b>"
)


def make_candidate(chunk_id, status="pending", department="hr"):
    return Candidate(
        chunk_id=chunk_id,
        file="hr/doc-a.pdf",
        department=department,
        page=6,
        source_text=HOSTILE_SOURCE,
        question=f"How many workweeks of leave? ({chunk_id})",
        reference_answer="Up to 12 workweeks.",
        quote="up to 12 workweeks of leave",
        type="numeric",
        difficulty="easy",
        question_overlap=0.5,
        prompt_version="candidate-v1",
        status=status,
    )


@pytest.fixture
def paths(tmp_path):
    candidates_path = tmp_path / "candidates.jsonl"
    golden_path = tmp_path / "golden_v1.jsonl"
    golden_path.write_text(GOLDEN_V1_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    write_candidates(
        candidates_path,
        [
            make_candidate("a:6:0", status="dropped"),
            make_candidate("a:6:1"),
            make_candidate("a:7:0"),
        ],
    )
    return candidates_path, golden_path


@pytest.fixture
def app(paths):
    candidates_path, golden_path = paths
    app_test = AppTest.from_file(APP_PATH, default_timeout=30)
    app_test.session_state["candidates_path"] = candidates_path
    app_test.session_state["golden_path"] = golden_path
    return app_test


def all_text(app_test):
    return [element.value for element in app_test.text]


def test_shows_the_first_pending_candidate_as_plain_text(app):
    app.run()

    assert not app.exception
    assert HOSTILE_SOURCE in all_text(app)
    assert app.text_area(key="question").value == "How many workweeks of leave? (a:6:1)"
    for element in list(app.markdown) + list(app.caption):
        assert "evil.example" not in element.value


def test_approve_appends_the_next_id_with_a_split_and_shows_the_next_candidate(app, paths):
    candidates_path, golden_path = paths
    before = load_golden_items(golden_path)
    app.run()

    app.button(key="approve").click().run()

    assert not app.exception
    items = load_golden_items(golden_path)
    assert len(items) == len(before) + 1
    assert items[-1].id == "hr-009"
    assert items[-1].split in ("dev", "test")
    assert [candidate.status for candidate in load_candidates(candidates_path)] == [
        "dropped",
        "approved",
        "pending",
    ]
    assert app.text_area(key="question").value == "How many workweeks of leave? (a:7:0)"


def test_edits_are_kept_when_approving(app, paths):
    _, golden_path = paths
    app.run()

    app.text_area(key="question").set_value("How long is FMLA leave?")
    app.text_area(key="reference_answer").set_value("Twelve workweeks.")
    app.selectbox(key="type").set_value("factoid")
    app.selectbox(key="difficulty").set_value("medium")
    app.button(key="approve").click().run()

    item = load_golden_items(golden_path)[-1]
    assert (item.question, item.reference_answer) == (
        "How long is FMLA leave?",
        "Twelve workweeks.",
    )
    assert (item.type, item.difficulty) == ("factoid", "medium")


def test_reject_marks_the_candidate_and_leaves_the_golden_set_alone(app, paths):
    candidates_path, golden_path = paths
    golden_before = golden_path.read_text(encoding="utf-8")
    app.run()

    app.button(key="reject").click().run()

    assert load_candidates(candidates_path)[1].status == "rejected"
    assert golden_path.read_text(encoding="utf-8") == golden_before


def test_an_empty_question_is_refused_with_a_message(app, paths):
    _, golden_path = paths
    golden_before = golden_path.read_text(encoding="utf-8")
    app.run()

    app.text_area(key="question").set_value("   ")
    app.button(key="approve").click().run()

    assert not app.exception
    assert len(app.error) == 1
    assert golden_path.read_text(encoding="utf-8") == golden_before


def test_says_when_nothing_is_left_to_review(app, paths):
    candidates_path, _ = paths
    write_candidates(candidates_path, [make_candidate("a:6:0", status="approved")])

    app.run()

    assert not app.exception
    assert any("Nothing left to review" in element.value for element in app.info)
