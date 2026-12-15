"""Tests for the judge-labeling page, run headless with Streamlit's AppTest."""

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from ragops.evaluation.golden import GoldenItem, write_golden_items
from ragops.evaluation.labeling import load_labels

APP_PATH = str(Path(__file__).parent.parent / "app" / "label_app.py")
HOSTILE_SOURCE = "Leave accrues monthly. ![x](http://evil.example/a.png) <b>now</b>"


def make_run(tmp_path):
    dataset = tmp_path / "golden.jsonl"
    item = GoldenItem(
        id="hr-001",
        question="How does leave accrue?",
        answerable=True,
        reference_answer="Monthly.",
        evidence=[{"file": "hr/leave.pdf", "page": 1, "quote": "accrues monthly"}],
        department="hr",
        type="factoid",
        difficulty="easy",
        source="human",
        reviewed=True,
        split="dev",
    )
    write_golden_items(dataset, [item])
    run = tmp_path / "runs" / "20261216T000000Z_baseline-judged_abcd1234"
    run.mkdir(parents=True)
    (run / "config.json").write_text(
        json.dumps({"config": {"dataset": str(dataset)}, "settings": {}})
    )
    (run / "summary.json").write_text(json.dumps({"mode": "judged"}))
    row = {
        "id": "hr-001",
        "type": "factoid",
        "sentences": [{"text": "Leave accrues monthly.", "source_ids": ["S1"]}],
        "sources": [
            {
                "source_id": "S1",
                "chunk_id": "d:1:0",
                "filename": "leave.pdf",
                "page_number": 1,
                "text": HOSTILE_SOURCE,
            }
        ],
        "judgement": {
            "faithfulness": 0.123,
            "citation_accuracy": 1.0,
            "correctness": "correct",
            "relevance": 5,
        },
    }
    (run / "items.jsonl").write_text(json.dumps(row) + "\n")
    return tmp_path / "runs"


def start(tmp_path):
    app = AppTest.from_file(APP_PATH)
    app.session_state["runs_dir"] = make_run(tmp_path)
    app.session_state["labels_path"] = tmp_path / "labels.jsonl"
    return app.run()


# Sources are shown as plain text, and the judge's verdict never appears on the page.
def test_page_shows_the_answer_and_sources_as_text_but_hides_the_judge(tmp_path):
    app = start(tmp_path)

    texts = [element.value for element in app.text]
    assert "How does leave accrue?" in texts
    assert HOSTILE_SOURCE in texts
    assert not any("0.123" in text for text in texts)
    assert not any("0.123" in markdown.value for markdown in app.markdown)


def test_saving_needs_every_answer(tmp_path):
    app = start(tmp_path)
    app.text_input[0].input("MD")
    app.button[0].click().run()

    assert app.error[0].value.startswith("Enter your name")
    assert load_labels(tmp_path / "labels.jsonl") == []


def test_saving_a_label_appends_it_and_empties_the_queue(tmp_path):
    app = start(tmp_path)
    app.text_input[0].input("MD")
    app.radio(key="faithful").set_value("yes")
    app.radio(key="citations_supported").set_value("yes")
    app.radio(key="correctness").set_value("partially_correct")
    app.radio(key="relevant").set_value("no")
    app.button[0].click().run()

    (label,) = load_labels(tmp_path / "labels.jsonl")
    assert (label.item_id, label.labeler, label.faithful) == ("hr-001", "MD", True)
    assert (label.correctness, label.relevant) == ("partially_correct", False)
    assert "Every judged answer in this run is labeled." in [s.value for s in app.success]
