"""The judge-labeling page (M2.4): label judged answers without seeing the judge's verdict.

Run from the repo root, after a judged run (scripts/run_eval.py with mode = "judged"):
    uv run streamlit run app/label_app.py

Labels are appended to eval/labels/judge_labels.jsonl (commit it): item ids, an answer hash
and your verdicts, never text. Then scripts/judge_agreement.py compares them with the judge.
The page makes no model calls. Questions, answers and sources are shown with st.text, which
renders no Markdown and no HTML: source text is untrusted document text.
"""

import json
from pathlib import Path

import streamlit as st

from ragops.evaluation.golden import load_golden_items
from ragops.evaluation.labeling import (
    METRIC_QUESTIONS,
    MIN_LABELS,
    append_label,
    labeling_queue,
    load_labels,
    new_label,
)
from ragops.evaluation.runner import read_rows

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RUNS = REPO_ROOT / "eval" / "runs"
DEFAULT_LABELS = REPO_ROOT / "eval" / "labels" / "judge_labels.jsonl"
YES_NO = ["yes", "no"]
CORRECTNESS_OPTIONS = ["correct", "partially_correct", "incorrect"]
VERDICT_KEYS = ("faithful", "citations_supported", "correctness", "relevant")

# Tests put temporary paths into the session state.
runs_dir = st.session_state.get("runs_dir", DEFAULT_RUNS)
labels_path = st.session_state.get("labels_path", DEFAULT_LABELS)


# Judged runs that still have their items.jsonl, newest first.
def judged_runs(folder: Path) -> list[Path]:
    runs = []
    if not folder.exists():
        return runs
    for run_folder in sorted(folder.iterdir(), reverse=True):
        summary_path = run_folder / "summary.json"
        if not summary_path.exists() or not (run_folder / "items.jsonl").exists():
            continue
        if json.loads(summary_path.read_text()).get("mode") == "judged":
            runs.append(run_folder)
    return runs


# The golden items a run used, by id. A relative dataset path is relative to the repo root.
def run_items(run_folder: Path) -> dict:
    config = json.loads((run_folder / "config.json").read_text())["config"]
    dataset = Path(config["dataset"])
    if not dataset.is_absolute():
        dataset = REPO_ROOT / dataset
    return {item.id: item for item in load_golden_items(dataset)}


# Button callback: saves the label shown on the page, then clears the choices.
def save(row: dict, run_id: str, has_reference: bool) -> None:
    labeler = st.session_state.get("labeler", "").strip()
    choices = {key: st.session_state.get(key) for key in VERDICT_KEYS}
    needed = ["faithful", "citations_supported"]
    if has_reference:
        needed += ["correctness", "relevant"]
    if not labeler or any(choices[key] is None for key in needed):
        st.session_state["label_message"] = ("error", "Enter your name and answer every question.")
        return
    append_label(
        labels_path,
        new_label(
            row,
            run_id,
            labeler,
            faithful=choices["faithful"] == "yes",
            citations_supported=choices["citations_supported"] == "yes",
            correctness=choices["correctness"] if has_reference else None,
            relevant=(choices["relevant"] == "yes") if has_reference else None,
        ),
    )
    for key in VERDICT_KEYS:
        st.session_state.pop(key, None)
    st.session_state["label_message"] = ("success", f"Saved the label for {row['id']}.")


st.title("Label judged answers")
st.caption("The judge's verdict is hidden, so it can't sway you. Judge only from what is shown.")

message = st.session_state.pop("label_message", None)
if message is not None:
    getattr(st, message[0])(message[1])

runs = judged_runs(runs_dir)
if not runs:
    st.info(
        "No judged run yet. Run: uv run python scripts/run_eval.py "
        "--config eval/configs/baseline-judged.toml"
    )
    st.stop()

run_folder = st.selectbox("Run", runs, format_func=lambda path: path.name)
st.text_input("Your name or initials", key="labeler")
rows = read_rows(run_folder / "items.jsonl")
labels = load_labels(labels_path)
queue = labeling_queue(rows, labels)
judged_count = sum(1 for row in rows if row.get("judgement"))
st.caption(
    f"{judged_count - len(queue)} of {judged_count} judged answers in this run are labeled; "
    f"{len(labels)} labels in total ({MIN_LABELS} needed before a judge metric can be trusted)."
)
if not queue:
    st.success("Every judged answer in this run is labeled.")
    st.stop()

row = queue[0]
item = run_items(run_folder)[row["id"]]
has_reference = bool(item.reference_answer.strip())

st.subheader(f"{row['id']} ({row['type']})")
st.markdown("**Question**")
st.text(item.question)
st.markdown("**Reference answer**")
st.text(item.reference_answer if has_reference else "(none: an unanswerable item)")
st.markdown("**Answer**")
for number, sentence in enumerate(row["sentences"], start=1):
    st.text(f"{number}. {sentence['text']}  [{', '.join(sentence['source_ids'])}]")
st.markdown("**Sources the model saw**")
for source in row.get("sources", []):
    with st.expander(f"{source['source_id']}: {source['filename']}, page {source['page_number']}"):
        st.text(source["text"])

st.radio(METRIC_QUESTIONS["faithful"], YES_NO, index=None, key="faithful", horizontal=True)
st.radio(
    METRIC_QUESTIONS["citations_supported"],
    YES_NO,
    index=None,
    key="citations_supported",
    horizontal=True,
)
if has_reference:
    st.radio(
        METRIC_QUESTIONS["correctness"],
        CORRECTNESS_OPTIONS,
        index=None,
        key="correctness",
        horizontal=True,
    )
    st.radio(METRIC_QUESTIONS["relevant"], YES_NO, index=None, key="relevant", horizontal=True)
st.button(
    "Save label",
    type="primary",
    on_click=save,
    args=(row, run_folder.name, has_reference),
)
