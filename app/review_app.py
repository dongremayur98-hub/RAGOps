"""The golden-set review page: approve, edit or reject drafted candidates one at a time.

Run from the repo root, after scripts/draft_candidates.py:
    uv run streamlit run app/review_app.py

Approved items are added to eval/datasets/golden_v1.jsonl (commit them); the candidates file
records what was reviewed. The page makes no model calls. Drafted text is document text, so it
is shown with st.text and in text areas, which render no Markdown and no HTML.
"""

from pathlib import Path

import streamlit as st

from ragops.evaluation.candidates import approve_candidate, load_candidates, reject_candidate

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CANDIDATES = REPO_ROOT / "eval" / "datasets" / "candidates" / "golden_v1_candidates.jsonl"
DEFAULT_GOLDEN = REPO_ROOT / "eval" / "datasets" / "golden_v1.jsonl"
EDITABLE_FIELDS = ("question", "reference_answer", "type", "difficulty")
TYPE_OPTIONS = ["factoid", "numeric", "table"]
DIFFICULTY_OPTIONS = ["easy", "medium", "hard"]
# Above this share of the passage's words, the question probably copies its wording.
HIGH_OVERLAP = 0.8

# Tests put temporary paths into the session state.
candidates_path = st.session_state.get("candidates_path", DEFAULT_CANDIDATES)
golden_path = st.session_state.get("golden_path", DEFAULT_GOLDEN)


# Drops the edit boxes' values, so the next candidate starts from its own draft.
def forget_edits() -> None:
    for name in EDITABLE_FIELDS:
        st.session_state.pop(name, None)


# Button callbacks run once per click, before the page is drawn again, so a rerun never
# approves twice. Each is bound to the chunk id the page showed.
def approve(chunk_id: str) -> None:
    edits = {}
    for name in EDITABLE_FIELDS:
        edits[name] = st.session_state[name]
    if not edits["question"].strip() or not edits["reference_answer"].strip():
        st.session_state["review_message"] = (
            "error",
            "Not added: the question and the reference answer can't be empty.",
        )
        return
    item = approve_candidate(candidates_path, golden_path, chunk_id, edits)
    forget_edits()
    if item is None:
        st.session_state["review_message"] = ("info", "That draft was already reviewed.")
    else:
        st.session_state["review_message"] = ("success", f"Added {item.id} ({item.split}).")


def reject(chunk_id: str) -> None:
    reject_candidate(candidates_path, chunk_id)
    forget_edits()
    st.session_state["review_message"] = ("info", "Rejected.")


st.set_page_config(page_title="RAGOps golden review")
st.title("Golden set review")
st.caption("Approved items are added to eval/datasets/golden_v1.jsonl, ready to commit.")

message = st.session_state.pop("review_message", None)
if message is not None:
    kind, text = message
    if kind == "error":
        st.error(text)
    elif kind == "success":
        st.success(text)
    else:
        st.info(text)

candidates = load_candidates(candidates_path)
counts = {"pending": 0, "approved": 0, "rejected": 0, "dropped": 0}
pending = []
for candidate in candidates:
    counts[candidate.status] += 1
    if candidate.status == "pending":
        pending.append(candidate)
st.text(" · ".join(f"{count} {status}" for status, count in counts.items()))

if not pending:
    st.info("Nothing left to review. Draft more with scripts/draft_candidates.py.")
    st.stop()

candidate = pending[0]
st.text(
    f"{candidate.file}, page {candidate.page} · {candidate.department}"
    f" · question overlap {candidate.question_overlap:.0%}"
)
st.subheader("Source passage")
st.text(candidate.source_text)
st.subheader("Evidence quote")
st.text(candidate.quote)
if candidate.question_overlap >= HIGH_OVERLAP:
    st.warning("The question reuses most of the passage's words. Consider rewording it.")

st.text_area("Question", candidate.question, key="question")
st.text_area("Reference answer", candidate.reference_answer, key="reference_answer")
st.selectbox("Type", TYPE_OPTIONS, index=TYPE_OPTIONS.index(candidate.type), key="type")
st.selectbox(
    "Difficulty",
    DIFFICULTY_OPTIONS,
    index=DIFFICULTY_OPTIONS.index(candidate.difficulty),
    key="difficulty",
)
approve_column, reject_column = st.columns(2)
approve_column.button(
    "Approve", key="approve", type="primary", on_click=approve, args=(candidate.chunk_id,)
)
reject_column.button("Reject", key="reject", on_click=reject, args=(candidate.chunk_id,))
