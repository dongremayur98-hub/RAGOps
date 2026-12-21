"""Tests for the run folder's answer store (resume without asking the model again)."""

from ragops.evaluation.answer_store import AnswerStore
from ragops.models import Answer, AnswerSentence, Citation, RetrievedChunk


def make_triple():
    chunk = RetrievedChunk(
        chunk_id="d1:2:0",
        document_id="d1",
        filename="leave.pdf",
        title="Leave",
        page_number=2,
        chunk_index=0,
        text="Employees accrue annual leave every month.",
        similarity=0.8123,
        kind="table",
        asset_id="a1",
    )
    citation = Citation("S1", "d1:2:0", "d1", "leave.pdf", "Leave", 2, asset_id="a1")
    answer = Answer(
        answer_found=True,
        sentences=[AnswerSentence(text="Leave accrues monthly.", source_ids=["S1"])],
        citations=[citation],
        sources=[chunk],
        abstain_reason=None,
        citation_problems=[],
        prompt_version="v9",
        input_tokens=4035,
        output_tokens=82,
        cost_usd=0.0014,
        trace_id="abc",
    )
    return answer, [chunk], {"retrieve": 0.5, "generate": 1.25}


def test_a_saved_answer_comes_back_equal_even_from_a_new_store_object(tmp_path):
    path = tmp_path / "answers.jsonl"
    triple = make_triple()
    AnswerStore(path).put("hr-001", "What is leave?", triple)

    assert AnswerStore(path).get("hr-001", "What is leave?") == triple


def test_a_missing_item_or_a_changed_question_is_a_miss(tmp_path):
    store = AnswerStore(tmp_path / "answers.jsonl")
    store.put("hr-001", "What is leave?", make_triple())

    assert store.get("hr-002", "What is leave?") is None
    assert store.get("hr-001", "What is payroll?") is None
    assert AnswerStore(tmp_path / "nothing-here.jsonl").get("hr-001", "x") is None


def test_the_latest_put_for_an_item_wins(tmp_path):
    store = AnswerStore(tmp_path / "answers.jsonl")
    first = make_triple()
    second = (first[0].__class__(**{**first[0].__dict__, "cost_usd": 0.5}), first[1], first[2])
    store.put("hr-001", "q", first)
    store.put("hr-001", "q", second)

    assert AnswerStore(tmp_path / "answers.jsonl").get("hr-001", "q")[0].cost_usd == 0.5
