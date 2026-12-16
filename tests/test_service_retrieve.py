"""Tests for RagService.retrieve: each retrieval strategy, document filters and similarities.

Real Chroma and real BM25; fake Gemini parts (conftest.py). The fake embedder gives a question
equal to a chunk's text that chunk's own vector (similarity 1.0).
"""

import json

import pytest

from ragops.auth.access import operator_access
from ragops.models import SearchScope

OPERATOR = operator_access()

PAYROLL_TEXT = "Payroll taxes are withheld from every paycheck."
LEAVE_TEXT = "Employees accrue annual leave every month."
INVOICE_TEXT = "Invoices need approval."
STRATEGIES = ["vector", "bm25", "hybrid_rrf", "hybrid_relative"]


# Switches the service to another strategy, as RAGOPS_RETRIEVAL_STRATEGY would.
def use_strategy(service, strategy):
    service.settings = service.settings.model_copy(update={"retrieval_strategy": strategy})
    return service


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_every_strategy_finds_the_matching_page_first(fake_service, make_pdf, strategy):
    fake_service.ingest(OPERATOR, make_pdf([PAYROLL_TEXT, LEAVE_TEXT]), "leave.pdf")
    use_strategy(fake_service, strategy)

    retrieved, stage_seconds = fake_service.retrieve(OPERATOR, LEAVE_TEXT)

    assert retrieved[0].page_number == 2
    assert "embed_query" in stage_seconds


# The abstention gate and the score shown to users are cosine similarities, so chunks found
# only by BM25 must carry theirs too, not a BM25 or fused score.
@pytest.mark.parametrize("strategy", ["bm25", "hybrid_rrf", "hybrid_relative"])
def test_retrieved_chunks_carry_their_cosine_similarity(fake_service, make_pdf, strategy):
    result = fake_service.ingest(OPERATOR, make_pdf([PAYROLL_TEXT, LEAVE_TEXT]), "leave.pdf")
    query_vector = fake_service.embed_query(LEAVE_TEXT)
    expected = {}
    everything = SearchScope(OPERATOR.tenant_id, frozenset({result.record.id}))
    for chunk in fake_service.vector_index.search(query_vector, 10, everything):
        expected[chunk.chunk_id] = chunk.similarity
    use_strategy(fake_service, strategy)

    retrieved, _stage_seconds = fake_service.retrieve(OPERATOR, LEAVE_TEXT)

    assert retrieved[0].similarity == pytest.approx(1.0, abs=1e-5)
    for chunk in retrieved:
        assert chunk.similarity == pytest.approx(expected[chunk.chunk_id], abs=1e-5)


# Filter strictness: a filtered-out document never comes back, even when it is the only
# one that matches. (BM25Retriever's own filter only zeroes scores, so it can leak.)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_document_filter_is_strict(fake_service, make_pdf, strategy):
    fake_service.ingest(OPERATOR, make_pdf([LEAVE_TEXT], filename="a.pdf"), "a.pdf")
    invoices = fake_service.ingest(OPERATOR, make_pdf([INVOICE_TEXT], filename="b.pdf"), "b.pdf")
    use_strategy(fake_service, strategy)

    retrieved, _stage_seconds = fake_service.retrieve(OPERATOR, LEAVE_TEXT, [invoices.record.id])

    for chunk in retrieved:
        assert chunk.document_id == invoices.record.id
    if strategy == "bm25":
        assert retrieved == []  # the invoice shares no word with the question


def test_ask_with_bm25_answers_and_traces_the_strategy(fake_service, make_pdf, tmp_path):
    fake_service.ingest(OPERATOR, make_pdf([LEAVE_TEXT]), "leave.pdf")
    use_strategy(fake_service, "bm25")

    answer = fake_service.ask(OPERATOR, LEAVE_TEXT)

    assert answer.answer_found is True
    trace_path = next((tmp_path / "traces").glob("*.jsonl"))
    record = json.loads(trace_path.read_text().splitlines()[0])
    assert record["retrieval_strategy"] == "bm25"
    assert "keyword_search" in record["stage_seconds"]


class FakeReranker:
    """Orders candidates by a fixed rule, or fails; records how many it was given."""

    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def rerank(self, query, texts, top_n):
        from ragops.retrieval.rerank import RerankError

        self.calls.append((query, list(texts), top_n))
        if self.fail:
            raise RerankError("reranking failed: ConnectError")
        # Prefers the text that mentions payroll, whatever the question.
        order = sorted(range(len(texts)), key=lambda i: "Payroll" not in texts[i])
        return [(position, 1.0 - rank / 10) for rank, position in enumerate(order[:top_n])]


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_the_reranker_orders_the_candidates(fake_service, make_pdf, strategy):
    fake_service.ingest(OPERATOR, make_pdf([PAYROLL_TEXT, LEAVE_TEXT]), "leave.pdf")
    use_strategy(fake_service, strategy)
    fake_service.settings = fake_service.settings.model_copy(update={"retrieval_top_k": 1})
    reranker = FakeReranker()
    fake_service.rerank = reranker.rerank

    retrieved, stage_seconds = fake_service.retrieve(OPERATOR, LEAVE_TEXT)

    assert retrieved[0].text.startswith("Payroll")  # the reranker's choice, not the vector's
    assert "rerank" in stage_seconds
    assert reranker.calls[0][2] == 1  # it is asked for retrieval_top_k
    assert len(reranker.calls[0][1]) == 2  # every candidate (both chunks), not just the top 1


# If the reranker fails, the question is still answered from the original order, and the
# trace shows that reranking was skipped.
def test_a_failing_reranker_keeps_the_original_order(fake_service, make_pdf, tmp_path):
    fake_service.ingest(OPERATOR, make_pdf([PAYROLL_TEXT, LEAVE_TEXT]), "leave.pdf")
    fake_service.rerank = FakeReranker(fail=True).rerank

    answer = fake_service.ask(OPERATOR, LEAVE_TEXT)

    assert answer.answer_found is True
    assert answer.sources[0].page_number == 2  # the vector order
    trace_path = next((tmp_path / "traces").glob("*.jsonl"))
    record = json.loads(trace_path.read_text().splitlines()[0])
    assert "rerank_skipped" in record["stage_seconds"]
    assert "rerank" not in record["stage_seconds"]


def latest_trace(tmp_path):
    trace_path = next((tmp_path / "traces").glob("*.jsonl"))
    return json.loads(trace_path.read_text().splitlines()[-1])


# "And the other one?" alone can't be searched; rewritten with the history it finds page 2.
def test_a_follow_up_is_rewritten_before_retrieval(fake_service, fake_llm, make_pdf, tmp_path):
    fake_service.ingest(OPERATOR, make_pdf([PAYROLL_TEXT, LEAVE_TEXT]), "leave.pdf")
    fake_llm.rewrite = LEAVE_TEXT

    answer = fake_service.ask(
        OPERATOR, "And the other one?", history=["How are payroll taxes withheld?"]
    )

    assert answer.sources[0].page_number == 2
    assert "How are payroll taxes withheld?" in fake_llm.prompts[0]
    record = latest_trace(tmp_path)
    assert record["question_rewritten"] is True
    assert "rewrite_follow_up" in record["stage_seconds"]


def test_follow_up_rewriting_can_be_switched_off(fake_service, fake_llm, make_pdf, tmp_path):
    fake_service.ingest(OPERATOR, make_pdf([LEAVE_TEXT]), "leave.pdf")
    fake_service.settings = fake_service.settings.model_copy(update={"follow_up_rewriting": False})

    fake_service.ask(OPERATOR, LEAVE_TEXT, history=["An earlier question?"])

    assert len(fake_llm.prompts) == 1  # only the answer call
    assert latest_trace(tmp_path)["question_rewritten"] is False


# The rewritten query decides what is found; similarity is still to the question as asked.
def test_rewrite_searches_the_rewritten_query(fake_service, fake_llm, make_pdf):
    fake_service.ingest(OPERATOR, make_pdf([PAYROLL_TEXT, LEAVE_TEXT]), "leave.pdf")
    fake_service.settings = fake_service.settings.model_copy(update={"query_transform": "rewrite"})
    fake_llm.rewrite = PAYROLL_TEXT

    retrieved, stage_seconds = fake_service.retrieve(OPERATOR, LEAVE_TEXT)

    assert retrieved[0].page_number == 1  # the payroll page, found by the rewrite
    assert retrieved[0].similarity < 0.99  # cosine to the leave question, not to the rewrite
    assert "transform_query" in stage_seconds


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_multi_query_searches_every_phrasing(fake_service, fake_llm, make_pdf, strategy):
    fake_service.ingest(OPERATOR, make_pdf([PAYROLL_TEXT, LEAVE_TEXT, INVOICE_TEXT]), "leave.pdf")
    use_strategy(fake_service, strategy)
    fake_service.settings = fake_service.settings.model_copy(
        update={"query_transform": "multi_query", "retrieval_top_k": 3}
    )
    fake_llm.alternatives = [INVOICE_TEXT, PAYROLL_TEXT]

    retrieved, _stage_seconds = fake_service.retrieve(OPERATOR, LEAVE_TEXT)

    assert {chunk.page_number for chunk in retrieved} == {1, 2, 3}  # each phrasing found its page


def test_neighbor_expansion_changes_the_context_not_the_retrieval(fake_service, make_pdf):
    fake_service.settings = fake_service.settings.model_copy(
        update={
            "context_expansion": "neighbors",
            "chunk_size_tokens": 128,
            "chunk_overlap_tokens": 0,
            "retrieval_top_k": 1,
        }
    )
    long_page = "\n".join(f"Line {number} of the leave policy text." for number in range(45))
    fake_service.ingest(OPERATOR, make_pdf([long_page]), "leave.pdf")
    assert fake_service.vector_index.count() > 1  # several chunks on one page

    answer, retrieved, stage_seconds = fake_service.ask_with_details(OPERATOR, "leave policy")

    expanded = answer.sources[0]
    assert retrieved[0].text in expanded.text  # retrieval metrics see the plain chunk
    assert len(expanded.text) > len(retrieved[0].text)  # a neighbor was added
    assert expanded.chunk_id == retrieved[0].chunk_id  # the citation is unchanged
    assert "expand_context" in stage_seconds
