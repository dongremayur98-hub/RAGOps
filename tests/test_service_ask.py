"""Integration tests for RagService: ingest → ask → delete, with a real registry, file store
and Chroma index, and fakes for Gemini (FakeEmbedder, FakeLLM)."""

import json

import pytest

from ragops.service import InvalidQuestionError
from ragops.storage.document_registry import DocumentNotFoundError

LEAVE_TEXT = "Employees accrue annual leave every month."
QUESTION = "How does annual leave accrue?"


# The fake_service fixture (conftest.py) has real storage and fake Gemini parts.
@pytest.fixture
def service(fake_service):
    return fake_service


def read_trace_lines(tmp_path):
    lines = []
    for path in sorted((tmp_path / "traces").glob("*.jsonl")):
        lines.extend(path.read_text().splitlines())
    return lines


def test_ingest_then_ask_gives_a_cited_answer(service, make_pdf):
    service.ingest(make_pdf([LEAVE_TEXT], title="Leave Policy"), "leave.pdf")

    answer = service.ask(LEAVE_TEXT)

    assert answer.answer_found is True
    assert [citation.filename for citation in answer.citations] == ["leave.pdf"]
    assert answer.citations[0].page_number == 1
    assert answer.trace_id


def test_document_filter_limits_the_sources(service, make_pdf):
    first = service.ingest(make_pdf([LEAVE_TEXT], filename="a.pdf"), "a.pdf")
    second = service.ingest(make_pdf(["Invoices need approval."], filename="b.pdf"), "b.pdf")

    answer = service.ask(LEAVE_TEXT, document_ids=[second.record.id])

    for source in answer.sources:
        assert source.document_id == second.record.id
    assert first.record.id not in {source.document_id for source in answer.sources}


@pytest.mark.parametrize("question", ["", "   \n\t  ", "\x00\x07"])
def test_empty_questions_are_rejected(service, question):
    with pytest.raises(InvalidQuestionError):
        service.ask(question)


def test_too_long_question_is_rejected(service):
    with pytest.raises(InvalidQuestionError):
        service.ask("x" * 2001)


# Control characters are removed before the question reaches the model.
def test_control_characters_are_stripped(service, make_pdf, fake_llm):
    service.ingest(make_pdf([LEAVE_TEXT]), "leave.pdf")

    service.ask(LEAVE_TEXT + "\x00\x1b")

    assert "\x00" not in fake_llm.prompts[0]
    assert "\x1b" not in fake_llm.prompts[0]


# Traces help debugging but must never hold the question or document text.
def test_trace_line_records_ids_without_question_or_document_text(service, make_pdf, tmp_path):
    service.ingest(make_pdf([LEAVE_TEXT]), "leave.pdf")

    answer = service.ask(LEAVE_TEXT)

    lines = read_trace_lines(tmp_path)
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["trace_id"] == answer.trace_id
    assert record["question_sha256"]
    assert record["retrieved"][0]["chunk_id"]
    assert record["prompt_version"] == "answer-v1"
    assert LEAVE_TEXT not in lines[0]


def test_delete_leaves_no_chunks_file_or_row_and_is_never_cited_again(service, make_pdf):
    result = service.ingest(make_pdf([LEAVE_TEXT]), "leave.pdf")
    document_id = result.record.id

    service.delete_document(document_id)

    assert service.vector_index.count(document_id) == 0
    assert not service.file_store.path_for(document_id).exists()
    assert service.registry.get(document_id) is None
    assert service.list_documents() == []
    answer = service.ask(LEAVE_TEXT)
    assert answer.answer_found is False
    assert answer.citations == []


def test_deleting_an_unknown_document_raises(service):
    with pytest.raises(DocumentNotFoundError):
        service.delete_document("00000000-0000-4000-8000-000000000000")


# Neighbor expansion: with a window of 1 the chunks beside the hit join the prompt candidates.
# (Tested on _add_neighbors: ask() collapses newlines in a question, so a multi-line chunk's
# text can't be asked verbatim with the fake embedder.)
def test_neighbor_window_adds_the_chunks_beside_the_hit(fake_service, make_pdf):
    long_page = "\n".join(f"Line {number} of the long policy page." for number in range(40))
    fake_service.settings = fake_service.settings.model_copy(
        update={"chunk_size_tokens": 64, "chunk_overlap_tokens": 0, "context_neighbor_window": 1}
    )
    fake_service.ingest(make_pdf([long_page]), "long.pdf")
    chunks_by_index = {}
    for chunk in fake_service.vector_index.all_chunks():
        chunks_by_index[chunk.chunk_index] = chunk
    assert len(chunks_by_index) >= 3
    middle = chunks_by_index[1]
    hit = fake_service.vector_index.search(
        fake_service.embed_query(middle.text), 1, chunk_ids=[middle.id]
    )

    candidates = fake_service._add_neighbors(middle.text, hit)

    assert [chunk.chunk_index for chunk in candidates] == [1, 0, 2]
