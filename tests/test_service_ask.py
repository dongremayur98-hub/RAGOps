"""Integration tests for RagService: ingest → ask → delete, with a real registry, file store
and Chroma index, and fakes for Gemini (FakeEmbedder, FakeLLM)."""

import json

import pytest

from ragops.auth.access import operator_access
from ragops.db.documents import DocumentNotFoundError
from ragops.service import InvalidQuestionError

OPERATOR = operator_access()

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
    service.ingest(OPERATOR, make_pdf([LEAVE_TEXT], title="Leave Policy"), "leave.pdf")

    answer = service.ask(OPERATOR, LEAVE_TEXT)

    assert answer.answer_found is True
    assert [citation.filename for citation in answer.citations] == ["leave.pdf"]
    assert answer.citations[0].page_number == 1
    assert answer.trace_id


def test_document_filter_limits_the_sources(service, make_pdf):
    first = service.ingest(OPERATOR, make_pdf([LEAVE_TEXT], filename="a.pdf"), "a.pdf")
    second = service.ingest(
        OPERATOR, make_pdf(["Invoices need approval."], filename="b.pdf"), "b.pdf"
    )

    answer = service.ask(OPERATOR, LEAVE_TEXT, document_ids=[second.record.id])

    for source in answer.sources:
        assert source.document_id == second.record.id
    assert first.record.id not in {source.document_id for source in answer.sources}


@pytest.mark.parametrize("question", ["", "   \n\t  ", "\x00\x07"])
def test_empty_questions_are_rejected(service, question):
    with pytest.raises(InvalidQuestionError):
        service.ask(OPERATOR, question)


def test_too_long_question_is_rejected(service):
    with pytest.raises(InvalidQuestionError):
        service.ask(OPERATOR, "x" * 2001)


# Control characters are removed before the question reaches the model.
def test_control_characters_are_stripped(service, make_pdf, fake_llm):
    service.ingest(OPERATOR, make_pdf([LEAVE_TEXT]), "leave.pdf")

    service.ask(OPERATOR, LEAVE_TEXT + "\x00\x1b")

    assert "\x00" not in fake_llm.prompts[0]
    assert "\x1b" not in fake_llm.prompts[0]


# Traces help debugging but must never hold the question or document text.
def test_trace_line_records_ids_without_question_or_document_text(service, make_pdf, tmp_path):
    service.ingest(OPERATOR, make_pdf([LEAVE_TEXT]), "leave.pdf")

    answer = service.ask(OPERATOR, LEAVE_TEXT)

    lines = read_trace_lines(tmp_path)
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["trace_id"] == answer.trace_id
    assert record["question_sha256"]
    assert record["retrieved"][0]["chunk_id"]
    assert record["prompt_version"] == "answer-v1"
    assert LEAVE_TEXT not in lines[0]


def test_delete_leaves_no_chunks_file_or_row_and_is_never_cited_again(service, make_pdf):
    result = service.ingest(OPERATOR, make_pdf([LEAVE_TEXT]), "leave.pdf")
    document_id = result.record.id

    service.delete_document(OPERATOR, document_id)

    assert service.vector_index.count(document_id) == 0
    assert not service.file_store.path_for(document_id).exists()
    assert service.registry.get(document_id) is None
    assert service.list_documents(OPERATOR) == []
    answer = service.ask(OPERATOR, LEAVE_TEXT)
    assert answer.answer_found is False
    assert answer.citations == []


def test_deleting_an_unknown_document_raises(service):
    with pytest.raises(DocumentNotFoundError):
        service.delete_document(OPERATOR, "00000000-0000-4000-8000-000000000000")
