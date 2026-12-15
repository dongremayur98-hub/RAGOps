"""Tests for the UI's pure formatting helpers (no Streamlit needed)."""

from ragops.ingestion.validation import InvalidFileError
from ragops.models import Answer, AnswerSentence, Citation, DocumentRecord
from ragops.presentation import (
    ABSTAIN_MESSAGES,
    answer_lines,
    check_upload_size,
    document_line,
    friendly_error,
    source_lines,
)
from ragops.providers.gemini import CallCapExceededError, CostCapExceededError
from ragops.service import InvalidQuestionError


def make_answer(found=True, sentences=None, reason=None):
    sentences = sentences or [AnswerSentence("Leave is paid.", ["S1", "S2"])]
    citations = [Citation("S1", "d:4:0", "d", "leave.pdf", "Leave", 4)]
    return Answer(
        answer_found=found,
        sentences=sentences if found else [],
        citations=citations if found else [],
        sources=[],
        abstain_reason=reason,
        citation_problems=[],
        prompt_version="answer-v1",
    )


def make_record(status="ready", error_message=None):
    return DocumentRecord(
        id="d",
        filename="leave.pdf",
        title="Leave",
        sha256="a" * 64,
        size_bytes=10,
        page_count=12,
        chunk_count=30 if status == "ready" else None,
        status=status,
        error_message=error_message,
        parser_version=None,
        chunker_id=None,
        embedding_model=None,
        embedding_dim=None,
        collection_name=None,
        created_at="2026-12-15T10:00:00+00:00",
        updated_at="2026-12-15T10:00:00+00:00",
        version_id="d",
        version_no=1,
        current_version_id="d" if status == "ready" else None,
        deleted_at=None,
    )


def test_answer_lines_carry_their_source_marks():
    assert answer_lines(make_answer()) == ["Leave is paid. [S1, S2]"]


def test_every_abstain_reason_has_a_message():
    for reason, message in ABSTAIN_MESSAGES.items():
        assert answer_lines(make_answer(found=False, reason=reason)) == [message]
        assert message.startswith("I don't know")


# The UI renders these lines with st.text; the helper must not alter what the model said.
def test_markdown_and_html_in_a_sentence_are_kept_literally():
    hostile = "See ![x](http://evil/a.png) <b>now</b>"
    answer = make_answer(sentences=[AnswerSentence(hostile, ["S1"])])

    assert answer_lines(answer) == [hostile + " [S1]"]


def test_source_lines_show_file_and_page():
    assert source_lines(make_answer()) == ["S1: leave.pdf, page 4"]


def test_document_line_shows_status_size_and_failure_reason():
    assert document_line(make_record()) == "leave.pdf · ready · 12 pages · 30 chunks"
    failed = document_line(make_record("failed", "IngestionError: no extractable text"))
    assert failed == "leave.pdf · failed · 12 pages · IngestionError: no extractable text"


# A raw API error can run to 1,000 characters; the list shows its start, the registry keeps
# all of it.
def test_document_line_shortens_a_long_failure_reason():
    long_error = "ClientError: 429 RESOURCE_EXHAUSTED. " + "details " * 150

    line = document_line(make_record("failed", long_error))

    assert line.startswith("leave.pdf · failed · 12 pages · ClientError: 429 RESOURCE_EXHAUSTED.")
    assert line.endswith("…")
    assert len(line) < 200


def test_upload_size_is_checked_before_writing():
    assert check_upload_size(25 * 1024 * 1024, 25) is None
    assert "larger than 25 MB" in check_upload_size(25 * 1024 * 1024 + 1, 25)


def test_friendly_errors():
    assert friendly_error(InvalidFileError("only PDF files are supported")) == (
        "only PDF files are supported"
    )
    assert friendly_error(InvalidQuestionError("the question is empty")) == "the question is empty"
    assert friendly_error(CostCapExceededError("budget")).startswith("Daily limit reached")
    assert friendly_error(CallCapExceededError("calls")).startswith("Daily limit reached")
    unknown = friendly_error(RuntimeError("secret details /path/key=abc"))
    assert "secret" not in unknown
    assert "RuntimeError" in unknown
