"""Tests for the UI's pure formatting helpers (no Streamlit needed)."""

from dataclasses import replace
from types import SimpleNamespace

import httpx

from ragops.api_client import ApiError
from ragops.ingestion.validation import InvalidFileError
from ragops.models import Answer, AnswerSentence, Citation, DocumentRecord
from ragops.presentation import (
    ABSTAIN_MESSAGES,
    MAX_THUMBNAILS,
    answer_lines,
    cited_assets,
    context_heading,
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


# A table, figure or scanned page says so next to its citation and in the context inspector,
# and its asset is offered as a thumbnail once (P6).
def test_tables_and_figures_are_labelled_and_offered_as_thumbnails():
    table = SimpleNamespace(
        kind="table", asset_id="a1", filename="p15.pdf", page_number=29, similarity=0.81
    )
    text = SimpleNamespace(kind="text", asset_id=None, filename="p15.pdf", page_number=4)
    answer = SimpleNamespace(
        citations=[
            Citation("S1", "d:4:0", "d", "p15.pdf", "P15", 4),
            Citation("S2", "d:29:1", "d", "p15.pdf", "P15", 29, asset_id="a1"),
            Citation("S3", "d:29:2", "d", "p15.pdf", "P15", 29, asset_id="a1"),
        ],
        sources=[text, table, table],
    )

    assert source_lines(answer) == [
        "S1: p15.pdf, page 4",
        "S2: p15.pdf, page 29, table",
        "S3: p15.pdf, page 29, table",
    ]
    assert context_heading(1, table) == "S2 · p15.pdf · page 29 · table · similarity 0.810"
    assert cited_assets(answer) == [("S2", "a1")]


def test_thumbnails_are_capped():
    citations = []
    for number in range(1, MAX_THUMBNAILS + 3):
        citations.append(Citation(f"S{number}", "c", "d", "a.pdf", "A", 1, asset_id=f"a{number}"))

    shown = cited_assets(SimpleNamespace(citations=citations, sources=[]))

    assert [source_id for source_id, _ in shown] == ["S1", "S2", "S3"][:MAX_THUMBNAILS]


# A Word or Markdown file is cited by section, and its size is counted in sections.
def test_docx_and_markdown_are_shown_by_section():
    answer = make_answer()
    answer.citations[0] = Citation("S1", "d:4:0", "d", "leave.docx", "Leave", 4)
    record = replace(make_record(), filename="guide.md")

    assert source_lines(answer) == ["S1: leave.docx, section 4"]
    assert document_line(record) == "guide.md · ready · 12 sections · 30 chunks"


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


# The API's own messages are shown as they are; a server error adds its request id, and an
# API that is not running says how to start it.
def test_api_errors_are_shown_with_their_message():
    assert friendly_error(ApiError(400, "invalid_file", "only PDF, Word", "r1")) == "only PDF, Word"
    server_error = friendly_error(ApiError(500, "internal_error", "Something went wrong.", "r2"))
    assert server_error == "Something went wrong. (request r2)"
    assert "python -m ragops.api" in friendly_error(httpx.ConnectError("refused"))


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
