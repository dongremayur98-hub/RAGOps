"""Tests for the Streamlit page, run headless with Streamlit's AppTest.

The page is an API client (M4.5). Its client is put into the session state and calls the real
API app in this process (FastAPI's TestClient), over a RagService with real storage and fake
Gemini parts. Documents a test needs beforehand are ingested on that service directly.
"""

import tomllib
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from ragops.api.app import create_app
from ragops.api_client import RagOpsClient
from ragops.db.conversations import LOCAL_USER_ID
from ragops.generation.answer import ModelAnswer, ModelSentence
from ragops.worker import start_worker_thread

APP_PATH = str(Path(__file__).parent.parent / "app" / "streamlit_app.py")
LEAVE_TEXT = "Employees accrue annual leave every month."
HOSTILE = "See ![x](http://evil.example/a.png) <b>now</b>"


@pytest.fixture
def app(fake_service):
    app_test = AppTest.from_file(APP_PATH, default_timeout=30)
    client = RagOpsClient(http_client=TestClient(create_app(fake_service)))
    app_test.session_state["client"] = client
    return app_test


# A worker thread for the service, as the local API runs one, polling every 50 ms.
@pytest.fixture
def running_worker(fake_service):
    fake_service.settings = fake_service.settings.model_copy(update={"worker_poll_seconds": 0.05})
    thread, stop = start_worker_thread(fake_service)
    yield
    stop.set()
    thread.join(timeout=10)


# Every visible string that Streamlit would render as Markdown or HTML.
def rendered_markdown(app_test):
    values = []
    for element in (
        list(app_test.markdown) + list(app_test.caption) + list(app_test.sidebar.markdown)
    ):
        values.append(element.value)
    return values


def all_text(app_test):
    return [element.value for element in app_test.text] + [
        element.value for element in app_test.sidebar.text
    ]


def test_free_tier_banner_is_shown(app):
    app.run()

    assert not app.exception
    warnings = [element.value for element in app.sidebar.warning]
    assert any("public documents only" in warning for warning in warnings)


def test_ready_document_is_listed(app, fake_service, make_pdf):
    fake_service.ingest(make_pdf([LEAVE_TEXT]), "leave.pdf")

    app.run()

    assert any(line.startswith("leave.pdf · ready") for line in all_text(app))


def test_question_shows_answer_and_sources_as_plain_text(app, fake_service, make_pdf):
    fake_service.ingest(make_pdf([LEAVE_TEXT]), "leave.pdf")
    app.run()

    app.chat_input[0].set_value(LEAVE_TEXT).run()

    assert not app.exception
    texts = all_text(app)
    assert "Leave accrues every month. [S1]" in texts
    assert "S1: leave.pdf, page 1" in texts
    assert "strategy: vector" in texts  # the "How this was answered" panel (M3.5)
    assert any(text.startswith("total: ") for text in texts)


# Model output must never be rendered: a markdown image could leak data through its URL.
def test_markdown_and_html_in_an_answer_stay_literal(app, fake_service, fake_llm, make_pdf):
    fake_service.ingest(make_pdf([LEAVE_TEXT]), "leave.pdf")
    fake_llm.answer = ModelAnswer(
        answer_found=True, sentences=[ModelSentence(text=HOSTILE, source_ids=["S1"])]
    )
    app.run()

    app.chat_input[0].set_value(LEAVE_TEXT).run()

    assert HOSTILE + " [S1]" in all_text(app)
    for value in rendered_markdown(app):
        assert "evil.example" not in value
        assert "<b>" not in value


# Delete hides the document at once and queues the job that purges it.
def test_delete_button_removes_the_document(app, fake_service, make_pdf):
    fake_service.ingest(make_pdf([LEAVE_TEXT]), "leave.pdf")
    app.run()

    app.sidebar.button(key="delete-" + fake_service.list_documents()[0].id).click().run()

    assert not app.exception
    assert fake_service.list_documents() == []
    assert "No documents yet." in all_text(app)
    assert fake_service.jobs.claim("worker-test").kind == "purge"


def test_empty_question_shows_a_friendly_error(app):
    app.run()

    app.chat_input[0].set_value("   ").run()

    assert not app.exception
    assert any("empty" in element.value for element in app.error)


# Uploading runs only on the Ingest click, so a later rerun doesn't embed the file again; the
# page waits for the worker's job and reports it.
def test_upload_is_ingested_once_on_the_ingest_button(
    app, fake_service, fake_embedder, make_pdf, running_worker
):
    pdf_bytes = make_pdf([LEAVE_TEXT]).read_bytes()
    app.run()

    app.sidebar.file_uploader[0].set_value(("leave.pdf", pdf_bytes, "application/pdf")).run()
    assert fake_service.list_documents() == []
    app.sidebar.button(key="ingest").click().run()

    assert not app.exception
    assert [element.value for element in app.sidebar.success] == ["Ingested."]
    app.run()
    assert [record.filename for record in fake_service.list_documents()] == ["leave.pdf"]
    assert len(fake_embedder.calls) == 1


# A Word file is uploaded the same way and cited by section.
def test_a_docx_upload_is_cited_by_section(app, fake_service, make_docx, running_worker):
    docx_bytes = make_docx([("paragraph", LEAVE_TEXT)], filename="leave.docx").read_bytes()
    app.run()

    app.sidebar.file_uploader[0].set_value(("leave.docx", docx_bytes, "application/zip")).run()
    app.sidebar.button(key="ingest").click().run()
    app.chat_input[0].set_value(LEAVE_TEXT).run()

    assert not app.exception
    texts = all_text(app)
    assert "S1: leave.docx, section 1" in texts
    assert any(text.startswith("leave.docx · ready · 1 sections") for text in texts)


# A follow-up goes into the same conversation; "New conversation" starts another.
def test_follow_ups_share_a_conversation(app, fake_service, make_pdf):
    fake_service.ingest(make_pdf([LEAVE_TEXT]), "leave.pdf")
    app.run()

    app.chat_input[0].set_value(LEAVE_TEXT).run()
    app.chat_input[0].set_value("And for part-timers?").run()
    first_id = app.session_state["conversation_id"]
    app.sidebar.button(key="new-conversation").click().run()
    app.chat_input[0].set_value(LEAVE_TEXT).run()

    assert not app.exception
    conversations = fake_service.conversations.list_for_user(LOCAL_USER_ID)
    assert len(conversations) == 2
    assert len(fake_service.conversations.messages(first_id)) == 4


# When the API is not running, the page says how to start it instead of crashing.
def test_an_unreachable_api_is_explained(app):
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    app.session_state["client"] = RagOpsClient(
        http_client=httpx.Client(base_url="http://api", transport=httpx.MockTransport(refuse))
    )

    app.run()

    assert not app.exception
    assert any("python -m ragops.api" in element.value for element in app.error)


# The page spends the owner's Gemini quota and accepts uploads, so it must not be reachable
# from other machines on the network (Streamlit's default is every interface).
def test_server_listens_on_localhost_only():
    config_path = Path(__file__).parent.parent / ".streamlit" / "config.toml"

    config = tomllib.loads(config_path.read_text())

    assert config["server"]["address"] == "localhost"
