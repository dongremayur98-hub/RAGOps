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
from ragops.auth.access import operator_access
from ragops.db.tables import DEFAULT_TENANT_ID
from ragops.generation.answer import ModelAnswer, ModelSentence
from ragops.models import AclEntry
from ragops.worker import start_worker_thread

OPERATOR = operator_access()

APP_PATH = str(Path(__file__).parent.parent / "app" / "streamlit_app.py")
LEAVE_TEXT = "Employees accrue annual leave every month."
HOSTILE = "See ![x](http://evil.example/a.png) <b>now</b>"


@pytest.fixture
def app(fake_service, auth_headers):
    app_test = AppTest.from_file(APP_PATH, default_timeout=30)
    client = RagOpsClient(
        http_client=TestClient(create_app(fake_service), headers=auth_headers("admin"))
    )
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
    fake_service.ingest(OPERATOR, make_pdf([LEAVE_TEXT]), "leave.pdf")

    app.run()

    assert any(line.startswith("leave.pdf · ready") for line in all_text(app))


def test_question_shows_answer_and_sources_as_plain_text(app, fake_service, make_pdf):
    fake_service.ingest(OPERATOR, make_pdf([LEAVE_TEXT]), "leave.pdf")
    app.run()

    app.chat_input[0].set_value(LEAVE_TEXT).run()

    assert not app.exception
    texts = all_text(app)
    assert "Leave accrues every month. [S1]" in texts
    assert "S1: leave.pdf, page 1" in texts
    assert "strategy: hybrid_rrf" in texts  # the "How this was answered" panel (M3.5)
    assert any(text.startswith("total: ") for text in texts)


# The thumbs buttons store a rating for the answer, and clicking the other one replaces it.
def test_thumbs_buttons_store_and_replace_a_rating(app, fake_service, make_pdf):
    fake_service.ingest(OPERATOR, make_pdf([LEAVE_TEXT]), "leave.pdf")
    app.run()
    app.chat_input[0].set_value(LEAVE_TEXT).run()
    trace_id = app.session_state["history"][0][1].trace_id

    app.button(key=f"rate-down-{trace_id}").click().run()
    assert app.session_state["ratings"] == {trace_id: "down"}

    app.button(key=f"rate-up-{trace_id}").click().run()
    assert app.session_state["ratings"] == {trace_id: "up"}
    assert not app.exception


# Model output must never be rendered: a markdown image could leak data through its URL.
def test_markdown_and_html_in_an_answer_stay_literal(app, fake_service, fake_llm, make_pdf):
    fake_service.ingest(OPERATOR, make_pdf([LEAVE_TEXT]), "leave.pdf")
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
    fake_service.ingest(OPERATOR, make_pdf([LEAVE_TEXT]), "leave.pdf")
    app.run()

    app.sidebar.button(key="delete-" + fake_service.list_documents(OPERATOR)[0].id).click().run()

    assert not app.exception
    assert fake_service.list_documents(OPERATOR) == []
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
    assert fake_service.list_documents(OPERATOR) == []
    app.sidebar.button(key="ingest").click().run()

    assert not app.exception
    assert [element.value for element in app.sidebar.success] == ["Ingested."]
    app.run()
    assert [record.filename for record in fake_service.list_documents(OPERATOR)] == ["leave.pdf"]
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
    fake_service.ingest(OPERATOR, make_pdf([LEAVE_TEXT]), "leave.pdf")
    app.run()

    app.chat_input[0].set_value(LEAVE_TEXT).run()
    app.chat_input[0].set_value("And for part-timers?").run()
    first_id = app.session_state["conversation_id"]
    app.sidebar.button(key="new-conversation").click().run()
    app.chat_input[0].set_value(LEAVE_TEXT).run()

    assert not app.exception
    client = app.session_state["client"]
    assert len(client.list_conversations()) == 2
    assert len(client.get_conversation(first_id).messages) == 4


# When the API is not running, the page says how to start it instead of crashing.
def test_an_unreachable_api_is_explained(app):
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    app.session_state["client"] = RagOpsClient(
        http_client=httpx.Client(
            base_url="http://api",
            transport=httpx.MockTransport(refuse),
            headers={"Authorization": "Bearer some-token"},
        )
    )

    app.run()

    assert not app.exception
    assert any("python -m ragops.api" in element.value for element in app.error)


# Without a login the page shows only the login form; a wrong password is refused, the right
# one opens the page, and "Log out" returns to the form.
def test_the_page_asks_for_a_login_first(fake_service, make_user, make_pdf):
    result = fake_service.ingest(OPERATOR, make_pdf([LEAVE_TEXT]), "leave.pdf")
    fake_service.set_acl(
        OPERATOR, result.record.id, [AclEntry("tenant", OPERATOR.tenant_id, "read")]
    )
    make_user("viewer", password="correct horse battery", email="vi@example.com")
    app_test = AppTest.from_file(APP_PATH, default_timeout=30)
    app_test.session_state["client"] = RagOpsClient(
        http_client=TestClient(create_app(fake_service))
    )
    app_test.run()
    assert not app_test.exception
    assert not app_test.sidebar.text  # no document list before the login

    app_test.text_input[0].set_value("vi@example.com")
    app_test.text_input[1].set_value("wrong password!")
    app_test.button[0].click().run()
    assert [element.value for element in app_test.error] == ["Incorrect email or password."]

    app_test.text_input[1].set_value("correct horse battery")
    app_test.button[0].click().run()
    assert not app_test.exception
    assert any(line.startswith("leave.pdf · ready") for line in all_text(app_test))

    app_test.sidebar.button(key="logout").click().run()
    assert not app_test.sidebar.text
    assert len(app_test.text_input) == 3


# A refused token (here: the user was deactivated) sends the page back to the login form with
# the API's message, instead of an error on every click.
def test_a_refused_login_returns_to_the_form(app, fake_service):
    app.run()
    me = app.session_state["client"].me()
    fake_service.users.update_user(DEFAULT_TENANT_ID, me.id, is_active=False)

    app.run()

    assert not app.exception
    assert not app.error
    assert [element.value for element in app.info] == [
        "Your login is not valid or has expired; log in again."
    ]
    assert len(app.text_input) == 3


# The page spends the owner's Gemini quota and accepts uploads, so it must not be reachable
# from other machines on the network (Streamlit's default is every interface).
def test_server_listens_on_localhost_only():
    config_path = Path(__file__).parent.parent / ".streamlit" / "config.toml"

    config = tomllib.loads(config_path.read_text())

    assert config["server"]["address"] == "localhost"


# --- the agent's clarifying question (M7.3 part 2) ---


# A service whose agent always runs, may pause, and asks "Which chamber?" before answering.
@pytest.fixture
def pausing_service(fake_service, sqlite_engine, make_pdf, tmp_path):
    from test_agent import ScriptedLLM
    from test_agent_clarification import ANSWER, APPENDIX, QUESTION_TEXT

    from ragops.agents.checkpoint import sqlite_checkpointer
    from ragops.agents.nodes import SubQuestions
    from ragops.db.clarifications import ClarificationRepository

    fake_service.ingest(OPERATOR, make_pdf([QUESTION_TEXT, APPENDIX]), "terms.pdf")
    fake_service.generate_json = ScriptedLLM(
        subs=[
            SubQuestions(questions=[QUESTION_TEXT], clarifying_question="Which chamber?"),
            SubQuestions(questions=[QUESTION_TEXT]),
        ],
        answers=[ANSWER],
    )
    fake_service.settings = fake_service.settings.model_copy(
        update={
            "agent_mode": "always",
            "agent_clarification": True,
            "min_similarity_to_answer": 0.0,
        }
    )
    fake_service.clarifications = ClarificationRepository(sqlite_engine)
    fake_service.checkpointer = sqlite_checkpointer(tmp_path / "checkpoints.sqlite3")
    return fake_service


def test_the_page_shows_the_agents_question_and_takes_the_next_input_as_the_reply(
    app, pausing_service
):
    app.run()

    app.chat_input[0].set_value("How long do they serve?").run()

    assert not app.exception
    assert "Which chamber?" in all_text(app)  # plain text, like every model output
    assert app.session_state["history"] == []  # nothing answered yet

    app.chat_input[0].set_value("the Senate").run()

    assert not app.exception
    assert "clarification" not in app.session_state
    asked, answer = app.session_state["history"][0]
    assert asked == "How long do they serve?"  # the question as typed, not the reply
    assert answer.answer_found
    assert "Which chamber?" not in all_text(app)


# An expired pause answers 404; the page must not stay stuck waiting for a reply.
def test_an_expired_pause_does_not_leave_the_page_waiting(app, pausing_service, monkeypatch):
    from datetime import timedelta

    import ragops.service as service_module

    app.run()
    app.chat_input[0].set_value("How long do they serve?").run()
    assert "clarification" in app.session_state
    later = service_module.utc_now() + timedelta(minutes=31)
    monkeypatch.setattr(service_module, "utc_now", lambda: later)

    app.chat_input[0].set_value("the Senate").run()

    assert not app.exception
    assert "clarification" not in app.session_state  # the next input is a new question
    assert len(app.error) == 1  # and the user is told
