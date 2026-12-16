"""Tests for ragops.api_client: the web page's client, against the real API app in this
process (FastAPI's TestClient is an httpx.Client) on the fake_service."""

import httpx
import pytest
from fastapi.testclient import TestClient

from ragops.api.app import create_app
from ragops.api_client import ApiError, ClientSettings, RagOpsClient

LEAVE_TEXT = "Employees accrue annual leave every month."


@pytest.fixture
def client(fake_service, auth_headers):
    return RagOpsClient(
        http_client=TestClient(create_app(fake_service), headers=auth_headers("admin"))
    )


# Upload, job, list, chat and delete all come back as the API's schema models.
def test_the_whole_document_lifecycle(client, fake_service, make_pdf):
    uploaded = client.upload("leave.pdf", make_pdf([LEAVE_TEXT]).read_bytes())
    assert uploaded.created is True
    assert uploaded.job.status == "queued"

    fake_service.run_next_job("worker-test")
    job = client.wait_for_job(uploaded.job.id, wait_seconds=0)

    assert job.status == "succeeded"
    assert [document.filename for document in client.list_documents()] == ["leave.pdf"]
    answer = client.chat(LEAVE_TEXT)
    assert answer.answer_found is True
    assert answer.sources[0].source_id == "S1"
    again = client.chat("And then?", conversation_id=answer.conversation_id)
    assert again.conversation_id == answer.conversation_id
    detail = client.get_conversation(answer.conversation_id)
    assert len(detail.messages) == 4
    assert [conversation.id for conversation in client.list_conversations()] == [
        answer.conversation_id
    ]
    assert client.spent_today_usd() == 0.0

    purge = client.delete_document(uploaded.document.id)
    assert purge.kind == "purge"
    assert client.list_documents() == []


# An error response raises ApiError with the API's own message, status and request id.
def test_errors_raise_api_error_with_the_message(client):
    with pytest.raises(ApiError) as raised:
        client.upload("notes.txt", b"plain text")

    assert raised.value.status == 400
    assert raised.value.code == "invalid_file"
    assert "only PDF, Word" in raised.value.message
    assert raised.value.request_id
    with pytest.raises(ApiError, match="does not exist"):
        client.get_conversation("nope")


# A job that does not finish in time comes back in its last state instead of blocking.
def test_waiting_for_a_job_gives_up_after_the_wait(client, make_pdf):
    uploaded = client.upload("leave.pdf", make_pdf([LEAVE_TEXT]).read_bytes())

    job = client.wait_for_job(uploaded.job.id, wait_seconds=0.05, poll_seconds=0.01)

    assert job.status == "queued"


# A body that is not our error shape still gives a readable ApiError.
def test_a_foreign_error_body_still_gives_an_api_error():
    def respond(_request):
        return httpx.Response(502, text="Bad gateway")

    client = RagOpsClient(
        http_client=httpx.Client(base_url="http://api", transport=httpx.MockTransport(respond))
    )

    with pytest.raises(ApiError, match="status 502"):
        client.health()


# The page reads only the API address, never the Gemini key.
def test_client_settings_need_no_key(monkeypatch):
    monkeypatch.setenv("RAGOPS_API_URL", "http://127.0.0.1:9000")

    assert ClientSettings(_env_file=None).api_url == "http://127.0.0.1:9000"


# login() keeps the token on the client; logout() forgets it. A wrong password raises the
# API's 401 with its message.
def test_login_and_logout(fake_service, make_user):
    make_user("editor", password="correct horse battery", email="ed@example.com")
    client = RagOpsClient(http_client=TestClient(create_app(fake_service)))
    assert client.is_logged_in is False

    with pytest.raises(ApiError) as refused:
        client.login("ed@example.com", "wrong password!")
    assert refused.value.status == 401
    token = client.login("ed@example.com", "correct horse battery")

    assert token.expires_in == 30 * 60
    assert client.is_logged_in is True
    assert client.me().role == "editor"
    client.logout()
    with pytest.raises(ApiError) as anonymous:
        client.list_documents()
    assert anonymous.value.code == "unauthorized"
