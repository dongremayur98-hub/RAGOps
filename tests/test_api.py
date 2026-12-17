"""Tests for the HTTP API (ragops.api): FastAPI's TestClient calls the app in this process,
on the fake_service (real storage, fake Gemini parts). Jobs are run by hand with
run_next_job instead of a worker thread, so every test is deterministic."""

import pytest
from fastapi.testclient import TestClient

from ragops.api.app import create_app
from ragops.config import Settings

LEAVE_TEXT = "Employees accrue annual leave every month."
NEW_TEXT = "Employees accrue annual leave every two weeks from 2027."


@pytest.fixture
def client(fake_service, auth_headers):
    with TestClient(create_app(fake_service), headers=auth_headers("admin")) as test_client:
        yield test_client


# Uploads a PDF and returns the response body.
def upload(client, path, filename="leave.pdf", document_id=None):
    data = {} if document_id is None else {"document_id": document_id}
    with path.open("rb") as file:
        response = client.post(
            "/documents", files={"file": (filename, file, "application/pdf")}, data=data
        )
    return response


def test_health_and_readiness(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json() == {"status": "ready"}


# An upload is accepted at once (202) with its job; a worker makes it ready.
def test_upload_queues_a_job_then_the_document_is_ready(client, fake_service, make_pdf):
    response = upload(client, make_pdf([LEAVE_TEXT]))

    assert response.status_code == 202
    body = response.json()
    assert body["created"] is True
    assert body["document"]["status"] == "uploaded"
    assert body["job"]["status"] == "queued"
    assert "sha256" not in body["document"]

    fake_service.run_next_job("worker-test")

    job = client.get(f"/jobs/{body['job']['id']}").json()
    assert job["status"] == "succeeded"
    document = client.get(f"/documents/{body['document']['id']}").json()
    assert document["status"] == "ready"
    assert document["current_version_id"] == document["version_id"]
    assert [listed["id"] for listed in client.get("/documents").json()] == [document["id"]]
    jobs = client.get(f"/documents/{document['id']}/jobs").json()
    assert [job["kind"] for job in jobs] == ["ingest"]


# The same file again is not queued a second time.
def test_uploading_a_ready_file_again_queues_nothing(client, fake_service, make_pdf):
    path = make_pdf([LEAVE_TEXT])
    upload(client, path)
    fake_service.run_next_job("worker-test")

    again = upload(client, path).json()

    assert again["created"] is False
    assert again["job"] is None


def test_a_new_version_over_http(client, fake_service, make_pdf):
    first = upload(client, make_pdf([LEAVE_TEXT], filename="v1.pdf")).json()
    fake_service.run_next_job("worker-test")
    document_id = first["document"]["id"]

    second = upload(
        client, make_pdf([NEW_TEXT], filename="v2.pdf"), "leave-2027.pdf", document_id
    ).json()
    fake_service.run_next_job("worker-test")

    assert second["document"]["version_no"] == 2
    document = client.get(f"/documents/{document_id}").json()
    assert document["version_no"] == 2
    assert document["status"] == "ready"
    assert document["filename"] == "leave-2027.pdf"


def test_delete_hides_at_once_and_the_job_purges(client, fake_service, make_pdf):
    document_id = upload(client, make_pdf([LEAVE_TEXT])).json()["document"]["id"]
    fake_service.run_next_job("worker-test")

    response = client.delete(f"/documents/{document_id}")

    assert response.status_code == 202
    assert response.json()["kind"] == "purge"
    assert client.get("/documents").json() == []
    assert client.get(f"/documents/{document_id}").status_code == 404
    assert client.delete(f"/documents/{document_id}").status_code == 404
    fake_service.run_next_job("worker-test")
    assert fake_service.registry.get(document_id) is None


# Chat answers with citations, stores the exchange, and passes earlier questions as history.
def test_chat_stores_conversations_and_uses_history(client, fake_service, fake_llm, make_pdf):
    upload(client, make_pdf([LEAVE_TEXT], title="Leave Policy"))
    fake_service.run_next_job("worker-test")

    first = client.post("/chat", json={"question": LEAVE_TEXT})

    assert first.status_code == 200
    answer = first.json()
    assert answer["answer_found"] is True
    assert answer["sentences"][0]["source_ids"] == ["S1"]
    assert answer["citations"][0]["filename"] == "leave.pdf"
    assert answer["citations"][0]["title"] == "Leave Policy"
    assert answer["trace_id"]
    assert answer["sources"][0]["source_id"] == "S1"
    assert LEAVE_TEXT in answer["sources"][0]["text"]
    assert answer["sources"][0]["similarity"] > 0.99  # the fake embeds equal texts equally
    assert "strategy: hybrid_rrf" in answer["details"]
    assert answer["details"][-1].startswith("total: ")
    assert answer["cost_usd"] >= 0
    conversation_id = answer["conversation_id"]

    fake_llm.rewrite = LEAVE_TEXT  # the follow-up is rewritten into a standalone question
    second = client.post(
        "/chat", json={"question": "And for part-timers?", "conversation_id": conversation_id}
    )
    assert second.json()["conversation_id"] == conversation_id
    assert any("Employees accrue annual leave" in prompt for prompt in fake_llm.prompts)

    listed = client.get("/conversations").json()
    assert [conversation["id"] for conversation in listed] == [conversation_id]
    assert listed[0]["title"] == LEAVE_TEXT
    detail = client.get(f"/conversations/{conversation_id}").json()
    messages = detail["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant"] * 2
    assert messages[0]["content"] == LEAVE_TEXT
    assert messages[1]["content"] == "Leave accrues every month. [S1]"
    assert messages[1]["citations"][0]["page_number"] == 1


# A Word file goes through the same upload, job and chat as a PDF, counted in sections.
def test_a_docx_upload_is_ingested_by_section(client, fake_service, make_docx):
    path = make_docx([("paragraph", LEAVE_TEXT)], filename="leave.docx")
    with path.open("rb") as file:
        body = client.post("/documents", files={"file": ("leave.docx", file)}).json()

    fake_service.run_next_job("worker-test")

    document = client.get(f"/documents/{body['document']['id']}").json()
    assert document["status"] == "ready"
    assert document["page_count"] == 1
    answer = client.post("/chat", json={"question": LEAVE_TEXT}).json()
    assert answer["citations"][0]["filename"] == "leave.docx"


# Today's estimated spend comes from the usage ledger.
def test_usage_today(client):
    assert client.get("/usage/today").json() == {"spent_today_usd": 0.0}


# Only the caller's own tenant's spend, never the whole system's.
def test_usage_today_does_not_show_other_tenants_spend(client, fake_service):
    from ragops.db.tables import DEFAULT_TENANT_ID

    fake_service.usage_ledger.record("generation", "m", 1, 1, 0.25, tenant_id=DEFAULT_TENANT_ID)
    fake_service.usage_ledger.record("generation", "m", 1, 1, 9.0, tenant_id="another-tenant")

    assert client.get("/usage/today").json() == {"spent_today_usd": 0.25}


def test_chat_errors(client):
    empty = client.post("/chat", json={"question": "   "})
    assert empty.status_code == 400
    assert empty.json()["error"]["code"] == "invalid_question"

    unknown = client.post("/chat", json={"question": "Hello?", "conversation_id": "nope"})
    assert unknown.status_code == 404
    assert client.get("/conversations/nope").status_code == 404

    missing_field = client.post("/chat", json={})
    assert missing_field.status_code == 422
    assert "question" in missing_field.json()["error"]["message"]


# Every error has the same shape and carries the request id, also in the header.
def test_errors_have_one_shape_with_the_request_id(client, tmp_path):
    path = tmp_path / "x.pdf"
    path.write_text("this is not a PDF")

    response = client.post(
        "/documents",
        files={"file": ("x.pdf", path.read_bytes(), "application/pdf")},
        headers={"X-Request-ID": "test-request-0001"},
    )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "invalid_file"
    assert error["request_id"] == "test-request-0001"
    assert response.headers["X-Request-ID"] == "test-request-0001"
    assert client.get("/jobs/nope").json()["error"]["code"] == "not_found"


# A request id that doesn't look like one is replaced, so it can't inject text into logs.
def test_a_strange_request_id_is_replaced(client):
    response = client.get("/health", headers={"X-Request-ID": "bad id\nwith newline"})

    assert response.headers["X-Request-ID"] != "bad id\nwith newline"
    assert len(response.headers["X-Request-ID"]) == 32


def test_too_large_uploads_are_refused(client, fake_service, make_pdf):
    fake_service.settings = fake_service.settings.model_copy(update={"max_upload_mb": 1})

    response = client.post(
        "/documents", files={"file": ("big.pdf", b"%PDF" + b"x" * (1024 * 1024), "application/pdf")}
    )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "file_too_large"


# An unexpected error says only that something went wrong, never its message.
def test_unexpected_errors_reveal_nothing(fake_service, auth_headers, monkeypatch):
    def broken():
        raise RuntimeError("secret detail /Users/someone/data")

    monkeypatch.setattr(fake_service, "list_documents", broken)
    app = create_app(fake_service)
    headers = auth_headers("viewer")
    with TestClient(app, raise_server_exceptions=False, headers=headers) as client:
        response = client.get("/documents")

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "secret" not in response.text
    assert response.json()["error"]["request_id"]


# A question over the agent's budget is a clear 422, not a 500 (M7.3).
def test_an_over_budget_agent_question_is_a_clear_error(fake_service, auth_headers, monkeypatch):
    from ragops.agents.budget import AgentBudgetExceededError

    def over_budget(*args, **kwargs):
        raise AgentBudgetExceededError("cost")

    monkeypatch.setattr(fake_service, "chat", over_budget)
    with TestClient(create_app(fake_service), headers=auth_headers("viewer")) as client:
        response = client.post("/chat", json={"question": "Compare A and B?"})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "agent_budget_exceeded"
    assert "cost" in response.json()["error"]["message"]


# No login until Phase 5, so the API must only listen on this machine.
# Only the Docker image sets RAGOPS_API_HOST (to 0.0.0.0, inside the container).
def test_the_api_listens_on_localhost_only_by_default():
    assert Settings(_env_file=None, gemini_api_key="fake-key").api_host == "127.0.0.1"


def test_the_api_host_can_be_set_for_the_container(monkeypatch):
    monkeypatch.setenv("RAGOPS_API_HOST", "0.0.0.0")

    assert Settings(_env_file=None, gemini_api_key="fake-key").api_host == "0.0.0.0"
