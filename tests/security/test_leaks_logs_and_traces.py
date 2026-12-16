"""Canary tests (M5.1): document text and questions never reach logs, traces or error bodies,
and a deleted document can't be read back. Threat model: I3, I4 and I5."""

import pytest
from fastapi.testclient import TestClient

from ragops.api.app import create_app
from ragops.generation.answer import ModelAnswer, ModelSentence


@pytest.fixture
def api(fake_service, auth_headers):
    app = create_app(fake_service)
    return TestClient(app, raise_server_exceptions=False, headers=auth_headers("admin"))


# Uploads a one-page PDF over the API and runs its ingestion job; returns the document id.
def upload_and_ingest(api, fake_service, path, filename):
    with path.open("rb") as file:
        body = api.post("/documents", files={"file": (filename, file)}).json()
    fake_service.run_next_job("worker-test")
    return body["document"]["id"]


# Ingesting, answering (found and abstained), chatting and listing log nothing of the
# document's text or the question's.
def test_text_and_questions_stay_out_of_logs_and_traces(
    api, fake_service, fake_llm, make_pdf, make_canary, log_scanner, leaks, tmp_path
):
    in_document = make_canary("document")
    in_question = make_canary("question")
    document_text = f"Employees accrue annual leave every month. Code {in_document}."
    upload_and_ingest(api, fake_service, make_pdf([document_text]), "leave.pdf")
    fake_llm.answer = ModelAnswer(
        answer_found=True,
        sentences=[ModelSentence(text=f"The code is {in_document}.", source_ids=["S1"])],
    )

    found = api.post("/chat", json={"question": document_text}).json()
    api.post("/chat", json={"question": f"Unrelated {in_question}?"})
    api.get(f"/conversations/{found['conversation_id']}")
    api.get("/documents")

    assert found["answer_found"] is True  # the canary really went through the answer path
    log_scanner.assert_clean(in_document, in_question)
    leaks.assert_traces_clean(tmp_path / "traces", in_document, in_question)


# Failures log the error's type and safe fields, never the document's text.
def test_failures_log_no_text(api, fake_service, fake_embedder, make_pdf, make_canary, log_scanner):
    in_document = make_canary("failing-document")
    fake_embedder.error_to_raise = RuntimeError("embedding service unavailable")

    upload_and_ingest(api, fake_service, make_pdf([f"Secret {in_document}."]), "secret.pdf")

    assert fake_service.list_documents()[0].status != "ready"
    log_scanner.assert_clean(in_document)


# An unexpected error's message may hold anything; the response shows none of it.
def test_an_unexpected_error_reveals_no_text(api, fake_service, make_canary, monkeypatch):
    canary = make_canary("error-message")

    def broken():
        raise RuntimeError(f"failed while reading {canary}")

    monkeypatch.setattr(fake_service, "list_documents", broken)
    response = api.get("/documents")

    assert response.status_code == 500
    assert canary not in response.text


# Once a document is deleted and purged, nothing a user can read still holds its text: not the
# documents, not a new answer, not a stored answer that quoted it.
@pytest.mark.xfail(
    strict=True, reason="M5.4: purge redacts stored answers that cited the deleted document"
)
def test_a_deleted_document_cannot_be_read_back(
    api, fake_service, fake_llm, make_pdf, make_canary, leaks, monkeypatch
):
    canary = make_canary("deleted")
    document_text = f"Employees accrue annual leave every month. Code {canary}."
    document_id = upload_and_ingest(api, fake_service, make_pdf([document_text]), "leave.pdf")
    # Every question finds the document, so the canary is only ever in the document.
    document_vector = fake_service.embed_query(document_text)
    monkeypatch.setattr(fake_service, "embed_query", lambda _question: document_vector)
    fake_llm.answer = ModelAnswer(
        answer_found=True,
        sentences=[ModelSentence(text=f"The code is {canary}.", source_ids=["S1"])],
    )
    first = api.post("/chat", json={"question": "What is the leave code?"}).json()
    assert canary in first["sentences"][0]["text"]  # it really was quoted before the delete

    api.delete(f"/documents/{document_id}")
    fake_service.run_next_job("worker-test")

    readable = [
        api.get("/documents").json(),
        api.post("/chat", json={"question": "What is the leave code?"}).json(),
        api.get("/conversations").json(),
        api.get(f"/conversations/{first['conversation_id']}").json(),
    ]
    leaks.assert_no_canary(leaks.strings_in(readable), [canary], "reads after the delete")
