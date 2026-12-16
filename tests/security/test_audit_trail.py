"""The audit trail, rate limits and secure deletion (M5.4). Threat model R1, S3, D1 and I5.

Every upload, share, question, refused access, delete and purge leaves an audit event with
ids only; logins and admin changes do too, through the API. A purge removes what the
document left in stored answers. Chat, uploads and logins are rate-limited.
"""

import json

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from ragops.api.app import create_app
from ragops.auth.access import AccessContext
from ragops.db.conversations import REMOVED_ANSWER, REMOVED_FILENAME
from ragops.db.tables import DEFAULT_TENANT_ID, Message, MessageCitation
from ragops.generation.answer import ModelAnswer, ModelSentence
from ragops.models import AclEntry
from ragops.service import HIDDEN_ANSWER

PASSWORD = "correct horse battery"


# An editor's AccessContext and a document of theirs holding a canary, answered by quoting it.
@pytest.fixture
def owned(fake_service, fake_llm, make_pdf, make_canary, monkeypatch):
    editor = fake_service.users.create_user(
        DEFAULT_TENANT_ID, "ed@example.com", "Ed", "editor", None
    )
    access = AccessContext(DEFAULT_TENANT_ID, editor.id, "editor")
    canary = make_canary("audited")
    document_text = f"Employees accrue annual leave every month. Code {canary}."
    path = make_pdf([document_text], filename="leave.pdf")
    record = fake_service.ingest(access, path, "leave.pdf").record
    vector = fake_service.embed_query(document_text)
    monkeypatch.setattr(fake_service, "embed_query", lambda _question: vector)
    fake_llm.answer = ModelAnswer(
        answer_found=True,
        sentences=[ModelSentence(text=f"The code is {canary}.", source_ids=["S1"])],
    )
    return access, record, canary


def events(service, action=None):
    return service.audit.list_events(DEFAULT_TENANT_ID, action=action)


def test_every_document_action_and_question_is_audited_by_id(fake_service, owned, leaks):
    access, record, canary = owned
    viewer = fake_service.users.create_user(DEFAULT_TENANT_ID, "v@example.com", "V", "viewer", None)
    viewer_access = AccessContext(DEFAULT_TENANT_ID, viewer.id, "viewer")

    fake_service.set_acl(access, record.id, [AclEntry("user", viewer.id, "read")])
    fake_service.chat(viewer_access, "What is the code?")
    with pytest.raises(Exception, match="not change"):
        fake_service.request_delete(viewer_access, record.id)
    fake_service.delete_document(access, record.id)
    with pytest.raises(Exception, match="does not exist"):
        fake_service.get_document(viewer_access, record.id)

    actions = [(event.action, event.outcome) for event in reversed(events(fake_service))]
    assert actions == [
        ("document.upload", "success"),
        ("document.share", "success"),
        ("query", "success"),
        ("document.write", "denied"),
        ("document.delete", "success"),
        ("document.purge", "success"),
        ("document.read", "denied"),
    ]
    upload, share, query, refused, delete, purge, unreadable = reversed(events(fake_service))
    assert (upload.actor_user_id, upload.resource_id) == (access.user_id, record.id)
    assert upload.details["created"] is True
    assert share.details == {"grants": [["user", viewer.id, "read"]]}
    assert query.actor_user_id == viewer.id
    assert query.details["retrieved_document_ids"] == [record.id]
    assert query.details["cited_document_ids"] == [record.id]
    assert query.details["answer_found"] is True
    assert refused.details == {"reason": "read_only"}
    assert purge.actor_user_id is None  # the worker's step
    assert purge.details["redacted_answers"] == 1
    assert unreadable.details == {"reason": "not_found"}
    dumped = json.dumps([event.__dict__ for event in events(fake_service)])
    leaks.assert_no_canary([dumped], [canary], "the audit log")
    assert "What is the code" not in dumped and "leave.pdf" not in dumped


def test_retrieve_is_audited_too(fake_service, owned):
    access, record, _canary = owned

    fake_service.retrieve(access, "anything", document_ids=[record.id])

    query = events(fake_service, "query")[0]
    assert query.details == {
        "document_filter": [record.id],
        "retrieved_document_ids": [record.id],
    }


# Secure deletion: once purged, no stored answer holds the document's words or file name.
def test_a_purge_removes_the_document_from_stored_answers(fake_service, owned, leaks):
    access, record, canary = owned
    conversation, answer, _ = fake_service.chat(access, "What is the code?")
    assert canary in answer.sentences[0].text

    fake_service.delete_document(access, record.id)

    with Session(fake_service.registry.engine) as session:
        messages = session.scalars(select(Message)).all()
        citations = session.scalars(select(MessageCitation)).all()
    contents = {message.role: message.content for message in messages}
    assert contents == {"user": "What is the code?", "assistant": REMOVED_ANSWER}
    assert [(citation.filename, citation.title) for citation in citations] == [
        (REMOVED_FILENAME, None)
    ]
    texts = [message.content for message in messages] + [c.filename for c in citations]
    leaks.assert_no_canary(texts, [canary], "stored answers after a purge")
    _conversation, shown = fake_service.conversation_detail(access, conversation.id)
    assert shown[1].content == HIDDEN_ANSWER  # it cites a document that no longer exists


def test_masked_questions_reach_traces_only_when_switched_on(fake_service, owned):
    access, _record, _canary = owned
    question = "Is jane@example.com on leave? Call 415-555-0199."
    trace_files = fake_service.settings.data_dir / "traces"

    fake_service.ask(access, question)
    fake_service.settings = fake_service.settings.model_copy(
        update={"trace_masked_questions": True}
    )
    fake_service.ask(access, question)

    records = []
    for path in trace_files.glob("*.jsonl"):
        for line in path.read_text().splitlines():
            records.append(json.loads(line))
    assert "question_masked" not in records[0]
    assert records[1]["question_masked"] == "Is [EMAIL] on leave? Call [PHONE]."
    assert "jane@example.com" not in json.dumps(records)


# --- Through the API ------------------------------------------------------------------


def make_client(service, **limits):
    service.settings = service.settings.model_copy(update=limits)
    return TestClient(create_app(service))


def login(client, email, password, tenant="default"):
    form = {"username": email, "password": password, "tenant": tenant}
    return client.post("/auth/token", data=form)


def test_logins_and_admin_changes_are_audited_without_emails(fake_service, make_user):
    admin = make_user("admin", password=PASSWORD, email="root@example.com")
    client = make_client(fake_service)

    assert login(client, "root@example.com", "wrong password").status_code == 401
    assert login(client, "nobody@example.com", PASSWORD).status_code == 401
    assert login(client, "root@example.com", PASSWORD, tenant="no-such-org").status_code == 401
    token = login(client, "root@example.com", PASSWORD).json()["access_token"]
    client.headers["Authorization"] = f"Bearer {token}"
    created = client.post(
        "/users",
        json={
            "email": "new@example.com",
            "display_name": "New",
            "role": "viewer",
            "password": PASSWORD,
        },
    ).json()
    client.patch(f"/users/{created['id']}", json={"role": "editor"})
    group = client.post("/groups", json={"name": "HR"}).json()
    client.put(f"/groups/{group['id']}/members/{created['id']}")
    client.delete(f"/groups/{group['id']}/members/{created['id']}")

    response = client.get("/audit", params={"limit": 50})
    assert response.status_code == 200
    listed = [(event["action"], event["outcome"]) for event in reversed(response.json())]
    assert listed == [
        ("login", "failure"),
        ("login", "failure"),
        ("login", "success"),
        ("user.create", "success"),
        ("user.update", "success"),
        ("group.create", "success"),
        ("group.add_member", "success"),
        ("group.remove_member", "success"),
    ]
    wrong_password, unknown_email, success, *_ = reversed(response.json())
    assert (wrong_password["actor_user_id"], wrong_password["resource_id"]) == (None, admin.id)
    assert unknown_email["resource_id"] is None
    assert success["actor_user_id"] == admin.id
    assert all(event["request_id"] for event in response.json())
    assert "@example.com" not in response.text
    only_logins = client.get("/audit", params={"action": "login"}).json()
    assert {event["action"] for event in only_logins} == {"login"}


def test_only_admins_read_the_audit_log(fake_service, auth_headers):
    client = make_client(fake_service)
    for role in ("viewer", "editor"):
        response = client.get("/audit", headers=auth_headers(role))
        assert response.status_code == 403


def test_an_audit_event_carries_the_api_request_id(fake_service, owned, auth_headers):
    access, _record, _canary = owned
    editor = fake_service.users.get(DEFAULT_TENANT_ID, access.user_id)
    client = make_client(fake_service)

    response = client.post(
        "/chat",
        json={"question": "What is the code?"},
        headers={**auth_headers(user=editor), "X-Request-ID": "req-audit-0001"},
    )

    assert response.status_code == 200
    assert events(fake_service, "query")[0].request_id == "req-audit-0001"


def test_chat_is_rate_limited_per_user_and_per_tenant(fake_service, owned, auth_headers):
    access, _record, _canary = owned
    editor = fake_service.users.get(DEFAULT_TENANT_ID, access.user_id)
    client = make_client(
        fake_service, chat_requests_per_minute_per_user=2, chat_requests_per_minute_per_tenant=3
    )
    mine = auth_headers(user=editor)
    body = {"question": "What is the code?"}

    statuses = [client.post("/chat", json=body, headers=mine).status_code for _ in range(3)]
    assert statuses == [200, 200, 429]
    other = auth_headers("viewer")
    assert client.post("/chat", json=body, headers=other).status_code == 200
    refused = client.post("/chat", json=body, headers=auth_headers("viewer"))
    assert refused.status_code == 429  # the tenant's 3 a minute are used up
    assert refused.json()["error"]["code"] == "rate_limited"
    assert int(refused.headers["Retry-After"]) >= 1


def test_uploads_are_rate_limited(fake_service, auth_headers, make_pdf):
    client = make_client(fake_service, uploads_per_minute_per_user=1)
    headers = auth_headers("editor")
    statuses = []
    for number in range(2):
        path = make_pdf([f"Policy number {number}."], filename=f"p{number}.pdf")
        with path.open("rb") as file:
            files = {"file": (f"p{number}.pdf", file, "application/pdf")}
            statuses.append(client.post("/documents", files=files, headers=headers).status_code)

    assert statuses == [202, 429]


# Password guessing is slowed per account; the right password is refused too once over.
def test_logins_are_rate_limited_per_account(fake_service, make_user):
    make_user("viewer", password=PASSWORD, email="guess@example.com")
    client = make_client(fake_service, login_attempts_per_minute_per_account=2)

    statuses = []
    for password in ("one", "two", PASSWORD):
        statuses.append(login(client, "Guess@Example.com", password).status_code)
    assert statuses == [401, 401, 429]
    make_user("viewer", password=PASSWORD, email="other@example.com")
    assert login(client, "other@example.com", PASSWORD).status_code == 200
