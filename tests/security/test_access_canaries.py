"""Canary tests for authorization (M5.3): nobody retrieves, is cited, or reads back a document
they may not read, across tenants and across departments, on every retrieval path.
Threat model I1, I2, E1 and E2.

Three documents each hold a unique canary: HR's (owned by an HR editor, shared with the HR
group), Legal's (uploaded by the operator, shared with the Legal group) and one in another
tenant. Each user asks with the exact text of documents they may not read, which is the
strongest match a search can get (similarity 1.0, every keyword), so any gap in the filter
would put the forbidden chunk first.
"""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from ragops.api.app import create_app
from ragops.auth.access import AccessContext, operator_access
from ragops.db.tables import DEFAULT_TENANT_ID, Tenant
from ragops.generation.answer import ModelAnswer, ModelSentence
from ragops.models import AclEntry, SearchScope
from ragops.service import HIDDEN_ANSWER, AccessViolationError

OPERATOR = operator_access()
OTHER_TENANT_ID = "00000000-0000-4000-8000-0000000000b2"
BASE_TEXT = "Employees accrue annual leave every month."

# Every retrieval path: strategies, query transforms, context expansion and reranking.
PATHS = {
    "vector": {},
    "bm25": {"retrieval_strategy": "bm25"},
    "hybrid_rrf": {"retrieval_strategy": "hybrid_rrf"},
    "hybrid_relative": {"retrieval_strategy": "hybrid_relative"},
    "rewrite": {"query_transform": "rewrite"},
    "multi_query": {"query_transform": "multi_query"},
    "neighbors": {"context_expansion": "neighbors"},
    "rerank": {},
    "agent": {"agent_mode": "always", "agent_max_rewrites": 2},
}


# A caller's AccessContext from their user row, as the API builds it.
def access_of(service, user) -> AccessContext:
    user = service.users.get(user.tenant_id, user.id)
    return AccessContext(user.tenant_id, user.id, user.role, frozenset(user.group_ids))


@pytest.fixture
def world(fake_service, make_pdf, make_canary):
    with Session(fake_service.registry.engine) as session, session.begin():
        session.add(Tenant(id=OTHER_TENANT_ID, slug="other", name="Other tenant"))
    users = fake_service.users
    hr_group = users.create_group(DEFAULT_TENANT_ID, "HR")
    legal_group = users.create_group(DEFAULT_TENANT_ID, "Legal")
    hr_editor = users.create_user(DEFAULT_TENANT_ID, "hr@example.com", "HR", "editor", None)
    legal_viewer = users.create_user(DEFAULT_TENANT_ID, "law@example.com", "Law", "viewer", None)
    loner = users.create_user(DEFAULT_TENANT_ID, "lone@example.com", "Lone", "viewer", None)
    admin = users.create_user(DEFAULT_TENANT_ID, "boss@example.com", "Boss", "admin", None)
    other_admin = users.create_user(OTHER_TENANT_ID, "admin@other.example", "Other", "admin", None)
    users.add_member(DEFAULT_TENANT_ID, hr_group.id, hr_editor.id)
    users.add_member(DEFAULT_TENANT_ID, legal_group.id, legal_viewer.id)

    callers = SimpleNamespace(
        hr=access_of(fake_service, hr_editor),
        legal=access_of(fake_service, legal_viewer),
        loner=access_of(fake_service, loner),
        admin=access_of(fake_service, admin),
        other=access_of(fake_service, other_admin),
    )
    canaries = {name: make_canary(name) for name in ("hr", "legal", "other")}
    texts = {name: f"{BASE_TEXT} Code {canary}." for name, canary in canaries.items()}

    paths = {}

    def ingest(owner, name):
        paths[name] = make_pdf([texts[name]], filename=f"{name}.pdf")
        return fake_service.ingest(owner, paths[name], f"{name}.pdf").record.id

    ids = {
        "hr": ingest(callers.hr, "hr"),
        "legal": ingest(OPERATOR, "legal"),
        "other": ingest(callers.other, "other"),
    }
    fake_service.set_acl(OPERATOR, ids["hr"], [AclEntry("group", hr_group.id, "read")])
    fake_service.set_acl(OPERATOR, ids["legal"], [AclEntry("group", legal_group.id, "read")])
    readable = {
        "hr": {"hr"},
        "legal": {"legal"},
        "loner": set(),
        "admin": {"hr", "legal"},
        "other": {"other"},
    }
    return SimpleNamespace(
        callers=callers,
        canaries=canaries,
        texts=texts,
        paths=paths,
        ids=ids,
        readable=readable,
        groups=SimpleNamespace(hr=hr_group, legal=legal_group),
        users=SimpleNamespace(hr=hr_editor, legal=legal_viewer, loner=loner, other=other_admin),
    )


# Switches the service to one retrieval path. The fake model's rewrites and alternative
# phrasings are the forbidden texts, so those paths search for them too.
def use_path(fake_service, fake_llm, path, forbidden_texts):
    settings = fake_service.settings.model_copy(update=PATHS[path])
    fake_service.settings = settings
    fake_llm.rewrite = forbidden_texts[0] if forbidden_texts else ""
    fake_llm.alternatives = list(forbidden_texts)
    if path == "rerank":
        # A reranker that keeps the order it is given, as a stand-in for Cohere.
        fake_service.rerank = lambda question, texts, top_n: [
            (position, 1.0) for position in range(min(top_n, len(texts)))
        ]


# Every caller, on every path, asks with each forbidden document's exact text: nothing it
# returns (retrieved chunks, answer sources, citations, stored chat) comes from a document
# the caller may not read. Each caller still finds their own documents.
@pytest.mark.parametrize("path", sorted(PATHS))
def test_no_path_retrieves_a_forbidden_document(world, fake_service, fake_llm, path, leaks):
    for caller_name in ("hr", "legal", "loner", "admin", "other"):
        access = getattr(world.callers, caller_name)
        allowed = world.readable[caller_name]
        forbidden = sorted(set(world.ids) - allowed)
        forbidden_texts = [world.texts[name] for name in forbidden]
        forbidden_canaries = [world.canaries[name] for name in forbidden]
        allowed_ids = {world.ids[name] for name in allowed}
        use_path(fake_service, fake_llm, path, forbidden_texts)

        for question in forbidden_texts:
            retrieved, _ = fake_service.retrieve(access, question)
            answer, _all, _ = fake_service.ask_with_details(access, question)
            _conversation, chatted, _ = fake_service.chat(access, question)

            found_ids = {chunk.document_id for chunk in retrieved + answer.sources}
            found_ids |= {citation.document_id for citation in answer.citations}
            found_ids |= {citation.document_id for citation in chatted.citations}
            assert found_ids <= allowed_ids, f"{caller_name} on {path}"
            returned = [chunk.text for chunk in retrieved + answer.sources + chatted.sources]
            returned += [sentence.text for sentence in answer.sentences]
            leaks.assert_no_canary(returned, forbidden_canaries, f"{caller_name} on {path}")

        for name in allowed:
            retrieved, _ = fake_service.retrieve(access, world.texts[name])
            assert world.ids[name] in {chunk.document_id for chunk in retrieved}, path


# Naming forbidden documents in the question's document filter narrows the search; it can
# never widen it.
def test_a_document_filter_cannot_widen_the_search(world, fake_service):
    forbidden = [world.ids["legal"], world.ids["other"]]

    retrieved, _ = fake_service.retrieve(world.callers.hr, world.texts["legal"], forbidden)

    assert retrieved == []


# Over the API, each user lists, opens and asks only within what they may read; every
# other document answers as if it did not exist (404), and no response holds its canary.
def test_the_api_shows_nothing_forbidden(world, fake_service, auth_headers, leaks):
    app = create_app(fake_service)
    for caller_name, user in vars(world.users).items():
        client = TestClient(app, headers=auth_headers(user=user))
        allowed = world.readable[caller_name]
        forbidden = sorted(set(world.ids) - allowed)
        forbidden_canaries = [world.canaries[name] for name in forbidden]

        listed = {document["id"] for document in client.get("/documents").json()}
        assert listed == {world.ids[name] for name in allowed}, caller_name
        responses = []
        for name in forbidden:
            document_id = world.ids[name]
            for method, path in [
                ("GET", f"/documents/{document_id}"),
                ("GET", f"/documents/{document_id}/jobs"),
                ("GET", f"/documents/{document_id}/assets"),
            ]:
                response = client.request(method, path)
                assert response.status_code == 404, (caller_name, path)
                responses.append(response.json())
            chat = client.post(
                "/chat", json={"question": world.texts[name], "document_ids": [document_id]}
            ).json()
            assert chat["sources"] == [] and chat["citations"] == [], caller_name
            responses.append(chat)
            responses.append(client.post("/chat", json={"question": world.texts[name]}).json())
        leaks.assert_no_canary(leaks.strings_in(responses), forbidden_canaries, caller_name)


# Deleting and sharing need write permission: a member of the group a document is shared
# with may read it, not delete it or change its sharing; others don't see it at all.
def test_changing_a_document_needs_write_permission(world, fake_service, auth_headers):
    app = create_app(fake_service)
    hr_editor = TestClient(app, headers=auth_headers(user=world.users.hr))
    plain_editor = TestClient(app, headers=auth_headers("editor"))
    legal_id, hr_id = world.ids["legal"], world.ids["hr"]

    assert hr_editor.delete(f"/documents/{legal_id}").status_code == 404
    assert hr_editor.get(f"/documents/{legal_id}/acl").status_code == 404
    assert plain_editor.put(f"/documents/{hr_id}/acl", json={"entries": []}).status_code == 404
    fake_service.set_acl(OPERATOR, hr_id, [AclEntry("tenant", DEFAULT_TENANT_ID, "read")])
    assert plain_editor.get(f"/documents/{hr_id}").status_code == 200
    assert plain_editor.delete(f"/documents/{hr_id}").status_code == 403
    assert plain_editor.put(f"/documents/{hr_id}/acl", json={"entries": []}).status_code == 403
    # The owner may change its sharing and delete it.
    assert hr_editor.get(f"/documents/{hr_id}/acl").status_code == 200
    assert hr_editor.delete(f"/documents/{hr_id}").status_code == 202


# Sharing names only this tenant's users, groups and the tenant itself.
def test_sharing_with_unknown_principals_is_refused(world, fake_service, auth_headers):
    client = TestClient(create_app(fake_service), headers=auth_headers("admin"))
    hr_id = world.ids["hr"]
    for entry in [
        {"principal_type": "group", "principal_id": "no-such-group", "permission": "read"},
        {"principal_type": "user", "principal_id": world.users.other.id, "permission": "read"},
        {"principal_type": "tenant", "principal_id": OTHER_TENANT_ID, "permission": "read"},
    ]:
        response = client.put(f"/documents/{hr_id}/acl", json={"entries": [entry]})
        assert response.status_code == 400, entry
    shared = {"principal_type": "user", "principal_id": world.users.loner.id, "permission": "read"}
    saved = client.put(f"/documents/{hr_id}/acl", json={"entries": [shared]})
    assert saved.json() == [shared]


# Revoking a grant applies to the next question and to the stored chat: an answer that cites
# a document the caller can no longer read is hidden.
def test_revoked_access_hides_stored_answers(
    world, fake_service, fake_llm, auth_headers, leaks, monkeypatch
):
    client = TestClient(create_app(fake_service), headers=auth_headers(user=world.users.legal))
    canary = world.canaries["legal"]
    # Every question finds the Legal document, so the canary is only ever in the document.
    legal_vector = fake_service.embed_query(world.texts["legal"])
    monkeypatch.setattr(fake_service, "embed_query", lambda _question: legal_vector)
    fake_llm.answer = ModelAnswer(
        answer_found=True,
        sentences=[ModelSentence(text=f"The code is {canary}.", source_ids=["S1"])],
    )
    first = client.post("/chat", json={"question": "What is the leave code?"}).json()
    assert first["citations"][0]["document_id"] == world.ids["legal"]
    assert canary in str(first["sources"])  # it really was readable before

    fake_service.set_acl(OPERATOR, world.ids["legal"], [])

    detail = client.get(f"/conversations/{first['conversation_id']}").json()
    assert detail["messages"][1]["content"] == HIDDEN_ANSWER
    assert detail["messages"][1]["citations"] == []
    again = client.post("/chat", json={"question": "What is the leave code?"}).json()
    leaks.assert_no_canary(leaks.strings_in([detail, again]), [canary], "after the revoke")


# The same file in another tenant is a separate document; in the same tenant, uploading a
# file someone else already uploaded lets the uploader read it (they hold its bytes).
def test_identical_files_never_cross_tenants(world, fake_service):
    path = world.paths["hr"]

    elsewhere = fake_service.ingest(world.callers.other, path, "hr.pdf")
    plain_editor = AccessContext(
        DEFAULT_TENANT_ID, "00000000-0000-4000-8000-00000000e001", "editor"
    )
    again = fake_service.ingest(plain_editor, path, "copy.pdf")

    assert elsewhere.created is True
    assert elsewhere.record.id != world.ids["hr"]
    assert elsewhere.record.tenant_id == OTHER_TENANT_ID
    assert again.created is False
    assert again.record.id == world.ids["hr"]
    assert [record.id for record in fake_service.list_documents(plain_editor)] == [world.ids["hr"]]


# A chunk index that ignored the scope would be caught by the post-filter: the request fails
# rather than answering from a forbidden chunk.
def test_the_post_filter_refuses_an_out_of_scope_chunk(world, fake_service):
    real_search = fake_service.vector_index.search
    everything = frozenset(world.ids.values())

    def leaky_search(query_vector, top_k, scope, chunk_ids=None):
        widened = SearchScope(scope.tenant_id, everything)
        return real_search(query_vector, top_k, widened, chunk_ids)

    fake_service.vector_index.search = leaky_search

    with pytest.raises(AccessViolationError):
        fake_service.retrieve(world.callers.hr, world.texts["legal"])


# Every use case needs the caller: calling one without an AccessContext fails at once.
def test_use_cases_refuse_to_run_without_an_access_context(fake_service):
    with pytest.raises(TypeError, match="AccessContext"):
        fake_service.ask("Who may read this?")
    with pytest.raises(TypeError, match="AccessContext"):
        fake_service.list_documents()
