"""Tests for logins and roles in the API (M5.2). Threat model S1-S4 and E1."""

import re
import uuid

import pytest
from fastapi.testclient import TestClient

from ragops.api.app import MissingJwtSecretError, create_app
from ragops.auth.tokens import create_access_token

# Routes anyone may call: probes, the login itself, and FastAPI's documentation pages.
PUBLIC_PATHS = {"/health", "/ready", "/auth/token", "/openapi.json", "/docs", "/redoc"}
PUBLIC_PATHS.add("/docs/oauth2-redirect")
PASSWORD = "correct horse battery"


@pytest.fixture
def app(fake_service):
    return create_app(fake_service)


@pytest.fixture
def anonymous(app):
    return TestClient(app)


# Every route but the public ones answers 401 without a token, so a new route can't forget
# its check. The routes come from the OpenAPI schema, not a hand-written list (and not
# app.routes, which keeps included routers nested).
def test_every_route_needs_a_login(app, anonymous):
    checked = 0
    for path, operations in app.openapi()["paths"].items():
        if path in PUBLIC_PATHS:
            continue
        concrete_path = re.sub(r"\{[^}]+\}", str(uuid.uuid4()), path)
        for method in operations:
            response = anonymous.request(method.upper(), concrete_path)
            assert response.status_code == 401, f"{method} {path}"
            assert response.json()["error"]["code"] == "unauthorized"
            assert response.headers["WWW-Authenticate"] == "Bearer"
            checked += 1
    assert checked >= 18


@pytest.mark.parametrize(
    "token",
    ["garbage", "Bearer", create_access_token(str(uuid.uuid4()), str(uuid.uuid4()), "x" * 40, 5)],
)
def test_bad_tokens_are_refused(anonymous, token):
    response = anonymous.get("/documents", headers={"Authorization": f"Bearer {token}"})

    assert response.status_code == 401


# A token for a user that doesn't exist (here: signed correctly, unknown id) is refused.
def test_a_token_for_an_unknown_user_is_refused(anonymous, fake_service):
    secret = fake_service.settings.jwt_secret.get_secret_value()
    token = create_access_token(str(uuid.uuid4()), str(uuid.uuid4()), secret, 5)

    response = anonymous.get("/documents", headers={"Authorization": f"Bearer {token}"})

    assert response.status_code == 401


def test_login_gives_a_token_for_the_users_role(anonymous, make_user):
    make_user("editor", password=PASSWORD, email="ed@example.com")

    login = anonymous.post("/auth/token", data={"username": "ED@example.com", "password": PASSWORD})

    assert login.status_code == 200
    body = login.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == 30 * 60
    me = anonymous.get("/me", headers={"Authorization": f"Bearer {body['access_token']}"})
    assert me.json()["role"] == "editor"
    assert "password_hash" not in me.text


# A wrong password, an unknown email and an unknown tenant all get the same answer.
@pytest.mark.parametrize(
    "form",
    [
        {"username": "ed@example.com", "password": "wrong password!"},
        {"username": "nobody@example.com", "password": PASSWORD},
        {"username": "ed@example.com", "password": PASSWORD, "tenant": "elsewhere"},
    ],
)
def test_failed_logins_look_alike(anonymous, make_user, form):
    make_user("editor", password=PASSWORD, email="ed@example.com")

    response = anonymous.post("/auth/token", data=form)

    assert response.status_code == 401
    assert response.json()["error"]["message"] == "Incorrect email or password."


# What each role may do: viewers read and ask, editors also upload and delete, admins also
# manage users and groups.
@pytest.mark.parametrize(
    ("role", "upload", "create_user", "list_documents"),
    [("viewer", 403, 403, 200), ("editor", 202, 403, 200), ("admin", 202, 201, 200)],
)
def test_roles(app, auth_headers, make_pdf, role, upload, create_user, list_documents):
    client = TestClient(app, headers=auth_headers(role))
    pdf = make_pdf(["Employees accrue annual leave every month."]).read_bytes()

    assert client.get("/documents").status_code == list_documents
    assert client.post("/documents", files={"file": ("a.pdf", pdf)}).status_code == upload
    new_user = {"email": f"{uuid.uuid4().hex[:6]}@example.com", "role": "viewer"}
    response = client.post("/users", json={**new_user, "password": PASSWORD})
    assert response.status_code == create_user
    if response.status_code == 403:
        assert response.json()["error"]["code"] == "forbidden"


# Deactivating a user ends their access at once, though their token has not expired; and an
# admin can't lock themselves out.
def test_deactivation_applies_at_once(app, auth_headers, make_user):
    admin = TestClient(app, headers=auth_headers("admin"))
    viewer = make_user("viewer")
    viewer_client = TestClient(app, headers=auth_headers(user=viewer))
    assert viewer_client.get("/documents").status_code == 200

    response = admin.patch(f"/users/{viewer.id}", json={"is_active": False})

    assert response.json()["is_active"] is False
    assert viewer_client.get("/documents").status_code == 401
    me = admin.get("/me").json()
    assert admin.patch(f"/users/{me['id']}", json={"role": "viewer"}).status_code == 400


def test_admins_manage_users_and_groups(app, auth_headers):
    admin = TestClient(app, headers=auth_headers("admin"))

    user = admin.post(
        "/users", json={"email": "Ana@Example.com", "role": "viewer", "password": PASSWORD}
    ).json()
    group = admin.post("/groups", json={"name": "HR"}).json()
    assert admin.put(f"/groups/{group['id']}/members/{user['id']}").status_code == 204

    assert admin.get("/groups").json()[0]["member_ids"] == [user["id"]]
    listed = {listed["email"]: listed for listed in admin.get("/users").json()}
    assert listed["ana@example.com"]["group_ids"] == [group["id"]]
    assert admin.post("/groups", json={"name": "HR"}).status_code == 409
    weak = admin.post("/users", json={"email": "b@example.com", "role": "viewer", "password": "x"})
    assert weak.status_code == 400
    assert admin.delete(f"/groups/{group['id']}/members/{user['id']}").status_code == 204
    assert admin.get("/groups").json()[0]["member_ids"] == []


# One user's conversations are invisible to another user of the same tenant.
def test_conversations_belong_to_their_user(app, auth_headers):
    first = TestClient(app, headers=auth_headers("viewer"))
    second = TestClient(app, headers=auth_headers("viewer"))
    conversation_id = first.post("/chat", json={"question": "Hello?"}).json()["conversation_id"]

    assert second.get(f"/conversations/{conversation_id}").status_code == 404
    assert second.get("/conversations").json() == []
    assert first.get(f"/conversations/{conversation_id}").status_code == 200


def test_the_api_refuses_to_start_without_a_secret(fake_service):
    fake_service.settings = fake_service.settings.model_copy(update={"jwt_secret": None})

    with pytest.raises(MissingJwtSecretError, match="RAGOPS_JWT_SECRET"):
        create_app(fake_service)
