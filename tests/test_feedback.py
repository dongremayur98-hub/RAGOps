"""Tests for answer feedback (M8.2 part 2): thumbs up or down on one's own answer."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from ragops.api.app import create_app

LEAVE_TEXT = "Employees accrue annual leave every month."


@pytest.fixture
def client(fake_service, auth_headers):
    with TestClient(create_app(fake_service), headers=auth_headers("admin")) as test_client:
        yield test_client


# Asks one question as the client's user and returns the answer's trace id.
def ask(client):
    return client.post("/chat", json={"question": LEAVE_TEXT}).json()["trace_id"]


def stored_feedback(fake_service):
    with fake_service.conversations.engine.connect() as connection:
        rows = connection.execute(text("SELECT rating FROM answer_feedback")).all()
    return [row[0] for row in rows]


def test_a_thumbs_down_is_stored_and_replaced_by_a_later_thumbs_up(client, fake_service):
    trace_id = ask(client)

    first = client.post("/feedback", json={"trace_id": trace_id, "rating": "down"})
    second = client.post("/feedback", json={"trace_id": trace_id, "rating": "up"})

    assert first.status_code == 200 and second.status_code == 200
    assert stored_feedback(fake_service) == [1]  # one row per answer, now "up"


def test_feedback_is_sent_to_langfuse_as_a_score_when_a_scorer_is_set(client, fake_service):
    scores = []
    fake_service.score_trace = lambda trace_id, name, value: scores.append((trace_id, name, value))
    trace_id = ask(client)

    client.post("/feedback", json={"trace_id": trace_id, "rating": "down"})
    client.post("/feedback", json={"trace_id": trace_id, "rating": "up"})

    assert scores == [(trace_id, "user_feedback", 0.0), (trace_id, "user_feedback", 1.0)]


def test_a_failing_scorer_does_not_lose_the_feedback(client, fake_service):
    def failing_scorer(trace_id, name, value):
        raise ConnectionError("langfuse is down")

    fake_service.score_trace = failing_scorer
    trace_id = ask(client)

    response = client.post("/feedback", json={"trace_id": trace_id, "rating": "up"})

    assert response.status_code == 200
    assert stored_feedback(fake_service) == [1]


# Nobody can rate, or probe the existence of, another user's answer: the same 404 as no answer.
def test_another_users_answer_and_unknown_traces_are_not_found(client, fake_service, auth_headers):
    trace_id = ask(client)
    other_user = TestClient(create_app(fake_service), headers=auth_headers("admin"))

    other = other_user.post("/feedback", json={"trace_id": trace_id, "rating": "up"})
    unknown = client.post("/feedback", json={"trace_id": "0" * 32, "rating": "up"})

    assert other.status_code == 404 and unknown.status_code == 404
    assert other.json()["error"]["code"] == "not_found"
    assert stored_feedback(fake_service) == []


@pytest.mark.parametrize(
    "body",
    [
        {"trace_id": "x" * 32, "rating": "great"},
        {"trace_id": "x" * 100, "rating": "up"},
        {"trace_id": "x" * 32, "rating": "up", "comment": "free text is not accepted"},
    ],
)
def test_bad_feedback_is_refused(client, body):
    assert client.post("/feedback", json=body).status_code == 422
