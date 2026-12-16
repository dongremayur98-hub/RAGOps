"""A small load test (M8.3 part 2): many chats at once through the API app, offline.

Fake Gemini parts, real storage, the real thread pool: it checks that this process holds up
under concurrent requests (SQLite writes, the rate limiter, traces), not how fast Gemini is.
scripts/load_test.py measures a running deployment.
"""

import json
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from ragops.api.app import create_app

LEAVE_TEXT = "Employees accrue annual leave every month."
REQUESTS = 40
THREADS = 10


def test_many_chats_at_once_all_succeed_and_are_stored(
    fake_service, auth_headers, make_pdf, tmp_path
):
    from ragops.auth.access import operator_access

    fake_service.settings = fake_service.settings.model_copy(
        update={
            "chat_requests_per_minute_per_user": 1000,
            "chat_requests_per_minute_per_tenant": 1000,
        }
    )
    fake_service.ingest(operator_access(), make_pdf([LEAVE_TEXT]), "leave.pdf")
    app = create_app(fake_service)
    headers = auth_headers("admin")

    def one_chat(number):
        # One client per request: a TestClient is not meant to be shared between threads.
        with TestClient(app, headers=headers) as client:
            return client.post("/chat", json={"question": f"{LEAVE_TEXT} ({number})"})

    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        responses = list(pool.map(one_chat, range(REQUESTS)))

    assert [response.status_code for response in responses] == [200] * REQUESTS
    trace_ids = {response.json()["trace_id"] for response in responses}
    assert len(trace_ids) == REQUESTS  # every question got its own trace
    lines = [
        line
        for path in (tmp_path / "traces").glob("*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert {json.loads(line)["trace_id"] for line in lines} == trace_ids  # none lost or torn
