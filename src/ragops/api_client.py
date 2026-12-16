"""A small client for the RAGOps HTTP API (M4.5), used by the web page.

The page talks to the API like any other client, so it holds no business logic and needs no
Gemini key: the API process owns the service, the database and the key. Responses come back
as the API's own schema models. Any error response raises ApiError with the API's message,
which was written for users; an unexpected error says only that something went wrong.

From M5.2 every call but health and login needs a login: login() stores the bearer token on
this client, so one client serves one user. The page keeps a client per browser session.
"""

import time

import httpx
from pydantic_settings import BaseSettings, SettingsConfigDict

from ragops.api.schemas import (
    AssetOut,
    ChatOut,
    ClarificationOut,
    ConversationDetailOut,
    ConversationOut,
    DocumentOut,
    FeedbackOut,
    JobOut,
    TokenOut,
    UploadOut,
    UsageOut,
    UserOut,
)

FINISHED_JOB_STATUSES = ("succeeded", "failed")
# Answering can take a while: a follow-up rewrite, retrieval and one generation call.
REQUEST_TIMEOUT_SECONDS = 120.0


# The answer, or the agent's question, by the response's status.
def _chat_result(body: dict) -> ChatOut | ClarificationOut:
    if body.get("status") == "needs_clarification":
        return ClarificationOut.model_validate(body)
    return ChatOut.model_validate(body)


class ClientSettings(BaseSettings):
    """Only the API's address, read like Settings (environment, .env), so the page never
    asks for the Gemini key."""

    model_config = SettingsConfigDict(env_prefix="RAGOPS_", env_file=".env", extra="ignore")

    api_url: str = "http://127.0.0.1:8000"


class ApiError(Exception):
    """An error response from the API: its HTTP status, code, message and request id."""

    def __init__(self, status: int, code: str, message: str, request_id: str | None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.request_id = request_id


class RagOpsClient:
    """Calls the API. Tests pass FastAPI's TestClient (an httpx.Client) as http_client."""

    # base_url is where the API listens; http_client, when given, is used instead of a new one.
    def __init__(self, base_url: str | None = None, http_client: httpx.Client | None = None):
        if http_client is None:
            http_client = httpx.Client(base_url=base_url, timeout=REQUEST_TIMEOUT_SECONDS)
        self.http = http_client

    # Sends one request and returns the decoded JSON body, or raises ApiError.
    def _request(self, method: str, path: str, **kwargs):
        return self._send(method, path, **kwargs).json()

    # Sends one request and returns the successful response, or raises ApiError.
    def _send(self, method: str, path: str, **kwargs) -> httpx.Response:
        response = self.http.request(method, path, **kwargs)
        if response.is_success:
            return response
        try:
            error = response.json()["error"]
            code, message = error["code"], error["message"]
        except (ValueError, KeyError, TypeError):
            code, message = "http_error", f"The API answered with status {response.status_code}."
        raise ApiError(response.status_code, code, message, response.headers.get("X-Request-ID"))

    # Logs in and keeps the token for every later call. A wrong email or password raises
    # ApiError (401) with the API's message, the same for every kind of failure.
    def login(self, email: str, password: str, tenant: str = "default") -> TokenOut:
        form = {"username": email, "password": password, "tenant": tenant}
        token = TokenOut.model_validate(self._request("POST", "/auth/token", data=form))
        self.http.headers["Authorization"] = f"Bearer {token.access_token}"
        return token

    # Forgets the token; the next call needs a new login.
    def logout(self) -> None:
        self.http.headers.pop("Authorization", None)

    @property
    def is_logged_in(self) -> bool:
        return "Authorization" in self.http.headers

    def me(self) -> UserOut:
        return UserOut.model_validate(self._request("GET", "/me"))

    def health(self) -> dict:
        return self._request("GET", "/health")

    def list_documents(self) -> list[DocumentOut]:
        return [DocumentOut.model_validate(item) for item in self._request("GET", "/documents")]

    # Uploads a file's bytes under the user's filename; the API registers it and queues a job.
    def upload(self, filename: str, content: bytes, document_id: str | None = None) -> UploadOut:
        data = {} if document_id is None else {"document_id": document_id}
        files = {"file": (filename, content, "application/octet-stream")}
        return UploadOut.model_validate(self._request("POST", "/documents", files=files, data=data))

    # A document's tables, figures and scanned pages (M6.4).
    def list_assets(self, document_id: str) -> list[AssetOut]:
        items = self._request("GET", f"/documents/{document_id}/assets")
        return [AssetOut.model_validate(item) for item in items]

    # An asset's PNG bytes, for a thumbnail.
    def asset_image(self, asset_id: str) -> bytes:
        return self._send("GET", f"/assets/{asset_id}/image").content

    def get_job(self, job_id: str) -> JobOut:
        return JobOut.model_validate(self._request("GET", f"/jobs/{job_id}"))

    # Polls a job until it succeeds or fails, or until wait_seconds pass; returns its last state.
    def wait_for_job(
        self, job_id: str, wait_seconds: float = 60.0, poll_seconds: float = 1.0
    ) -> JobOut:
        deadline = time.monotonic() + wait_seconds
        job = self.get_job(job_id)
        while job.status not in FINISHED_JOB_STATUSES and time.monotonic() < deadline:
            time.sleep(poll_seconds)
            job = self.get_job(job_id)
        return job

    # Hides the document at once and queues the purge of its chunks and files.
    def delete_document(self, document_id: str) -> JobOut:
        return JobOut.model_validate(self._request("DELETE", f"/documents/{document_id}"))

    def chat(
        self,
        question: str,
        conversation_id: str | None = None,
        document_ids: list[str] | None = None,
    ) -> ChatOut | ClarificationOut:
        body = {"question": question, "conversation_id": conversation_id}
        if document_ids is not None:
            body["document_ids"] = document_ids
        return _chat_result(self._request("POST", "/chat", json=body))

    # The user's reply to the agent's question; returns the answer.
    def answer_clarification(self, clarification_id: str, reply: str) -> ChatOut:
        path = f"/chat/clarifications/{clarification_id}"
        return ChatOut.model_validate(self._request("POST", path, json={"reply": reply}))

    # Thumbs up or down ("up" or "down") on one of this user's answers, by its trace id.
    def rate_answer(self, trace_id: str, rating: str) -> FeedbackOut:
        body = {"trace_id": trace_id, "rating": rating}
        return FeedbackOut.model_validate(self._request("POST", "/feedback", json=body))

    def list_conversations(self) -> list[ConversationOut]:
        items = self._request("GET", "/conversations")
        return [ConversationOut.model_validate(item) for item in items]

    def get_conversation(self, conversation_id: str) -> ConversationDetailOut:
        body = self._request("GET", f"/conversations/{conversation_id}")
        return ConversationDetailOut.model_validate(body)

    def spent_today_usd(self) -> float:
        return UsageOut.model_validate(self._request("GET", "/usage/today")).spent_today_usd
