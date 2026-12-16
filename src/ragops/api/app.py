"""The HTTP API (M4.4): documents, jobs, chat and conversations, over RagService.

The routes only translate HTTP to RagService calls and back; the use cases stay in the
service, so the API and the scripts behave the same. Routes are plain `def` functions:
FastAPI runs them in a thread pool, because the service blocks (database, Gemini).

Every response carries an X-Request-ID header. Errors have one shape,
{"error": {"code", "message", "request_id"}}; an unexpected error says only that something
went wrong, with the request id to find the details in the log, never the details.

Every route except /health, /ready and /auth/token needs a bearer token (M5.2,
api/security.py): viewers read and ask, editors also upload and delete, admins also manage
users and groups and read the audit log (api/accounts.py). The server still listens on
localhost only (__main__.py) until production (P8) puts TLS in front of it.

Chat, uploads and logins are rate-limited (M5.4, rate_limit.py): over a limit the answer is
429 with a Retry-After header. The request id is also put in a context variable, so log
lines and audit events made while serving the request carry it.
"""

import logging
import re
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from sqlalchemy import text

from ragops.agents.budget import AgentBudgetExceededError
from ragops.agents.graph import ClarificationRequested
from ragops.api.accounts import SelfChangeError
from ragops.api.accounts import router as accounts_router
from ragops.api.schemas import (
    AclEntryIo,
    AclIn,
    AssetOut,
    ChatIn,
    ChatOut,
    ClarificationIn,
    ClarificationOut,
    ConversationDetailOut,
    ConversationOut,
    DocumentOut,
    FeedbackIn,
    FeedbackOut,
    JobOut,
    MessageOut,
    SourceOut,
    UploadOut,
    UsageOut,
)
from ragops.api.security import (
    EditorAccess,
    NotAuthenticatedError,
    ViewerAccess,
)
from ragops.auth.access import PermissionDeniedError
from ragops.auth.passwords import WeakPasswordError
from ragops.config import Settings
from ragops.db.assets import AssetNotFoundError
from ragops.db.clarifications import ClarificationNotFoundError
from ragops.db.conversations import AnswerNotFoundError, ConversationNotFoundError
from ragops.db.documents import DocumentNotFoundError
from ragops.db.engine import schema_revisions
from ragops.db.jobs import JobNotFoundError
from ragops.db.users import DuplicateNameError, UserNotFoundError
from ragops.ingestion.pipeline import IngestionError
from ragops.ingestion.validation import InvalidFileError
from ragops.logging_setup import request_id_var
from ragops.models import AclEntry
from ragops.presentation import retrieval_details
from ragops.providers.gemini import UsageLimitError
from ragops.rate_limit import RateLimitedError, RateLimiter
from ragops.service import InvalidAclError, InvalidQuestionError, RagService, build_service
from ragops.worker import start_worker_thread

logger = logging.getLogger(__name__)

# An incoming X-Request-ID is reused only if it looks like an id, so a client can't put
# arbitrary text into our logs.
_REQUEST_ID = re.compile(r"^[A-Za-z0-9-]{8,64}$")
UPLOAD_READ_BYTES = 1024 * 1024

# Errors whose message was written for users, with their HTTP status and code.
_USER_ERRORS = (
    (InvalidFileError, 400, "invalid_file"),
    (IngestionError, 400, "invalid_file"),
    (InvalidQuestionError, 400, "invalid_question"),
    (DocumentNotFoundError, 404, "not_found"),
    (AssetNotFoundError, 404, "not_found"),
    (ConversationNotFoundError, 404, "not_found"),
    (AnswerNotFoundError, 404, "not_found"),
    (ClarificationNotFoundError, 404, "not_found"),
    (JobNotFoundError, 404, "not_found"),
    (InvalidAclError, 400, "invalid_request"),
    (UserNotFoundError, 404, "not_found"),
    (PermissionDeniedError, 403, "forbidden"),
    (DuplicateNameError, 409, "conflict"),
    (WeakPasswordError, 400, "invalid_request"),
    (SelfChangeError, 400, "invalid_request"),
)


class UploadTooLargeError(Exception):
    """The upload is larger than settings.max_upload_mb."""


class MissingJwtSecretError(RuntimeError):
    """The API can't sign logins without RAGOPS_JWT_SECRET."""


def _error(
    request: Request, status: int, code: str, message: str, headers: dict | None = None
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", "")
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "request_id": request_id}},
        headers={"X-Request-ID": request_id, **(headers or {})},
    )


# Copies an upload to a temporary file in pieces, refusing it once it passes max_bytes, so a
# huge upload is never held in memory whole.
def _save_upload(upload: UploadFile, max_bytes: int, folder: Path) -> Path:
    path = folder / "upload.pdf"
    written = 0
    with path.open("wb") as destination:
        while True:
            piece = upload.file.read(UPLOAD_READ_BYTES)
            if not piece:
                break
            written += len(piece)
            if written > max_bytes:
                raise UploadTooLargeError
            destination.write(piece)
    return path


def create_app(service: RagService, run_worker_thread: bool = False) -> FastAPI:
    if service.settings.jwt_secret is None:
        raise MissingJwtSecretError(
            "Set RAGOPS_JWT_SECRET (at least 32 characters; openssl rand -hex 32 makes one)."
        )

    # Starts the in-process worker (local mode with Chroma) and stops it on shutdown, after
    # the job in progress.
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        worker = None
        if run_worker_thread:
            worker = start_worker_thread(service)
        yield
        if worker is not None:
            thread, stop = worker
            stop.set()
            thread.join(timeout=60)

    app = FastAPI(title="RAGOps", version="0.1.0", lifespan=lifespan)
    app.state.service = service  # for the routes and dependencies in other modules
    limiter = RateLimiter()
    app.state.rate_limiter = limiter
    settings = service.settings
    app.include_router(accounts_router)

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        incoming = request.headers.get("X-Request-ID", "")
        request_id = incoming if _REQUEST_ID.match(incoming) else uuid.uuid4().hex
        request.state.request_id = request_id
        token = request_id_var.set(request_id)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = request_id
        return response

    for error_type, status, code in _USER_ERRORS:

        def handle_user_error(request: Request, error: Exception, status=status, code=code):
            return _error(request, status, code, str(error))

        app.add_exception_handler(error_type, handle_user_error)

    # 401 tells the client to log in (again); the header is what the OAuth2 standard asks for.
    @app.exception_handler(NotAuthenticatedError)
    def handle_not_authenticated(request: Request, error: NotAuthenticatedError):
        headers = {"WWW-Authenticate": "Bearer"}
        return _error(request, 401, "unauthorized", str(error), headers)

    @app.exception_handler(UploadTooLargeError)
    def handle_too_large(request: Request, _error_value: UploadTooLargeError):
        message = f"the file is larger than {service.settings.max_upload_mb} MB"
        return _error(request, 413, "file_too_large", message)

    @app.exception_handler(RateLimitedError)
    def handle_rate_limited(request: Request, error: RateLimitedError):
        headers = {"Retry-After": str(error.retry_after)}
        return _error(request, 429, "rate_limited", str(error), headers)

    @app.exception_handler(UsageLimitError)
    def handle_usage_limit(request: Request, error: UsageLimitError):
        return _error(request, 429, "usage_limit", f"Daily limit reached: {error}")

    # One question used up the agent's own budget (M7.3). Not a daily limit: other questions
    # still work, and the same question can be asked in simpler parts.
    @app.exception_handler(AgentBudgetExceededError)
    def handle_agent_budget(request: Request, error: AgentBudgetExceededError):
        message = (
            "This question needed more work than one question may use "
            f"({error.limit}). Try asking its parts one at a time."
        )
        return _error(request, 422, "agent_budget_exceeded", message)

    @app.exception_handler(HTTPException)
    def handle_http_error(request: Request, error: HTTPException):
        return _error(request, error.status_code, "http_error", str(error.detail))

    # Says which fields are wrong without echoing the values sent.
    @app.exception_handler(RequestValidationError)
    def handle_invalid_request(request: Request, error: RequestValidationError):
        problems = []
        for problem in error.errors():
            location = ".".join(str(part) for part in problem["loc"])
            problems.append(f"{location}: {problem['msg']}")
        return _error(request, 422, "invalid_request", "; ".join(problems))

    @app.exception_handler(Exception)
    def handle_unexpected(request: Request, error: Exception):
        logger.error(
            "request failed",
            exc_info=error,
            extra={"fields": {"request_id": request.state.request_id, "path": request.url.path}},
        )
        return _error(request, 500, "internal_error", "Something went wrong on our side.")

    # Liveness: the process answers.
    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    # Readiness: the database answers and its schema is the newest.
    @app.get("/ready")
    def ready(request: Request):
        engine = service.registry.engine
        try:
            with engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            head, current = schema_revisions(engine)
        except Exception as error:
            logger.warning("not ready", extra={"fields": {"error": type(error).__name__}})
            return _error(request, 503, "not_ready", "The database is not reachable.")
        if current != head:
            return _error(request, 503, "not_ready", "The database schema is not current.")
        return {"status": "ready"}

    # Uploads a PDF, Word (.docx) or Markdown file: registered at once, ingested by a job.
    # document_id makes it a new version of that document.
    @app.post("/documents", status_code=202, response_model=UploadOut)
    def upload_document(
        access: EditorAccess,
        file: Annotated[UploadFile, File()],
        document_id: Annotated[str | None, Form()] = None,
    ):
        limiter.check(
            f"upload:{access.tenant_id}:{access.user_id}", settings.uploads_per_minute_per_user
        )
        filename = Path(file.filename or "upload.pdf").name
        max_bytes = service.settings.max_upload_mb * 1024 * 1024
        with tempfile.TemporaryDirectory() as folder:
            path = _save_upload(file, max_bytes, Path(folder))
            submission = service.submit(access, path, filename, document_id=document_id)
        return UploadOut(
            document=DocumentOut.model_validate(submission.record),
            created=submission.created,
            job=None if submission.job is None else JobOut.model_validate(submission.job),
        )

    @app.get("/documents", response_model=list[DocumentOut])
    def list_documents(access: ViewerAccess):
        records = service.list_documents(access)
        return [DocumentOut.model_validate(record) for record in records]

    # One document the caller may read; a deleted or unshared one does not exist for them.
    @app.get("/documents/{document_id}", response_model=DocumentOut)
    def get_document(document_id: str, access: ViewerAccess):
        return DocumentOut.model_validate(service.get_document(access, document_id))

    # Hides the document at once; the returned job removes it.
    @app.delete("/documents/{document_id}", status_code=202, response_model=JobOut)
    def delete_document(document_id: str, access: EditorAccess):
        return JobOut.model_validate(service.request_delete(access, document_id))

    @app.get("/documents/{document_id}/jobs", response_model=list[JobOut])
    def document_jobs(document_id: str, access: ViewerAccess):
        jobs = service.document_jobs(access, document_id)
        return [JobOut.model_validate(job) for job in jobs]

    # Who the document is shared with (M5.3), for those who may change it.
    @app.get("/documents/{document_id}/acl", response_model=list[AclEntryIo])
    def get_acl(document_id: str, access: EditorAccess):
        return [AclEntryIo.model_validate(entry) for entry in service.get_acl(access, document_id)]

    # Replaces who the document is shared with; the next question already uses it.
    @app.put("/documents/{document_id}/acl", response_model=list[AclEntryIo])
    def set_acl(document_id: str, body: AclIn, access: EditorAccess):
        entries = []
        for entry in body.entries:
            entries.append(AclEntry(entry.principal_type, entry.principal_id, entry.permission))
        saved = service.set_acl(access, document_id, entries)
        return [AclEntryIo.model_validate(entry) for entry in saved]

    # The tables, figures and scanned pages of a document the caller may read (M6.4).
    @app.get("/documents/{document_id}/assets", response_model=list[AssetOut])
    def list_assets(document_id: str, access: ViewerAccess):
        assets = service.list_assets(access, document_id)
        return [AssetOut.model_validate(asset) for asset in assets]

    # An asset's picture, for thumbnails next to a citation. nosniff, so a browser never
    # treats it as anything but a PNG.
    @app.get("/assets/{asset_id}/image")
    def asset_image(asset_id: str, access: ViewerAccess):
        return Response(
            service.asset_image(access, asset_id),
            media_type="image/png",
            headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=300"},
        )

    @app.get("/jobs/{job_id}", response_model=JobOut)
    def get_job(job_id: str, access: ViewerAccess):
        return JobOut.model_validate(service.get_job(access, job_id))

    # The user's limit first, so a request it refuses doesn't use up the tenant's.
    def check_chat_limits(access) -> None:
        limiter.check(
            f"chat:user:{access.tenant_id}:{access.user_id}",
            settings.chat_requests_per_minute_per_user,
        )
        limiter.check(
            f"chat:tenant:{access.tenant_id}", settings.chat_requests_per_minute_per_tenant
        )

    # The answer as the UI shows it: the passages it was based on and how it was answered.
    def chat_out(conversation, answer, stage_seconds) -> ChatOut:
        sources = []
        for position, chunk in enumerate(answer.sources):
            sources.append(
                SourceOut(
                    source_id=f"S{position + 1}",
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    filename=chunk.filename,
                    title=chunk.title,
                    page_number=chunk.page_number,
                    similarity=chunk.similarity,
                    text=chunk.text,
                    kind=chunk.kind,
                    asset_id=chunk.asset_id,
                )
            )
        return ChatOut(
            conversation_id=conversation.id,
            answer_found=answer.answer_found,
            abstain_reason=answer.abstain_reason,
            sentences=answer.sentences,
            citations=answer.citations,
            sources=sources,
            details=retrieval_details(service.settings, stage_seconds),
            cost_usd=answer.cost_usd,
            trace_id=answer.trace_id,
        )

    # Answers a question, in a new conversation or a given one, and stores both. The answer
    # comes with the passages it was based on and how it was answered, as the UI shows them.
    # With agent_clarification on, the agent may instead ask one question first: the response
    # then has status "needs_clarification" and POST /chat/clarifications/{id} continues it.
    @app.post("/chat", response_model=ChatOut | ClarificationOut)
    def chat(body: ChatIn, access: ViewerAccess):
        check_chat_limits(access)
        try:
            conversation, answer, stage_seconds = service.chat(
                access, body.question, body.conversation_id, body.document_ids
            )
        except ClarificationRequested as pause:
            return ClarificationOut(
                clarification_id=pause.clarification_id, question=pause.question
            )
        return chat_out(conversation, answer, stage_seconds)

    # The user's reply to the agent's question; returns the answer. Limited like chat; an id
    # that is not this user's live pause is the same 404 whatever the reason.
    @app.post("/chat/clarifications/{clarification_id}", response_model=ChatOut)
    def answer_clarification(clarification_id: str, body: ClarificationIn, access: ViewerAccess):
        check_chat_limits(access)
        conversation, answer, stage_seconds = service.answer_clarification(
            access, clarification_id, body.reply
        )
        return chat_out(conversation, answer, stage_seconds)

    # A thumbs up or down on one of the caller's own answers, found by the trace_id /chat
    # returned. Rating again replaces the rating. Rate-limited like chat.
    @app.post("/feedback", response_model=FeedbackOut)
    def feedback(body: FeedbackIn, access: ViewerAccess):
        limiter.check(
            f"feedback:user:{access.tenant_id}:{access.user_id}",
            settings.chat_requests_per_minute_per_user,
        )
        service.rate_answer(access, body.trace_id, body.rating)
        return FeedbackOut(trace_id=body.trace_id, rating=body.rating)

    # Today's estimated spend of the caller's own tenant, from the local usage ledger (never
    # the whole system's, which would show how busy other tenants are).
    @app.get("/usage/today", response_model=UsageOut)
    def usage_today(access: ViewerAccess):
        return UsageOut(spent_today_usd=service.usage_ledger.spent_today_usd(access.tenant_id))

    @app.get("/conversations", response_model=list[ConversationOut])
    def list_conversations(access: ViewerAccess):
        conversations = service.list_conversations(access)
        return [ConversationOut.model_validate(conversation) for conversation in conversations]

    # A conversation with its messages; answers citing documents the caller can no longer
    # read are hidden.
    @app.get("/conversations/{conversation_id}", response_model=ConversationDetailOut)
    def get_conversation(conversation_id: str, access: ViewerAccess):
        conversation, messages = service.conversation_detail(access, conversation_id)
        return ConversationDetailOut(
            conversation=ConversationOut.model_validate(conversation),
            messages=[MessageOut.model_validate(message) for message in messages],
        )

    return app


# The app on the real parts, for uvicorn. With Chroma the worker runs inside this process;
# with pgvector, run "python -m ragops.worker" next to it.
def app_from_environment() -> FastAPI:
    settings = Settings()
    service = build_service(settings)
    return create_app(service, run_worker_thread=settings.vector_store == "chroma")
