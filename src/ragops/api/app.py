"""The HTTP API (M4.4): documents, jobs, chat and conversations, over RagService.

The routes only translate HTTP to RagService calls and back; the use cases stay in the
service, so the API and the scripts behave the same. Routes are plain `def` functions:
FastAPI runs them in a thread pool, because the service blocks (database, Gemini).

Every response carries an X-Request-ID header. Errors have one shape,
{"error": {"code", "message", "request_id"}}; an unexpected error says only that something
went wrong, with the request id to find the details in the log, never the details.

There is no login until Phase 5, so the server listens on localhost only (__main__.py), and
every request acts as the one local user.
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
from fastapi.responses import JSONResponse
from sqlalchemy import text

from ragops.api.schemas import (
    ChatIn,
    ChatOut,
    ConversationDetailOut,
    ConversationOut,
    DocumentOut,
    JobOut,
    MessageOut,
    SourceOut,
    UploadOut,
    UsageOut,
)
from ragops.config import Settings
from ragops.db.conversations import LOCAL_USER_ID, ConversationNotFoundError
from ragops.db.documents import DocumentNotFoundError
from ragops.db.engine import schema_revisions
from ragops.ingestion.pipeline import IngestionError
from ragops.ingestion.validation import InvalidFileError
from ragops.presentation import retrieval_details
from ragops.providers.gemini import UsageLimitError
from ragops.service import InvalidQuestionError, RagService, build_service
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
    (ConversationNotFoundError, 404, "not_found"),
)


class UploadTooLargeError(Exception):
    """The upload is larger than settings.max_upload_mb."""


def _error(request: Request, status: int, code: str, message: str) -> JSONResponse:
    request_id = getattr(request.state, "request_id", "")
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "request_id": request_id}},
        headers={"X-Request-ID": request_id},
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

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        incoming = request.headers.get("X-Request-ID", "")
        request_id = incoming if _REQUEST_ID.match(incoming) else uuid.uuid4().hex
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response

    for error_type, status, code in _USER_ERRORS:

        def handle_user_error(request: Request, error: Exception, status=status, code=code):
            return _error(request, status, code, str(error))

        app.add_exception_handler(error_type, handle_user_error)

    @app.exception_handler(UploadTooLargeError)
    def handle_too_large(request: Request, _error_value: UploadTooLargeError):
        message = f"the file is larger than {service.settings.max_upload_mb} MB"
        return _error(request, 413, "file_too_large", message)

    @app.exception_handler(UsageLimitError)
    def handle_usage_limit(request: Request, error: UsageLimitError):
        return _error(request, 429, "usage_limit", f"Daily limit reached: {error}")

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
        file: Annotated[UploadFile, File()],
        document_id: Annotated[str | None, Form()] = None,
    ):
        filename = Path(file.filename or "upload.pdf").name
        max_bytes = service.settings.max_upload_mb * 1024 * 1024
        with tempfile.TemporaryDirectory() as folder:
            path = _save_upload(file, max_bytes, Path(folder))
            submission = service.submit(path, filename, document_id=document_id)
        return UploadOut(
            document=DocumentOut.model_validate(submission.record),
            created=submission.created,
            job=None if submission.job is None else JobOut.model_validate(submission.job),
        )

    @app.get("/documents", response_model=list[DocumentOut])
    def list_documents():
        return [DocumentOut.model_validate(record) for record in service.list_documents()]

    # One document; a deleted one is gone as far as the API is concerned.
    @app.get("/documents/{document_id}", response_model=DocumentOut)
    def get_document(document_id: str):
        record = service.registry.get(document_id)
        if record is None or record.deleted_at is not None:
            raise DocumentNotFoundError("That document does not exist.")
        return DocumentOut.model_validate(record)

    # Hides the document at once; the returned job removes it.
    @app.delete("/documents/{document_id}", status_code=202, response_model=JobOut)
    def delete_document(document_id: str):
        record = service.registry.get(document_id)
        if record is None or record.deleted_at is not None:
            raise DocumentNotFoundError("That document does not exist.")
        return JobOut.model_validate(service.request_delete(document_id))

    @app.get("/documents/{document_id}/jobs", response_model=list[JobOut])
    def document_jobs(document_id: str):
        return [JobOut.model_validate(job) for job in service.jobs.for_document(document_id)]

    @app.get("/jobs/{job_id}", response_model=JobOut)
    def get_job(job_id: str):
        job = service.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="That job does not exist.")
        return JobOut.model_validate(job)

    # Answers a question, in a new conversation or a given one, and stores both. The answer
    # comes with the passages it was based on and how it was answered, as the UI shows them.
    @app.post("/chat", response_model=ChatOut)
    def chat(body: ChatIn):
        conversation, answer, stage_seconds = service.chat(
            LOCAL_USER_ID, body.question, body.conversation_id, body.document_ids
        )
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

    # Today's estimated spend, from the local usage ledger.
    @app.get("/usage/today", response_model=UsageOut)
    def usage_today():
        return UsageOut(spent_today_usd=service.usage_ledger.spent_today_usd())

    @app.get("/conversations", response_model=list[ConversationOut])
    def list_conversations():
        conversations = service.conversations.list_for_user(LOCAL_USER_ID)
        return [ConversationOut.model_validate(conversation) for conversation in conversations]

    @app.get("/conversations/{conversation_id}", response_model=ConversationDetailOut)
    def get_conversation(conversation_id: str):
        conversation = service.conversations.get(conversation_id, LOCAL_USER_ID)
        if conversation is None:
            raise ConversationNotFoundError("That conversation does not exist.")
        messages = service.conversations.messages(conversation_id)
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
