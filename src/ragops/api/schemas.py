"""What the API sends and accepts, as Pydantic models (M4.4).

Responses list their fields explicitly, so nothing internal leaks by accident when a record
gains a field. FastAPI also turns these into the OpenAPI page at /docs.
"""

from pydantic import BaseModel, ConfigDict, Field


class Record(BaseModel):
    """Base for responses built from the package's own dataclasses."""

    model_config = ConfigDict(from_attributes=True)


class DocumentOut(Record):
    id: str
    filename: str
    title: str | None
    status: str  # of the newest version: uploaded ... ready, failed, deleting
    error_message: str | None
    page_count: int
    chunk_count: int | None
    version_id: str
    version_no: int
    current_version_id: str | None  # the ready version answers come from
    created_at: str
    updated_at: str


class JobOut(Record):
    id: str
    kind: str
    status: str
    document_id: str
    document_version_id: str | None
    attempts: int
    max_attempts: int
    last_error: str | None
    run_after: str
    created_at: str
    updated_at: str


class UploadOut(BaseModel):
    document: DocumentOut
    created: bool  # a new document or version was registered
    job: JobOut | None  # None: the file is already ready or being ingested


class ChatIn(BaseModel):
    question: str
    conversation_id: str | None = None  # None starts a new conversation
    document_ids: list[str] | None = Field(default=None, max_length=100)


class CitationOut(Record):
    source_id: str
    document_id: str
    filename: str
    title: str
    page_number: int


class SentenceOut(Record):
    text: str
    source_ids: list[str]


class ChatOut(BaseModel):
    conversation_id: str
    answer_found: bool
    abstain_reason: str | None
    sentences: list[SentenceOut]
    citations: list[CitationOut]
    trace_id: str


class ConversationOut(Record):
    id: str
    title: str
    created_at: str
    updated_at: str


class MessageOut(Record):
    id: str
    role: str
    content: str
    answer_found: bool | None
    abstain_reason: str | None
    citations: list[CitationOut]
    created_at: str


class ConversationDetailOut(BaseModel):
    conversation: ConversationOut
    messages: list[MessageOut]


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str


class ErrorOut(BaseModel):
    error: ErrorDetail
