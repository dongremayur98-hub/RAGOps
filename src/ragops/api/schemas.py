"""What the API sends and accepts, as Pydantic models (M4.4).

Responses list their fields explicitly, so nothing internal leaks by accident when a record
gains a field. FastAPI also turns these into the OpenAPI page at /docs.
"""

from typing import Literal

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
    owner_user_id: str | None  # who uploaded it; None for documents from before logins
    created_at: str
    updated_at: str


class AclEntryIo(Record):
    """One grant: a user, a group or the whole tenant may read or write the document."""

    principal_type: Literal["user", "group", "tenant"]
    principal_id: str = Field(min_length=1, max_length=36)
    permission: Literal["read", "write"]


class AclIn(BaseModel):
    """The document's complete list of grants; it replaces the old list."""

    entries: list[AclEntryIo] = Field(max_length=200)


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


class FeedbackIn(BaseModel):
    # No free-text comment: the API refuses unknown fields, so no user text is stored or sent.
    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(min_length=1, max_length=64)  # the trace_id /chat returned
    rating: Literal["up", "down"]


class FeedbackOut(BaseModel):
    trace_id: str
    rating: Literal["up", "down"]


class CitationOut(Record):
    source_id: str
    document_id: str
    filename: str
    title: str
    page_number: int
    asset_id: str | None = None  # the table, figure or page image cited (GET /assets/{id}/image)


class SentenceOut(Record):
    text: str
    source_ids: list[str]


class SourceOut(BaseModel):
    """One passage the answer was based on, for the retrieved-context inspector."""

    source_id: str  # "S1", "S2", ...: the ids the sentences cite
    chunk_id: str
    document_id: str
    filename: str
    title: str
    page_number: int  # the section number for DOCX and Markdown files
    similarity: float
    text: str
    kind: str = "text"  # text, ocr, table or figure
    asset_id: str | None = None  # the asset it was made from, if any


class AssetOut(Record):
    """A table, figure or scanned page of a document (P6), without its image."""

    id: str
    document_id: str
    kind: str  # page_image, table or figure
    page_number: int
    bbox: list[float] | None  # [x0, y0, x1, y1] in PDF points; None for a whole page
    has_image: bool  # GET /assets/{id}/image returns it
    extracted_markdown: str | None
    description: str | None
    produced_by: str


class ClarificationIn(BaseModel):
    reply: str


class ClarificationOut(BaseModel):
    """The agent needs one thing from the user before it answers (ADR-0028)."""

    status: Literal["needs_clarification"] = "needs_clarification"
    clarification_id: str
    question: str


class ChatOut(BaseModel):
    status: Literal["answered"] = "answered"
    conversation_id: str
    answer_found: bool
    abstain_reason: str | None
    sentences: list[SentenceOut]
    citations: list[CitationOut]
    sources: list[SourceOut]
    details: list[str]  # how it was answered: the retrieval setup and each stage's seconds
    cost_usd: float  # estimated at paid-tier prices
    trace_id: str


class UsageOut(BaseModel):
    # Estimated paid-tier cost of the caller's tenant's Gemini calls today (UTC).
    spent_today_usd: float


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


class TokenOut(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int  # seconds


class UserOut(Record):
    id: str
    email: str
    display_name: str
    role: str
    is_active: bool
    group_ids: list[str]
    created_at: str


class UserIn(BaseModel):
    email: str = Field(min_length=3, max_length=320, pattern=r"^[^@\s]+@[^@\s]+$")
    display_name: str = Field(default="", max_length=200)
    role: Literal["viewer", "editor", "admin"]
    password: str = Field(max_length=200)  # at least 12 characters, checked when hashing


class UserUpdate(BaseModel):
    role: Literal["viewer", "editor", "admin"] | None = None
    is_active: bool | None = None


class GroupIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class GroupOut(Record):
    id: str
    name: str
    member_ids: list[str]


class AuditEventOut(Record):
    """One audit event (M5.4): ids, counts and flags, never text."""

    id: str
    actor_user_id: str | None
    action: str
    resource_type: str | None
    resource_id: str | None
    outcome: str
    request_id: str | None
    details: dict
    created_at: str
