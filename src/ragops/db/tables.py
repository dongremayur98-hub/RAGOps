"""The database tables, as SQLAlchemy ORM models (blueprint §7.2, Phase 4 subset).

Ids are UUIDs stored as 36-character text, so they read the same in SQLite and PostgreSQL and
match the ids already used in file paths and chunk ids. Times are timezone-aware UTC.
Every table but tenants carries tenant_id; on PostgreSQL, Row-Level Security filters every
query by it (migration 0005, db/tenancy.py).

A document has versions. The first version's id is the document's id, so chunk ids
("{version id}:{page}:{n}") of a first version read "{document id}:{page}:{n}" as before.
documents.current_version_id points at the version retrieval uses; it is switched in the
same transaction that marks a new version ready, so results never mix two versions.
"""

from datetime import UTC, datetime

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    JSON,
    CheckConstraint,
    Computed,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# The id of the single tenant used until Phase 5 adds real tenants.
DEFAULT_TENANT_ID = "00000000-0000-4000-8000-000000000001"

VERSION_STATUSES = (
    "uploaded",
    "parsing",
    "chunking",
    "embedding",
    "indexing",
    "ready",
    "failed",
    "deleting",
)
# The vector column's size. HNSW indexes vectors of up to 2,000 dimensions; a different
# embedding size needs a new migration (and a new collection name, which encodes it).
CHUNK_VECTOR_DIMENSIONS = 768
# Roles, weakest first: a viewer reads and asks, an editor also uploads and changes the
# documents it may write, an admin also manages users, groups and sharing (M5.2).
ROLES = ("viewer", "editor", "admin")
# Who a document is shared with (M5.3): one user, one group (department), or the whole tenant.
PRINCIPAL_TYPES = ("user", "group", "tenant")
# "write" also allows reading; changing a document needs the editor role as well.
PERMISSIONS = ("read", "write")
JOB_KINDS = ("ingest", "purge")
# What a document asset is (P6): a scanned page's image, a table, or a figure or chart.
ASSET_KINDS = ("page_image", "table", "figure")
# How an audited action ended: done, refused by an authorization check, or failed (M5.4).
AUDIT_OUTCOMES = ("success", "denied", "failure")
JOB_STATUSES = ("queued", "running", "succeeded", "failed")


# The current time in UTC, timezone-aware.
def utc_now() -> datetime:
    return datetime.now(UTC)


# A stored time as ISO 8601 text in UTC. SQLite gives times back without a timezone; they
# were written in UTC, so UTC is attached.
def iso_utc(moment: datetime) -> str:
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).isoformat()


# SQL for "column IN (...)" checks; the values are our own constants.
def _one_of(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(value) for value in values)})"


class Base(DeclarativeBase):
    """The parent of every model; Base.metadata lists every table."""


class Tenant(Base):
    __tablename__ = "tenants"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    slug: Mapped[str] = mapped_column(String(64), unique=True)
    name: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class User(Base):
    """Someone who can log in (M5.2). The role is read from here on every request, never from
    the token, so a role change or a deactivation takes effect at once."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(36), ForeignKey("tenants.id"))
    email: Mapped[str] = mapped_column(String(320))  # stored lowercase
    display_name: Mapped[str] = mapped_column(String(200))
    role: Mapped[str] = mapped_column(String(20))
    # An Argon2 hash for development logins; NULL for users who sign in through OIDC later.
    password_hash: Mapped[str | None] = mapped_column(String(255))
    external_subject: Mapped[str | None] = mapped_column(String(255))  # OIDC "sub", later
    is_active: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    __table_args__ = (
        UniqueConstraint("tenant_id", "email", name="users_one_email_per_tenant"),
        CheckConstraint(_one_of("role", ROLES), name="users_role_known"),
    )


class Group(Base):
    """A department, such as HR or Legal. Documents are shared with groups (M5.3)."""

    __tablename__ = "groups"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(36), ForeignKey("tenants.id"))
    name: Mapped[str] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    __table_args__ = (UniqueConstraint("tenant_id", "name", name="groups_one_name_per_tenant"),)


class UserGroup(Base):
    """Membership: this user belongs to this group. Both are in the same tenant."""

    __tablename__ = "user_groups"

    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    group_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("groups.id", ondelete="CASCADE"), primary_key=True
    )
    tenant_id: Mapped[str] = mapped_column(String(36), ForeignKey("tenants.id"))


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(36), ForeignKey("tenants.id"))
    title: Mapped[str | None] = mapped_column(String(500))
    # The user who uploaded it (M5.3): they may read and change it. NULL for documents from
    # before logins (scripts and the old registry), which only the tenant's admins can see.
    owner_user_id: Mapped[str | None] = mapped_column(String(36))
    # The ready version retrieval uses; NULL until the first version is ready. No foreign key:
    # versions point at documents, and a cycle would complicate inserts and deletes.
    current_version_id: Mapped[str | None] = mapped_column(String(36))
    # Set by a delete: the document disappears from lists and retrieval at once, and a purge
    # job removes its chunks, files and rows.
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    __table_args__ = (Index("documents_by_tenant", "tenant_id", "created_at"),)


class DocumentAcl(Base):
    """One grant: this user, group or tenant may read (or write) this document (M5.3).

    The owner and the tenant's admins need no row. Retrieval searches only the documents the
    caller's grants (their user id, their groups, their tenant) or ownership allow.
    """

    __tablename__ = "document_acl"

    document_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True
    )
    principal_type: Mapped[str] = mapped_column(String(10), primary_key=True)
    principal_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    permission: Mapped[str] = mapped_column(String(10), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(36), ForeignKey("tenants.id"))

    __table_args__ = (
        CheckConstraint(_one_of("principal_type", PRINCIPAL_TYPES), name="acl_principal_known"),
        CheckConstraint(_one_of("permission", PERMISSIONS), name="acl_permission_known"),
        Index("acl_by_principal", "tenant_id", "principal_type", "principal_id"),
    )


class DocumentVersion(Base):
    __tablename__ = "document_versions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    document_id: Mapped[str] = mapped_column(String(36), ForeignKey("documents.id"))
    tenant_id: Mapped[str] = mapped_column(String(36), ForeignKey("tenants.id"))
    version_no: Mapped[int] = mapped_column(Integer)
    filename: Mapped[str] = mapped_column(String(500))
    sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(Integer)
    page_count: Mapped[int] = mapped_column(Integer)
    chunk_count: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(20))
    error_message: Mapped[str | None] = mapped_column(Text)
    parser_version: Mapped[str | None] = mapped_column(String(100))
    chunker_id: Mapped[str | None] = mapped_column(String(100))
    embedding_model: Mapped[str | None] = mapped_column(String(100))
    embedding_dim: Mapped[int | None] = mapped_column(Integer)
    collection_name: Mapped[str | None] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    ready_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        UniqueConstraint("document_id", "version_no", name="one_number_per_version"),
        # The same file is one document version per tenant, however often it is uploaded.
        UniqueConstraint("tenant_id", "sha256", name="one_version_per_file"),
        CheckConstraint(_one_of("status", VERSION_STATUSES), name="known_version_status"),
        Index("versions_by_status", "status"),
    )


class IngestionJob(Base):
    __tablename__ = "ingestion_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(36), ForeignKey("tenants.id"))
    document_id: Mapped[str] = mapped_column(String(36))
    document_version_id: Mapped[str | None] = mapped_column(String(36))
    kind: Mapped[str] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(20))
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer)
    locked_by: Mapped[str | None] = mapped_column(String(100))
    locked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    run_after: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    last_error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    __table_args__ = (
        CheckConstraint(_one_of("kind", JOB_KINDS), name="known_job_kind"),
        CheckConstraint(_one_of("status", JOB_STATUSES), name="known_job_status"),
        Index("jobs_to_claim", "status", "run_after"),
    )


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(36), ForeignKey("tenants.id"))
    # The user who owns it; Phase 5 makes this a real user id.
    user_id: Mapped[str] = mapped_column(String(36))
    title: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    __table_args__ = (Index("conversations_by_user", "tenant_id", "user_id", "updated_at"),)


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(String(36), ForeignKey("conversations.id"))
    tenant_id: Mapped[str] = mapped_column(String(36), ForeignKey("tenants.id"))
    role: Mapped[str] = mapped_column(String(20))
    # The question, or the answer's sentences. Conversation history is user data and is
    # only shown to its owner (Phase 5).
    content: Mapped[str] = mapped_column(Text)
    answer_found: Mapped[bool | None]
    abstain_reason: Mapped[str | None] = mapped_column(String(50))
    trace_id: Mapped[str | None] = mapped_column(String(64))
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    __table_args__ = (
        CheckConstraint("role IN ('user', 'assistant')", name="known_message_role"),
        Index("messages_by_conversation", "conversation_id", "created_at"),
    )


class AnswerFeedback(Base):
    """A user's thumbs up (1) or down (-1) on one answer (M8.2 part 2, migration 0008).

    One row per answer: rating again and the row is replaced. It holds ids and the rating only;
    free-text comments are not accepted, so no user text is stored or sent anywhere.
    """

    __tablename__ = "answer_feedback"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(36), ForeignKey("tenants.id"))
    message_id: Mapped[str] = mapped_column(String(36), ForeignKey("messages.id"), unique=True)
    user_id: Mapped[str] = mapped_column(String(36))
    rating: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    __table_args__ = (CheckConstraint("rating IN (-1, 1)", name="feedback_rating_known"),)


class PendingClarification(Base):
    """A paused agent run waiting for the user's reply (M7.3 part 2, migration 0009).

    It holds no question text: the question is in the checkpoint (which holds no document
    text either). thread_id is the key of that checkpoint; it is random and only this row's
    owner can learn it, because the checkpoint tables have no tenant_id of their own.
    """

    __tablename__ = "pending_clarifications"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(36), ForeignKey("tenants.id"))
    user_id: Mapped[str] = mapped_column(String(36))
    conversation_id: Mapped[str | None] = mapped_column(String(36))  # None: a new conversation
    document_ids: Mapped[list | None] = mapped_column(JSON)  # the documents the question named
    thread_id: Mapped[str] = mapped_column(String(36), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class MessageCitation(Base):
    __tablename__ = "message_citations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    message_id: Mapped[str] = mapped_column(String(36), ForeignKey("messages.id"))
    tenant_id: Mapped[str] = mapped_column(String(36), ForeignKey("tenants.id"))
    source_label: Mapped[str] = mapped_column(String(10))
    chunk_id: Mapped[str] = mapped_column(String(120))
    document_id: Mapped[str] = mapped_column(String(36))
    filename: Mapped[str] = mapped_column(String(500))
    page_number: Mapped[int] = mapped_column(Integer)
    title: Mapped[str | None] = mapped_column(String(500))  # added by migration 0003
    asset_id: Mapped[str | None] = mapped_column(String(36))  # added by migration 0007

    __table_args__ = (Index("citations_by_message", "message_id"),)


class ChunkRow(Base):
    """One chunk with its vector, in PostgreSQL only (migration 0002, M4.2).

    With a SQLite database the chunks live in Chroma instead. collection_name keeps the
    setups apart (model, dimensions and chunker), as Chroma's collections do, so one chunk id
    can appear once per setup. text_search is computed by PostgreSQL from the text.
    """

    __tablename__ = "chunks"

    collection_name: Mapped[str] = mapped_column(String(300), primary_key=True)
    id: Mapped[str] = mapped_column(String(120), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(36), ForeignKey("tenants.id"))
    document_id: Mapped[str] = mapped_column(String(36), ForeignKey("documents.id"))
    document_version_id: Mapped[str] = mapped_column(String(36), ForeignKey("document_versions.id"))
    filename: Mapped[str] = mapped_column(String(500))
    title: Mapped[str] = mapped_column(String(500))
    page_number: Mapped[int] = mapped_column(Integer)
    chunk_index: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    # text, ocr, table or figure, and the asset it was made from (migration 0007).
    kind: Mapped[str] = mapped_column(String(10), default="text", server_default="text")
    asset_id: Mapped[str | None] = mapped_column(String(36))
    embedding: Mapped[list[float]] = mapped_column(VECTOR(CHUNK_VECTOR_DIMENSIONS))
    text_search: Mapped[str] = mapped_column(
        TSVECTOR, Computed("to_tsvector('english', text)", persisted=True)
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    __table_args__ = (
        # Approximate nearest-neighbour search by cosine distance.
        Index(
            "chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("chunks_text_search", "text_search", postgresql_using="gin"),
        Index("chunks_by_document", "collection_name", "document_id"),
    )


class AuditEvent(Base):
    """One security-relevant action (M5.4): who did what to which resource, and how it ended.

    Insert-only: database triggers refuse UPDATE and DELETE (migration 0006), and on
    PostgreSQL the app's role is also refused those privileges (db/app_role.py). An event
    holds ids only, never document text, questions, answers or email addresses.
    """

    __tablename__ = "audit_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(36), ForeignKey("tenants.id"))
    actor_user_id: Mapped[str | None] = mapped_column(String(36))  # None: a worker or unknown
    action: Mapped[str] = mapped_column(String(50))
    resource_type: Mapped[str | None] = mapped_column(String(20))
    resource_id: Mapped[str | None] = mapped_column(String(120))
    outcome: Mapped[str] = mapped_column(String(10))
    request_id: Mapped[str | None] = mapped_column(String(64))
    details: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    __table_args__ = (
        CheckConstraint(_one_of("outcome", AUDIT_OUTCOMES), name="audit_outcome_known"),
        Index("audit_by_tenant", "tenant_id", "created_at"),
    )


class DocumentAsset(Base):
    """Something extracted from a document version besides its text (P6, migration 0007).

    The three layers stay apart: the original file (file_store), these extracted
    representations (versioned by produced_by), and the embeddings of the chunks made from
    them. A version can be re-chunked and re-embedded from its assets without asking a model
    again. Rows go with their version (ON DELETE CASCADE); images live in the version's
    folder of the file store, which a purge removes.
    """

    __tablename__ = "document_assets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(36), ForeignKey("tenants.id"))
    document_id: Mapped[str] = mapped_column(String(36))
    document_version_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("document_versions.id", ondelete="CASCADE")
    )
    kind: Mapped[str] = mapped_column(String(20))
    page_number: Mapped[int] = mapped_column(Integer)
    bbox: Mapped[list | None] = mapped_column(JSON)  # [x0, y0, x1, y1] in PDF points
    has_image: Mapped[bool] = mapped_column(default=False)
    extracted_markdown: Mapped[str | None] = mapped_column(Text)
    description: Mapped[str | None] = mapped_column(Text)
    sha256: Mapped[str | None] = mapped_column(String(64))
    produced_by: Mapped[str] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    __table_args__ = (
        CheckConstraint(_one_of("kind", ASSET_KINDS), name="asset_kind_known"),
        Index("assets_by_version", "document_version_id", "kind"),
    )
