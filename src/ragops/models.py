"""RAGOps' own data shapes, passed between modules instead of any library's objects.

Frozen dataclasses cannot be changed after they are created, so a stage that wants different
values makes a new object (dataclasses.replace) instead of quietly editing a shared one.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PageText:
    """The text of one PDF page."""

    page_number: int  # 1-based, the number a citation shows
    text: str
    # Too little text: probably a scanned image that needs OCR (handled in Phase 6).
    needs_ocr: bool = False
    # Set when this page's text could not be read; the page keeps its place with empty text.
    extraction_error: str | None = None


@dataclass(frozen=True)
class ParsedPdf:
    """Everything read from a PDF: its metadata title and one PageText per page, in order."""

    title: str | None  # None when the PDF's metadata has no title
    pages: list[PageText]


@dataclass(frozen=True)
class PageTable:
    """A table found on a PDF page (P6): its cells as text, where it is, and its caption."""

    page_number: int
    bbox: list[float]  # [x0, y0, x1, y1] in PDF points, as the page is shown
    header: list[str]  # column names; empty strings when the table has none
    rows: list[list[str]]  # the body, one list of cell texts per row, header excluded
    caption: str  # the text line just above the table (and its header), or ""


@dataclass(frozen=True)
class PageFigure:
    """A figure found on a PDF page (P6): a picture or a chart drawn as vector graphics."""

    page_number: int
    bbox: list[float]  # [x0, y0, x1, y1] in PDF points, as the page is shown
    source: str  # "image" (an embedded picture) or "drawing" (vector graphics)
    caption: str  # a caption-like line just below or above it ("Figure 2. ..."), or ""


@dataclass(frozen=True)
class Chunk:
    """A piece of one page's text, small enough to embed, with its document's metadata."""

    id: str  # "{version_id}:{page_number}:{chunk_index}", the same on every run
    document_id: str
    filename: str
    title: str
    page_number: int  # the page this text comes from; a chunk never spans two pages
    chunk_index: int  # 0-based position of this chunk within its page
    text: str
    # What the text is (P6): "text" from the page itself, "ocr" read from a scanned page's
    # image by a model (it can misread), "table" or "figure" made from an asset.
    kind: str = "text"
    asset_id: str | None = None  # the asset an ocr, table or figure chunk was made from


# The document version a chunk belongs to: chunk ids are "{version id}:{page}:{n}". A first
# version's id is its document's id, so chunks made before versions existed read the same.
def version_id_of(chunk_id: str) -> str:
    return chunk_id.rsplit(":", 2)[0]


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk found by a search, with how similar it is to the question."""

    chunk_id: str
    document_id: str
    filename: str
    title: str
    page_number: int
    chunk_index: int
    text: str
    similarity: float  # cosine similarity, 1 = same direction; shown to users as the score
    kind: str = "text"  # text, ocr, table or figure (see Chunk)
    asset_id: str | None = None


@dataclass(frozen=True)
class AnswerSentence:
    """One sentence of an answer and the ids of the sources it cites ("S1", "S2", ...)."""

    text: str
    source_ids: list[str]


@dataclass(frozen=True)
class ValidatedFile:
    """A file that passed every upload check, with the facts the document registry stores."""

    sha256: str  # fingerprint of the file's bytes; the same file uploaded twice is detected by it
    size_bytes: int
    page_count: int


@dataclass(frozen=True)
class DocumentRecord:
    """A document with one of its versions (normally the newest): what it is and how far that
    version's ingestion got."""

    id: str
    filename: str  # the name the user uploaded; shown in citations, never used as a path
    title: str | None
    sha256: str  # unique: the same file uploaded twice is one document
    size_bytes: int
    page_count: int
    chunk_count: int | None
    status: str  # uploaded, parsing, chunking, embedding, indexing, ready, failed or deleting
    error_message: str | None  # why ingestion failed; set only while status is "failed"
    # How the document was ingested, recorded when it becomes ready.
    parser_version: str | None
    chunker_id: str | None
    embedding_model: str | None
    embedding_dim: int | None
    collection_name: str | None
    created_at: str  # ISO 8601 time in UTC
    updated_at: str
    version_id: str  # the version described above; the first version's id is the document's
    version_no: int  # 1 for the first upload, then 2, 3, ... for new versions
    current_version_id: str | None  # the ready version retrieval uses; None until one is ready
    deleted_at: str | None  # set by a delete: hidden at once, purged by a job
    tenant_id: str = ""
    owner_user_id: str | None = None  # who uploaded it; None for documents from before logins


@dataclass(frozen=True)
class JobRecord:
    """One background job: ingest a document version, or purge a deleted document."""

    id: str
    kind: str  # "ingest" or "purge"
    status: str  # queued, running, succeeded or failed
    document_id: str
    document_version_id: str | None  # the version to ingest; None for a purge
    attempts: int  # how many times a worker has started it
    max_attempts: int
    last_error: str | None
    run_after: str  # ISO 8601 time in UTC; a retry waits until then
    created_at: str
    updated_at: str
    tenant_id: str = ""  # a worker runs the job inside this tenant's scope


@dataclass(frozen=True)
class SearchScope:
    """What one retrieval may search (M5.3): a tenant, and the documents of that tenant the
    caller may read, resolved from their AccessContext before the search. Every chunk index
    search takes one, so no search runs without an authorization filter."""

    tenant_id: str
    document_ids: frozenset[str]


@dataclass(frozen=True)
class AclEntry:
    """One grant on a document: a user, a group or the tenant may read or write it."""

    principal_type: str  # "user", "group" or "tenant"
    principal_id: str  # a user id, a group id, or the tenant id
    permission: str  # "read" or "write"


@dataclass(frozen=True)
class UserRecord:
    """A user as the API shows it: never the password hash."""

    id: str
    tenant_id: str
    email: str
    display_name: str
    role: str  # viewer, editor or admin
    is_active: bool
    group_ids: list[str]
    created_at: str  # ISO 8601 time in UTC


@dataclass(frozen=True)
class AssetRecord:
    """Something extracted from a document version besides its text (P6): a scanned page's
    image and transcription, a table, or a figure and its description."""

    id: str
    tenant_id: str
    document_id: str
    document_version_id: str
    kind: str  # page_image, table or figure
    page_number: int
    bbox: list[float] | None  # [x0, y0, x1, y1] in PDF points; None for a whole page
    has_image: bool  # an image of it is stored (file_store, assets/<id>.png)
    extracted_markdown: str | None  # a transcription or a Markdown table
    description: str | None  # a figure's description
    sha256: str | None  # of the image, so a repeated image is described once
    produced_by: str  # the parser or model (and version) that made it
    created_at: str


@dataclass(frozen=True)
class AuditRecord:
    """One audit event (M5.4): ids, counts and flags only, never text."""

    id: str
    tenant_id: str
    actor_user_id: str | None  # None: a worker, or a login for an unknown email
    action: str  # such as document.upload, query, login
    resource_type: str | None
    resource_id: str | None
    outcome: str  # success, denied or failure
    request_id: str | None  # the API request's X-Request-ID; None for scripts and workers
    details: dict
    created_at: str  # ISO 8601 time in UTC


@dataclass(frozen=True)
class GroupRecord:
    """A department, with the ids of its members."""

    id: str
    tenant_id: str
    name: str
    member_ids: list[str]


@dataclass(frozen=True)
class ConversationRecord:
    """One chat: its title (the first question, shortened) and when it last changed."""

    id: str
    user_id: str
    title: str
    created_at: str  # ISO 8601 time in UTC
    updated_at: str
    tenant_id: str = ""


@dataclass(frozen=True)
class MessageRecord:
    """One stored chat message: a question, or an answer with the sources it cites."""

    id: str
    role: str  # "user" or "assistant"
    content: str  # the question, or the answer's sentences each ending in its source ids
    answer_found: bool | None  # None for questions
    abstain_reason: str | None  # why there is no answer, as Answer.abstain_reason
    trace_id: str | None  # the answer's trace record
    citations: list["Citation"]
    created_at: str


@dataclass(frozen=True)
class Submission:
    """What an upload did: the document (or its new version) and the job that will ingest it."""

    record: DocumentRecord
    created: bool  # a new document or version was registered
    job: JobRecord | None  # None when there is nothing to ingest (a ready or busy file)


@dataclass(frozen=True)
class IngestionResult:
    """What ingesting one file did, for the script or UI that asked for it."""

    record: DocumentRecord  # the document's registry row after this call
    created: bool  # a new registry row was made (False for a file uploaded before)
    # This call ran the pipeline (a new file, or a retry of a failed one). False when an
    # existing record was returned unchanged, for example a file that is already ready.
    ingested: bool
    empty_pages: int  # pages with no text after cleaning; they give no chunks
    stage_seconds: dict[str, float]  # time spent in parsing, chunking, embedding, indexing


@dataclass(frozen=True)
class Citation:
    """A source an answer cites, with what a user needs to check it: file and page."""

    source_id: str  # "S1", "S2", ... as numbered in the prompt
    chunk_id: str
    document_id: str
    filename: str
    title: str
    page_number: int
    asset_id: str | None = None  # the table, figure or page image cited, if any (P6)


@dataclass(frozen=True)
class Answer:
    """The result of a question: a cited answer, or an abstention with its reason."""

    answer_found: bool
    sentences: list[AnswerSentence]  # every one cites at least one provided source
    citations: list[Citation]  # each cited source once, in order of first citation
    sources: list[RetrievedChunk]  # what the answer was based on (or what was found)
    # Why there is no answer: no_sources, low_similarity, model_found_no_answer or
    # no_cited_sentences. None when an answer was found.
    abstain_reason: str | None
    citation_problems: list[str]  # citations removed by validation; non-empty = flagged
    prompt_version: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    trace_id: str = ""  # set by RagService, to find this answer's trace record
