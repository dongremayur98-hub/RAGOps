"""RagService, the use-case layer, and build_service, the one place the real parts are wired.

The UI and the scripts call RagService and never the modules behind it. Its parts arrive as
constructor arguments, so tests can pass fakes (for example a FakeEmbedder for Gemini).
Use cases: submit (an upload, ingested by a job) and ingest (submit, then run that job at
once), ask (and retrieve, its search step; ask_with_details for evaluation), chat,
list_documents, request_delete (hide now, purge in a job) and delete_document (both at once),
sharing (get_acl, set_acl), and run_next_job for workers.

Authorization (M5.3): every use case but run_next_job takes the caller's AccessContext as its
first argument and runs inside the caller's tenant scope (Row-Level Security on PostgreSQL).
Retrieval first turns the caller into a SearchScope, the documents they may read, chosen in
SQL; every chunk index search takes that scope, and a chunk from outside it is refused
(AccessViolationError) rather than shown. Scripts act as operator_access().

Audit (M5.4): uploads, delete requests, purges, sharing changes, every question and every
refused document access are recorded in the insert-only audit log (db/audit.py), by id only.
A purge also removes the purged document's traces from stored answers.
"""

import dataclasses
import functools
import hashlib
import logging
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from langgraph.errors import GraphRecursionError

from ragops.agents.budget import AgentBudgetExceededError
from ragops.agents.checkpoint import build_checkpointer
from ragops.agents.graph import INTERRUPT_KEY, ClarificationRequested, build_agent_graph
from ragops.agents.router import is_complex
from ragops.answer_cache import AnswerCache, answer_cache_key, config_fingerprint
from ragops.auth.access import AccessContext, PermissionDeniedError
from ragops.config import Settings
from ragops.db.assets import AssetNotFoundError, AssetRepository
from ragops.db.audit import AuditLog
from ragops.db.clarifications import (
    ClarificationNotFoundError,
    ClarificationRepository,
    all_tenant_ids,
)
from ragops.db.conversations import ConversationNotFoundError, ConversationRepository
from ragops.db.documents import DocumentNotFoundError, DocumentRepository, import_old_registry
from ragops.db.engine import create_db_engine, prepare_database, resolve_database_url
from ragops.db.jobs import JobNotFoundError, JobQueue
from ragops.db.tables import DEFAULT_TENANT_ID, PERMISSIONS, PRINCIPAL_TYPES, utc_now
from ragops.db.tenancy import tenant_scope, worker_scope
from ragops.db.users import UserRepository
from ragops.generation.answer import answer_question
from ragops.ingestion.pipeline import (
    error_summary,
    ingest_version,
    register_upload,
    settings_chunker_id,
)
from ragops.injection import injection_signals
from ragops.logging_setup import TraceWriter, trace_id_var
from ragops.models import (
    AclEntry,
    Answer,
    AssetRecord,
    Chunk,
    ConversationRecord,
    DocumentRecord,
    IngestionResult,
    JobRecord,
    MessageRecord,
    RetrievedChunk,
    SearchScope,
    Submission,
)
from ragops.observability.langfuse_export import build_exporter
from ragops.providers.gemini import GeminiProvider, build_client
from ragops.redaction import redact_pii
from ragops.retrieval.context import expand_with_neighbors
from ragops.retrieval.fusion import reciprocal_rank_fusion, relative_score_fusion
from ragops.retrieval.query_transform import (
    QUERY_TRANSFORM_PROMPT_VERSION,
    alternative_queries,
    search_query,
    standalone_question,
)
from ragops.retrieval.rerank import CohereReranker, RerankError
from ragops.storage.chunk_index import ChunkIndex
from ragops.storage.embedding_cache import EmbeddingCache
from ragops.storage.file_store import FileStore
from ragops.storage.pg_vector_index import PgVectorIndex
from ragops.storage.usage_ledger import UsageLedger
from ragops.storage.vector_index import VectorIndex, collection_name

logger = logging.getLogger(__name__)

# Control characters (NUL, escape, ...) have no place in a question; tabs and newlines are
# whitespace and are collapsed instead.
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Earlier questions used to make a follow-up standalone: the last few are enough.
MAX_HISTORY_QUESTIONS = 5

# The worker name for jobs a caller runs itself (ingest, delete_document) instead of a worker.
INLINE_WORKER = "inline"

# Statuses a version is only in while a worker is ingesting it.
INTERRUPTED_STATUSES = ("parsing", "chunking", "embedding", "indexing")


# Shown instead of a stored answer that cites a document the caller can no longer read
# (deleted, or no longer shared with them).
HIDDEN_ANSWER = "This answer is hidden: it cites a document you can no longer read."


class InvalidQuestionError(ValueError):
    """The question is empty or too long. The message is shown to the user."""


class InvalidAclError(ValueError):
    """A grant names an unknown kind, permission, user or group. Shown to the user."""


class AccessViolationError(RuntimeError):
    """A search returned a chunk outside the caller's scope. That is a bug in a chunk index;
    the request fails instead of answering from it."""


# Runs a use case as its caller: the first argument must be an AccessContext (a TypeError
# otherwise, so a call that forgets it fails at once), and every database transaction inside
# belongs to the caller's tenant.
def _as_caller(method):
    @functools.wraps(method)
    def run(self, *args, **kwargs):
        access = args[0] if args else kwargs.get("access")
        if not isinstance(access, AccessContext):
            raise TypeError(f"{method.__name__} needs the caller's AccessContext first")
        with tenant_scope(access.tenant_id):
            return method(self, *args, **kwargs)

    return run


@dataclass(frozen=True)
class PauseTarget:
    """Where a paused agent run will be recorded: for whom, in which chat, over which documents."""

    access: AccessContext
    conversation_id: str | None
    document_ids: list[str] | None


@dataclass(frozen=True)
class ResumeTarget:
    """The paused run to continue, and the user's reply."""

    thread_id: str
    reply: str


class RagService:
    """Ingests, lists and deletes documents, and answers questions about them."""

    # Keyword-only arguments, so two parts can't be swapped by accident.
    def __init__(
        self,
        *,
        settings: Settings,
        embed_documents: Callable[[list[Chunk]], list[list[float]]],
        embed_query: Callable[[str], list[float]],
        generate_json: Callable,
        vector_index: ChunkIndex,
        registry: DocumentRepository,
        jobs: JobQueue,
        conversations: ConversationRepository,
        users: UserRepository,
        audit: AuditLog,
        assets: AssetRepository,
        file_store: FileStore,
        usage_ledger: UsageLedger,
        traces: TraceWriter,
        rerank: Callable[[str, list[str], int], list[tuple[int, float]]] | None = None,
        read_image_json: Callable | None = None,
        score_trace: Callable[[str, str, float], None] | None = None,
        answer_cache: AnswerCache | None = None,
        clarifications: ClarificationRepository | None = None,
        checkpointer=None,
    ):
        self.settings = settings
        # Paused agent runs and where their checkpoints are kept (M7.3 part 2); both None:
        # the agent never pauses.
        self.clarifications = clarifications
        self.checkpointer = checkpointer
        # Answers to first-turn questions asked before (M8.3); off when its size is 0.
        self.answer_cache = answer_cache or AnswerCache(
            settings.answer_cache_entries, settings.answer_cache_ttl_seconds
        )
        # Sends a score (trace id, name, value) to Langfuse, or None: nothing is sent (M8.2).
        self.score_trace = score_trace
        self.embed_documents = embed_documents
        self.embed_query = embed_query
        self.generate_json = generate_json
        # Orders candidate texts for a question (retrieval/rerank.py), or None: no reranking.
        self.rerank = rerank
        self.traces = traces
        self.vector_index = vector_index
        self.registry = registry
        self.jobs = jobs
        self.conversations = conversations
        self.users = users  # logins, roles and groups (M5.2)
        self.audit = audit  # the insert-only audit log (M5.4)
        self.assets = assets  # page images, tables and figures of document versions (P6)
        # Reads an image into JSON (P6: scanned pages, figures), or None: no vision model.
        self.read_image_json = read_image_json
        self.file_store = file_store
        # Scripts and the UI read today's spend from it.
        self.usage_ledger = usage_ledger

    # Registers an upload and queues the job that ingests it; a worker runs the job. A new
    # document is owned by the caller. document_id, when given, makes the file that
    # document's next version (the caller must be allowed to change it). A file that is
    # already ready or being ingested gets no new job. max_attempts defaults to
    # settings.job_max_attempts.
    @_as_caller
    def submit(
        self,
        access: AccessContext,
        path: Path,
        original_filename: str,
        document_id: str | None = None,
        max_attempts: int | None = None,
    ) -> Submission:
        if document_id is not None:
            self._require(access, document_id, "write")
        record, created, needs_ingest = register_upload(
            path,
            original_filename,
            owner=access,
            settings=self.settings,
            registry=self.registry,
            file_store=self.file_store,
            document_id=document_id,
        )
        shared_with_uploader = False
        if not created and self.registry.permission(access, record.id) is None:
            # The tenant already has this exact file in a document the caller may not read.
            # They hold its bytes, so letting them read it reveals nothing new.
            self.registry.grant(record.id, AclEntry("user", access.user_id, "read"))
            shared_with_uploader = True
        job = None
        if needs_ingest:
            # A version gets one ingest job at a time; a repeated upload reuses it.
            job = self.jobs.active_for_version(record.version_id)
            if job is None:
                attempts = max_attempts or self.settings.job_max_attempts
                job = self.jobs.enqueue(
                    "ingest", record.id, record.version_id, attempts, tenant_id=record.tenant_id
                )
        self._audit(
            access,
            "document.upload",
            record.id,
            details={
                "version_id": record.version_id,
                "created": created,
                "job_id": None if job is None else job.id,
                "shared_with_uploader": shared_with_uploader,
            },
        )
        return Submission(record=record, created=created, job=job)

    # Ingests one uploaded file now (scripts, the Streamlit page, tests): submits it, then runs
    # its job here instead of waiting for a worker. One attempt: a failure is raised to the
    # caller, who decides whether to upload again. See ingestion/pipeline.py for the stages.
    @_as_caller
    def ingest(
        self,
        access: AccessContext,
        path: Path,
        original_filename: str,
        document_id: str | None = None,
    ) -> IngestionResult:
        submission = self.submit(access, path, original_filename, document_id, max_attempts=1)
        record = submission.record
        claimed = None
        if submission.job is not None:
            claimed = self.jobs.claim(INLINE_WORKER, job_id=submission.job.id)
        if claimed is None:  # nothing to ingest
            return IngestionResult(
                record=record,
                created=submission.created,
                ingested=False,
                empty_pages=0,
                stage_seconds={},
            )
        empty_pages, stage_seconds = self._run_job(claimed, INLINE_WORKER)
        return IngestionResult(
            record=self.registry.get_version(record.version_id),
            created=submission.created,
            ingested=True,
            empty_pages=empty_pages,
            stage_seconds=stage_seconds,
        )

    # The documents the caller may read and that are not being deleted, newest upload first.
    @_as_caller
    def list_documents(self, access: AccessContext) -> list[DocumentRecord]:
        return self.registry.list_documents(access)

    # One document the caller may read, with its newest version; DocumentNotFoundError for
    # an unknown, deleted or unshared one (the same answer, so ids can't be probed).
    @_as_caller
    def get_document(self, access: AccessContext, document_id: str) -> DocumentRecord:
        self._require(access, document_id, "read")
        return self.registry.get(document_id)

    # The tables, figures and scanned pages of a document's ready version (its newest version
    # until one is ready), in reading order, for a document the caller may read (M6.4).
    @_as_caller
    def list_assets(self, access: AccessContext, document_id: str) -> list[AssetRecord]:
        record = self._require(access, document_id, "read")
        return self.assets.for_version(record.current_version_id or record.version_id)

    # One asset's PNG, for a caller who may read its document. A missing asset, one of
    # another tenant, an unreadable document and a missing image all look the same: not found.
    @_as_caller
    def asset_image(self, access: AccessContext, asset_id: str) -> bytes:
        asset = self.assets.get(asset_id)
        if asset is None or asset.tenant_id != access.tenant_id or not asset.has_image:
            raise AssetNotFoundError("That asset does not exist.")
        try:
            self._require(access, asset.document_id, "read")
        except DocumentNotFoundError as error:
            raise AssetNotFoundError("That asset does not exist.") from error
        path = self.file_store.asset_path(asset.document_version_id, asset.id)
        if not path.exists():
            raise AssetNotFoundError("That asset does not exist.")
        return path.read_bytes()

    # The jobs of a document the caller may read, newest first.
    @_as_caller
    def document_jobs(self, access: AccessContext, document_id: str) -> list[JobRecord]:
        self._require(access, document_id, "read")
        return self.jobs.for_document(document_id)

    # One job of the caller's tenant whose document they may read (also while it is being
    # deleted). Once a purge has removed the document, its job is shown to editors and admins,
    # who may delete documents; it holds only ids and a status.
    @_as_caller
    def get_job(self, access: AccessContext, job_id: str) -> JobRecord:
        job = self.jobs.get(job_id)
        if job is None or job.tenant_id != access.tenant_id:
            raise JobNotFoundError("That job does not exist.")
        if self.registry.get(job.document_id) is None:
            visible = access.has_role("editor")
        else:
            visible = self.registry.permission(access, job.document_id, include_deleted=True)
        if not visible:
            raise JobNotFoundError("That job does not exist.")
        return job

    # Hides a document from lists and retrieval at once and queues the job that removes its
    # chunks, files and rows. The caller must be allowed to change it.
    @_as_caller
    def request_delete(self, access: AccessContext, document_id: str) -> JobRecord:
        record = self._require(access, document_id, "write")
        self.registry.soft_delete(document_id)
        job = self.jobs.enqueue(
            "purge", document_id, None, self.settings.job_max_attempts, tenant_id=record.tenant_id
        )
        self._audit(access, "document.delete", document_id, details={"job_id": job.id})
        return job

    # Deletes a document completely now: hides it, then runs its purge job here.
    @_as_caller
    def delete_document(self, access: AccessContext, document_id: str) -> None:
        job = self.request_delete(access, document_id)
        claimed = self.jobs.claim(INLINE_WORKER, job_id=job.id)
        if claimed is not None:
            self._run_job(claimed, INLINE_WORKER)

    # The grants of a document the caller may change. The owner and admins need none.
    @_as_caller
    def get_acl(self, access: AccessContext, document_id: str) -> list[AclEntry]:
        self._require(access, document_id, "write")
        return self.registry.acl(document_id)

    # Replaces a document's grants. Each names a user or group of the caller's tenant, or the
    # tenant itself; anything else is an InvalidAclError. Takes effect on the next question.
    @_as_caller
    def set_acl(
        self, access: AccessContext, document_id: str, entries: list[AclEntry]
    ) -> list[AclEntry]:
        self._require(access, document_id, "write")
        group_ids = {group.id for group in self.users.list_groups(access.tenant_id)}
        for entry in entries:
            if entry.principal_type not in PRINCIPAL_TYPES or entry.permission not in PERMISSIONS:
                raise InvalidAclError(f"unknown grant {entry.principal_type}/{entry.permission}")
            if entry.principal_type == "tenant":
                known = entry.principal_id == access.tenant_id
            elif entry.principal_type == "group":
                known = entry.principal_id in group_ids
            else:
                known = self.users.get(access.tenant_id, entry.principal_id) is not None
            if not known:
                raise InvalidAclError(f"no {entry.principal_type} {entry.principal_id} here")
        self.registry.replace_acl(document_id, entries)
        saved = self.registry.acl(document_id)
        grants = []
        for entry in saved:
            grants.append([entry.principal_type, entry.principal_id, entry.permission])
        self._audit(access, "document.share", document_id, details={"grants": grants})
        return saved

    # The caller's conversations, the most recently active first.
    @_as_caller
    def list_conversations(self, access: AccessContext) -> list[ConversationRecord]:
        return self.conversations.list_for_user(access)

    # Records the caller's thumbs up or down on one of their own answers (rating is "up" or
    # "down"; rating again replaces it) and, when Langfuse is on, sends it as the score
    # "user_feedback" (1 or 0) on that answer's trace. A Langfuse failure is logged and
    # never loses the stored rating. An answer that is not the caller's raises AnswerNotFoundError.
    @_as_caller
    def rate_answer(self, access: AccessContext, trace_id: str, rating: str) -> None:
        value = {"up": 1, "down": -1}[rating]
        self.conversations.rate_answer(access, trace_id, value, utc_now())
        if self.score_trace is None:
            return
        try:
            self.score_trace(trace_id, "user_feedback", 1.0 if value == 1 else 0.0)
        except Exception as error:
            logger.warning(
                "feedback score failed", extra={"fields": {"error": type(error).__name__}}
            )

    # One of the caller's conversations with its messages. An answer that cites a document
    # the caller can no longer read (deleted, or no longer shared) is hidden, with its
    # citations; their questions stay.
    @_as_caller
    def conversation_detail(
        self, access: AccessContext, conversation_id: str
    ) -> tuple[ConversationRecord, list[MessageRecord]]:
        conversation = self.conversations.get(conversation_id, access)
        if conversation is None:
            raise ConversationNotFoundError("That conversation does not exist.")
        messages = self.conversations.messages(conversation_id)
        cited = set()
        for message in messages:
            for citation in message.citations:
                cited.add(citation.document_id)
        readable = self.registry.readable_document_ids(access, sorted(cited))
        shown = []
        for message in messages:
            for citation in message.citations:
                if citation.document_id not in readable:
                    message = replace(message, content=HIDDEN_ANSWER, citations=[])
                    break
            shown.append(message)
        return conversation, shown

    # The document if the caller may read it (needed "read") or change it ("write": their
    # permission and the editor role). An unknown, deleted or unshared document is
    # DocumentNotFoundError, so its existence isn't revealed; one they may only read is
    # PermissionDeniedError when they try to change it.
    # Either refusal is recorded in the audit log as denied.
    def _require(self, access: AccessContext, document_id: str, needed: str) -> DocumentRecord:
        permission = self.registry.permission(access, document_id)
        if permission is None:
            self._audit_denied(access, needed, document_id, "not_found")
            raise DocumentNotFoundError("That document does not exist.")
        if needed == "write" and (permission != "write" or not access.has_role("editor")):
            self._audit_denied(access, needed, document_id, "read_only")
            raise PermissionDeniedError("You may read this document but not change it.")
        return self.registry.get(document_id)

    # Records an action of the caller in the audit log.
    def _audit(
        self,
        access: AccessContext,
        action: str,
        resource_id: str | None = None,
        *,
        resource_type: str | None = "document",
        details: dict | None = None,
    ) -> None:
        self.audit.record(
            access.tenant_id,
            access.user_id,
            action,
            resource_type=resource_type if resource_id is not None else None,
            resource_id=resource_id,
            details=details,
        )

    # Records a refused document access ("read" or "write") in the audit log.
    def _audit_denied(self, access: AccessContext, needed: str, document_id: str, reason: str):
        self.audit.record(
            access.tenant_id,
            access.user_id,
            f"document.{needed}",
            outcome="denied",
            resource_type="document",
            resource_id=document_id,
            details={"reason": reason},
        )

    # Claims and runs the oldest due job of any tenant, for a worker, then runs it inside its
    # tenant's scope. Returns the job as claimed, or None when there was nothing to do. A
    # failed job is recorded (and retried later), not raised.
    def run_next_job(self, worker_id: str) -> JobRecord | None:
        with worker_scope():
            claimed = self.jobs.claim(worker_id)
        if claimed is None:
            return None
        with tenant_scope(claimed.tenant_id):
            try:
                self._run_job(claimed, worker_id)
            except Exception:
                pass  # _run_job logged it and recorded it on the job
        return claimed

    # Runs a claimed job and records the outcome on it. Returns (empty pages, stage seconds)
    # for an ingest job. Errors are recorded, then raised again.
    def _run_job(self, job: JobRecord, worker_id: str) -> tuple[int, dict[str, float]]:
        fields = {"job_id": job.id, "kind": job.kind, "document_id": job.document_id}
        try:
            if job.kind == "ingest":
                outcome = self._run_ingest(job)
            else:
                redacted_answers = self._purge_document(job.document_id)
                self.audit.record(
                    job.tenant_id,
                    None,
                    "document.purge",
                    resource_type="document",
                    resource_id=job.document_id,
                    details={"job_id": job.id, "redacted_answers": redacted_answers},
                )
                outcome = (0, {})
        except BaseException as error:  # BaseException: Ctrl-C still leaves the job retryable
            logger.warning("job failed", extra={"fields": {**fields, "error": repr(error)}})
            try:
                self.jobs.fail(job.id, worker_id, error_summary(error))
            except Exception as record_error:
                error.add_note(f"Recording the job's failure also failed: {record_error!r}")
            raise
        self.jobs.succeed(job.id, worker_id)
        logger.info("job succeeded", extra={"fields": fields})
        return outcome

    # Ingests the job's version, unless it is ready already (a retry after a crash) or its
    # document is being deleted; then removes the versions it replaced.
    def _run_ingest(self, job: JobRecord) -> tuple[int, dict[str, float]]:
        record = self.registry.get_version(job.document_version_id)
        if record is None or record.deleted_at is not None:
            return 0, {}  # deleted meanwhile: nothing left to do
        if record.status in INTERRUPTED_STATUSES:
            # A worker died mid-stage (its lease ran out). Recording that attempt as failed is
            # an allowed status change, and lets this attempt start again from parsing; the
            # version's leftover chunks are removed before its chunks are written again.
            self.registry.update_status(
                record.version_id, "failed", "the worker stopped mid-ingestion; retried"
            )
        outcome = (0, {})
        if record.status != "ready":
            outcome = ingest_version(
                record.version_id,
                settings=self.settings,
                registry=self.registry,
                file_store=self.file_store,
                vector_index=self.vector_index,
                embed_documents=self.embed_documents,
                assets=self.assets,
                read_image_json=self.read_image_json,
            )
        self._remove_superseded_versions(job.document_id)
        return outcome

    # Removes every version older than the document's current one: chunks, file, then row.
    # Each step is safe to repeat.
    def _remove_superseded_versions(self, document_id: str) -> None:
        for version_id in self.registry.superseded_version_ids(document_id):
            self.registry.update_status(version_id, "deleting")
            self.vector_index.delete_version(document_id, version_id)
            self.file_store.delete(version_id)
            remaining = self.vector_index.count(document_id, version_id)
            if remaining != 0:  # keep the row ("deleting"), so the removal can be repeated
                raise RuntimeError(f"{remaining} chunks of version {version_id} remain")
            self.registry.delete_version(version_id)

    # Removes a deleted document completely: every version is marked "deleting", then the
    # chunks and stored files go, then stored answers citing it are redacted, and the rows
    # go last. Every step is safe to repeat. Returns how many stored answers cite it.
    def _purge_document(self, document_id: str) -> int:
        version_ids = self.registry.version_ids(document_id)
        for version_id in version_ids:
            self.registry.update_status(version_id, "deleting")
        self.vector_index.delete_document(document_id)
        for version_id in version_ids:
            self.file_store.delete(version_id)
        remaining = self.vector_index.count(document_id)
        if remaining != 0:  # keep the rows ("deleting"), so the purge can be repeated
            raise RuntimeError(f"{remaining} chunks of document {document_id} remain")
        redacted_answers = self.conversations.redact_citing(document_id)
        self.registry.delete(document_id)
        return redacted_answers

    # Answers a question from the indexed documents (or only those in document_ids), with
    # page citations, or abstains. One trace record is written per question.
    # history holds the chat's earlier questions, oldest first; a follow-up is rewritten into
    # a standalone question before retrieval (follow_up_rewriting).
    @_as_caller
    def ask(
        self,
        access: AccessContext,
        question: str,
        document_ids: list[str] | None = None,
        history: list[str] | None = None,
    ) -> Answer:
        answer, _retrieved, _stage_seconds = self.ask_with_details(
            access, question, document_ids, history
        )
        return answer

    # Answers a question inside one of the caller's conversations, or a new one when
    # conversation_id is None, and stores the question and answer. The conversation's earlier
    # questions are the follow-up history. Nothing is stored for a rejected question. Also
    # returns the seconds each stage took, for the "How this was answered" panel.
    @_as_caller
    def chat(
        self,
        access: AccessContext,
        question: str,
        conversation_id: str | None = None,
        document_ids: list[str] | None = None,
    ) -> tuple[ConversationRecord, Answer, dict[str, float]]:
        conversation = None
        history = []
        if conversation_id is not None:
            conversation = self.conversations.get(conversation_id, access)
            if conversation is None:
                raise ConversationNotFoundError(f"no conversation with id {conversation_id}")
            history = self.conversations.earlier_questions(conversation_id)
        asked_at = utc_now()
        self._purge_expired_pauses(access)
        answer, _retrieved, stage_seconds = self.ask_with_details(
            access,
            question,
            document_ids,
            history,
            pause=PauseTarget(access, conversation_id, document_ids),
        )
        answered_at = utc_now()
        cleaned = self._clean_question(question)
        if conversation is None:
            conversation = self.conversations.create(access, cleaned, asked_at)
        self.conversations.add_exchange(conversation, cleaned, answer, asked_at, answered_at)
        return conversation, answer, stage_seconds

    # Continues a paused agent run with the user's reply and stores the whole exchange (the
    # question as typed, the answer) in the conversation. The pause is removed whatever the
    # outcome. Raises ClarificationNotFoundError for an id that isn't this user's live pause.
    @_as_caller
    def answer_clarification(
        self, access: AccessContext, clarification_id: str, reply: str
    ) -> tuple[ConversationRecord, Answer, dict[str, float]]:
        if self.clarifications is None or self.checkpointer is None:
            raise ClarificationNotFoundError("nothing is waiting for a reply")
        self._purge_expired_pauses(access)
        record = self.clarifications.get(clarification_id, access, utc_now())
        if record is None:
            raise ClarificationNotFoundError("That question is no longer waiting for a reply.")
        reply = self._clean_question(reply)
        conversation = None
        if record.conversation_id is not None:
            conversation = self.conversations.get(record.conversation_id, access)
            if conversation is None:
                raise ConversationNotFoundError("That conversation does not exist.")
        config = {"configurable": {"thread_id": record.thread_id}}
        saved = self.checkpointer.get_tuple(config)
        if saved is None:
            self.clarifications.remove(clarification_id, access)
            raise ClarificationNotFoundError("That question is no longer waiting for a reply.")
        values = saved.checkpoint["channel_values"]
        asked_at = utc_now()
        try:
            answer, _retrieved, stage_seconds = self.ask_with_details(
                access,
                values["question"],
                record.document_ids,
                None,
                resume=ResumeTarget(record.thread_id, reply),
            )
        finally:
            self.clarifications.remove(clarification_id, access)
            self.checkpointer.delete_thread(record.thread_id)
        answered_at = utc_now()
        if conversation is None:
            conversation = self.conversations.create(access, values["asked"], asked_at)
        self.conversations.add_exchange(
            conversation, values["asked"], answer, asked_at, answered_at
        )
        self._audit(
            access, "clarification.answered", clarification_id, resource_type="clarification"
        )
        return conversation, answer, stage_seconds

    # Removes this tenant's expired pauses and their checkpoints.
    def _purge_expired_pauses(self, access: AccessContext) -> None:
        if self.clarifications is None or self.checkpointer is None:
            return
        for thread_id in self.clarifications.remove_expired(access.tenant_id, utc_now()):
            self.checkpointer.delete_thread(thread_id)

    # Removes every tenant's expired pauses and checkpoints, for the worker: a tenant that
    # stops chatting would otherwise keep a paused question's text for good. Returns how many.
    def purge_all_expired_pauses(self) -> int:
        if self.clarifications is None or self.checkpointer is None:
            return 0
        removed = 0
        for tenant_id in all_tenant_ids(self.clarifications.engine):
            with tenant_scope(tenant_id):
                for thread_id in self.clarifications.remove_expired(tenant_id, utc_now()):
                    self.checkpointer.delete_thread(thread_id)
                    removed += 1
        return removed

    # ask, plus what evaluation needs: every retrieved chunk (the answer's sources are only
    # those sent to the model) and the seconds each stage took. One query embedding.
    @_as_caller
    def ask_with_details(
        self,
        access: AccessContext,
        question: str,
        document_ids: list[str] | None = None,
        history: list[str] | None = None,
        *,
        pause: PauseTarget | None = None,
        resume: ResumeTarget | None = None,
    ) -> tuple[Answer, list[RetrievedChunk], dict[str, float]]:
        question = self._clean_question(question)
        trace_id = uuid.uuid4().hex
        token = trace_id_var.set(trace_id)
        try:
            stage_seconds = {}
            asked = question
            if history:
                question = self._standalone(question, history, stage_seconds)
            versions = self.registry.readable_versions(access, document_ids)
            scope = SearchScope(tenant_id=access.tenant_id, document_ids=frozenset(versions))
            route = "single_pass"
            # An exact repeat of a first-turn question over the same readable documents is
            # answered from memory. A follow-up depends on its conversation, so it never is.
            cache_key = None
            cached = None
            if self.answer_cache.enabled and not history and resume is None:
                cache_key = answer_cache_key(
                    access.tenant_id, versions, question, config_fingerprint(self.settings)
                )
                started = time.perf_counter()
                cached = self.answer_cache.get(cache_key)
                stage_seconds["cache_lookup"] = time.perf_counter() - started
            if cached is not None:
                route = "cache"
                cached_answer, retrieved = cached
                # Nothing was spent this time, so the answer carries no tokens or cost.
                answer = replace(cached_answer, input_tokens=0, output_tokens=0, cost_usd=0.0)
                context = retrieved
            elif (
                resume is not None
                or self.settings.agent_mode == "always"
                or (self.settings.agent_mode == "auto" and is_complex(question))
            ):
                route = "agent"
                answer, retrieved = self._agent_answer(
                    scope, question, asked, stage_seconds, pause, resume
                )
                context = retrieved
            else:
                retrieved, retrieve_seconds = self._retrieve_in(scope, question)
                stage_seconds.update(retrieve_seconds)

                context = retrieved
                if self.settings.context_expansion == "neighbors":
                    started = time.perf_counter()
                    context = expand_with_neighbors(
                        retrieved,
                        lambda chunk_ids: self.vector_index.get_chunks(chunk_ids, scope),
                    )
                    stage_seconds["expand_context"] = time.perf_counter() - started

                started = time.perf_counter()
                answer = answer_question(
                    question, context, self.settings, self.generate_json, self._load_image()
                )
                stage_seconds["answer"] = time.perf_counter() - started
            if cache_key is not None and cached is None and answer.answer_found:
                self.answer_cache.put(cache_key, (answer, retrieved))
            injection = _injection_report(asked, context)

            answer = _with_trace_id(answer, trace_id)
            self.traces.write(
                _trace_record(
                    access,
                    trace_id,
                    question,
                    question != asked,
                    document_ids,
                    retrieved,
                    answer,
                    stage_seconds,
                    self.settings,
                    injection,
                    route,
                )
            )
            self._audit(
                access,
                "query",
                details=_query_details(document_ids, retrieved, answer),
            )
            logger.info(
                "question answered",
                extra={
                    "fields": {
                        "abstain_reason": answer.abstain_reason,
                        "seconds": round(sum(stage_seconds.values()), 3),
                    }
                },
            )
            return answer, retrieved, stage_seconds
        finally:
            trace_id_var.reset(token)

    # The figure loader for the answer step, when pictures are attached (M6.3).
    def _load_image(self):
        return self._figure_image if self.settings.attach_figure_images else None

    # Answers a complex question with the agent (P7). Every search runs in the caller's
    # resolved scope, so the agent can only find what the caller may read. Returns the answer,
    # carrying the whole agent's usage, and every chunk the searches returned, best first.
    def _agent_answer(
        self,
        scope: SearchScope,
        question: str,
        asked: str,
        stage_seconds: dict,
        pause: PauseTarget | None = None,
        resume: ResumeTarget | None = None,
    ) -> tuple[Answer, list[RetrievedChunk]]:
        settings = self.settings
        load_image = self._load_image()

        def search(query: str) -> list[RetrievedChunk]:
            retrieved, seconds = self._retrieve_in(scope, query)
            for stage, value in seconds.items():
                stage_seconds[stage] = stage_seconds.get(stage, 0.0) + value
            return retrieved

        def answer(text, context, generate_json):
            return answer_question(text, context, settings, generate_json, load_image)

        # Pausing needs a place to keep the run (a checkpointer) and a pause record; a resume
        # always has both. Without them the graph has no checkpointer and never asks.
        may_pause = pause is not None and settings.agent_clarification
        checkpointed = (may_pause or resume is not None) and self.checkpointer is not None
        if checkpointed and self.clarifications is None:
            checkpointed = False
        thread_id = resume.thread_id if resume else str(uuid.uuid4())
        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": settings.agent_recursion_limit,
        }
        started = time.perf_counter()
        graph = build_agent_graph(
            settings,
            search,
            self.generate_json,
            answer,
            checkpointer=self.checkpointer if checkpointed else None,
            clarification=checkpointed,
        )
        paused = False
        try:
            if resume is not None:
                state = graph.resume(resume.reply, config)
            else:
                state = graph.invoke({"question": question, "asked": asked}, config)
            if INTERRUPT_KEY in state:
                paused = True
                record = self.clarifications.create(
                    pause.access,
                    thread_id,
                    pause.conversation_id,
                    pause.document_ids,
                    utc_now(),
                    settings.clarification_ttl_minutes,
                )
                self._audit(
                    pause.access,
                    "clarification.requested",
                    record.id,
                    resource_type="clarification",
                )
                raise ClarificationRequested(record.id, state[INTERRUPT_KEY][0].value["question"])
        except GraphRecursionError as error:  # a loop the other bounds missed
            raise AgentBudgetExceededError("steps") from error
        except AgentBudgetExceededError as error:
            logger.warning("agent budget exceeded", extra={"fields": {"limit": error.limit}})
            raise
        finally:
            stage_seconds["agent"] = time.perf_counter() - started
            # A run that didn't pause leaves nothing behind (a resumed one is removed by
            # answer_clarification, which also removes its pause record).
            if checkpointed and not paused and resume is None:
                self.checkpointer.delete_thread(thread_id)
        answer_found = dataclasses.replace(
            state["answer"],
            input_tokens=state["input_tokens"],
            output_tokens=state["output_tokens"],
            cost_usd=state["cost_usd"],
        )
        retrieved = {}
        for chunks in state["found"]:
            for chunk in chunks:
                retrieved.setdefault(chunk.chunk_id, chunk)
        best_first = sorted(retrieved.values(), key=lambda chunk: chunk.similarity, reverse=True)
        logger.info(
            "agent answered",
            extra={
                "fields": {
                    "sub_questions": len(state["sub_questions"]),
                    "searches": state["tool_calls"],
                    "rewrites": state["rewrites"],
                    "llm_calls": state["llm_calls"],
                    "uncited_sub_questions": len(state["uncited"]),
                    "budget_stop": state["budget_stop"],
                }
            },
        )
        return answer_found, best_first

    # Finds the best retrieval_top_k chunks for a question with the configured strategy, best
    # first, and returns how long each stage took. Every chunk carries its cosine similarity
    # to the question, whatever the strategy, so the abstention gate and the score shown to
    # users keep one meaning. That is why bm25 also embeds the question. With a reranker,
    # rerank_candidates chunks are found first and the reranker picks the best of them.
    # history (earlier questions) makes a follow-up standalone first; query_transform may
    # search a rewritten query or several phrasings (fused with RRF). Only documents the
    # caller may read are searched, and only those in document_ids when given.
    @_as_caller
    def retrieve(
        self,
        access: AccessContext,
        question: str,
        document_ids: list[str] | None = None,
        history: list[str] | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, float]]:
        stage_seconds = {}
        if history:
            question = self._standalone(question, history, stage_seconds)
        scope = self._search_scope(access, document_ids)
        retrieved, retrieve_seconds = self._retrieve_in(scope, question)
        stage_seconds.update(retrieve_seconds)
        self._audit(access, "query", details=_query_details(document_ids, retrieved))
        return retrieved, stage_seconds

    # The search scope of one question: the caller's tenant and the ready documents they may
    # read (only those in document_ids when given), chosen in SQL before any search.
    def _search_scope(self, access: AccessContext, document_ids: list[str] | None) -> SearchScope:
        readable = self.registry.readable_document_ids(access, document_ids)
        return SearchScope(tenant_id=access.tenant_id, document_ids=readable)

    # retrieve's work inside a resolved scope; every result is checked against the scope.
    def _retrieve_in(
        self, scope: SearchScope, question: str
    ) -> tuple[list[RetrievedChunk], dict[str, float]]:
        settings = self.settings
        reranking = self.rerank is not None
        keep = settings.rerank_candidates if reranking else settings.retrieval_top_k
        stage_seconds = {}
        started = time.perf_counter()
        query_vector = self.embed_query(question)
        _add_seconds(stage_seconds, "embed_query", started)

        searches = self._searches(question, query_vector, stage_seconds)
        only_the_question = len(searches) == 1 and searches[0][0] == question
        if settings.retrieval_strategy == "vector" and only_the_question:
            started = time.perf_counter()
            retrieved = self.vector_index.search(query_vector, keep, scope)
            _add_seconds(stage_seconds, "vector_search", started)
        else:
            rankings = []
            for text, vector in searches:
                rankings.append(self._ranking(text, vector, scope, keep, stage_seconds))
            if len(rankings) == 1:
                ranked = rankings[0]
            else:
                id_lists = [[chunk_id for chunk_id, _score in ranking] for ranking in rankings]
                ranked = reciprocal_rank_fusion(id_lists, settings.rrf_k)
            retrieved = self._lookup(query_vector, ranked[:keep], scope, stage_seconds)

        if reranking:
            retrieved = self._reranked(question, retrieved, stage_seconds)
        _check_scope(retrieved, scope)
        return retrieved[: settings.retrieval_top_k], stage_seconds

    # Rewrites a follow-up into a standalone question from the last few earlier questions,
    # when follow_up_rewriting is on.
    def _standalone(self, question, history, stage_seconds) -> str:
        if not self.settings.follow_up_rewriting:
            return question
        started = time.perf_counter()
        earlier = [self._clean_question(text) for text in history[-MAX_HISTORY_QUESTIONS:]]
        rewritten = standalone_question(
            question, earlier, self.generate_json, self.settings.max_question_chars
        )
        stage_seconds["rewrite_follow_up"] = time.perf_counter() - started
        return rewritten

    # What to search, each with its query vector: the question itself, a rewritten query, or
    # the question plus other phrasings (query_transform).
    def _searches(self, question, query_vector, stage_seconds) -> list[tuple[str, list[float]]]:
        settings = self.settings
        if settings.query_transform == "none":
            return [(question, query_vector)]
        started = time.perf_counter()
        if settings.query_transform == "rewrite":
            texts = [search_query(question, self.generate_json, settings.max_question_chars)]
        else:
            texts = [question] + alternative_queries(
                question,
                settings.multi_query_count,
                self.generate_json,
                settings.max_question_chars,
            )
        stage_seconds["transform_query"] = time.perf_counter() - started
        searches = []
        for text in texts:
            if text == question:
                searches.append((text, query_vector))
                continue
            started = time.perf_counter()
            searches.append((text, self.embed_query(text)))
            _add_seconds(stage_seconds, "embed_query", started)
        return searches

    # The chunk ids one search finds with the configured strategy, best first, with scores.
    def _ranking(self, text, vector, scope, keep, stage_seconds):
        if self.settings.retrieval_strategy == "vector":
            started = time.perf_counter()
            found = self.vector_index.search(vector, keep, scope)
            _add_seconds(stage_seconds, "vector_search", started)
            return [(chunk.chunk_id, chunk.similarity) for chunk in found]
        return self._fused_ranking(text, vector, scope, stage_seconds)

    # The chunk ids of a keyword or hybrid search, best first, with their scores.
    def _fused_ranking(self, question, query_vector, scope, stage_seconds):
        settings = self.settings
        started = time.perf_counter()
        keyword_scored = self.vector_index.keyword_search(
            question, settings.fusion_candidates, scope
        )
        _add_seconds(stage_seconds, "keyword_search", started)
        if settings.retrieval_strategy == "bm25":
            return keyword_scored

        started = time.perf_counter()
        vector_found = self.vector_index.search(query_vector, settings.fusion_candidates, scope)
        _add_seconds(stage_seconds, "vector_search", started)
        vector_scored = []
        for chunk in vector_found:
            vector_scored.append((chunk.chunk_id, chunk.similarity))
        if settings.retrieval_strategy == "hybrid_rrf":
            vector_ids = [chunk_id for chunk_id, _score in vector_scored]
            keyword_ids = [chunk_id for chunk_id, _score in keyword_scored]
            return reciprocal_rank_fusion([vector_ids, keyword_ids], settings.rrf_k)
        return relative_score_fusion(vector_scored, keyword_scored, settings.fusion_alpha)

    # One more lookup gives the chosen chunks their text, metadata and cosine similarity,
    # then they are put back in the given order.
    def _lookup(self, query_vector, ranked, scope, stage_seconds) -> list[RetrievedChunk]:
        started = time.perf_counter()
        top_ids = [chunk_id for chunk_id, _score in ranked]
        found_by_id = {}
        for chunk in self.vector_index.search(query_vector, len(top_ids), scope, top_ids):
            found_by_id[chunk.chunk_id] = chunk
        retrieved = []
        for chunk_id in top_ids:
            if chunk_id in found_by_id:  # absent only if deleted in between
                retrieved.append(found_by_id[chunk_id])
        stage_seconds["similarity_lookup"] = time.perf_counter() - started
        return retrieved

    # Orders the candidates with the reranker. If it fails, the original order is kept and
    # the stage is recorded as "rerank_skipped", so traces show the degraded answer.
    def _reranked(self, question, candidates, stage_seconds) -> list[RetrievedChunk]:
        started = time.perf_counter()
        texts = [chunk.text for chunk in candidates]
        try:
            order = self.rerank(question, texts, self.settings.retrieval_top_k)
        except RerankError as error:
            stage_seconds["rerank_skipped"] = time.perf_counter() - started
            logger.warning("reranking skipped", extra={"fields": {"error": str(error)}})
            return candidates
        stage_seconds["rerank"] = time.perf_counter() - started
        return [candidates[position] for position, _score in order]

    # The picture of a figure chunk in an answer's context (attach_figure_images), or None.
    # The chunk passed the caller's access checks; its asset must belong to the same document.
    def _figure_image(self, chunk: RetrievedChunk) -> bytes | None:
        asset = self.assets.get(chunk.asset_id)
        if asset is None or not asset.has_image or asset.document_id != chunk.document_id:
            return None
        path = self.file_store.asset_path(asset.document_version_id, asset.id)
        return path.read_bytes() if path.exists() else None

    # Removes control characters and extra whitespace, then checks the length.
    def _clean_question(self, question: str) -> str:
        cleaned = " ".join(_CONTROL_CHARACTERS.sub(" ", question).split())
        if not cleaned:
            raise InvalidQuestionError("the question is empty")
        if len(cleaned) > self.settings.max_question_chars:
            raise InvalidQuestionError(
                f"the question is longer than {self.settings.max_question_chars} characters"
            )
        return cleaned


# The post-filter: every chunk a search returned must belong to a document in scope. One that
# doesn't is a bug in a chunk index; it is logged by id and the request fails.
def _check_scope(chunks: list[RetrievedChunk], scope: SearchScope) -> None:
    for chunk in chunks:
        if chunk.document_id not in scope.document_ids:
            logger.error(
                "a search returned a chunk outside the caller's scope",
                extra={"fields": {"chunk_id": chunk.chunk_id, "tenant_id": scope.tenant_id}},
            )
            raise AccessViolationError(f"chunk {chunk.chunk_id} is outside the search scope")


# Adds the seconds since started to a stage, so a stage run several times (multi-query)
# reports its total.
def _add_seconds(stage_seconds: dict[str, float], stage: str, started: float) -> None:
    stage_seconds[stage] = stage_seconds.get(stage, 0.0) + time.perf_counter() - started


# Which injection patterns the question and each chunk sent to the model match (M5.5). A
# match is logged by pattern name and chunk id, never text; it changes nothing else.
def _injection_report(question: str, context: list[RetrievedChunk]) -> dict:
    flagged_chunk_ids = []
    chunk_signals = set()
    for chunk in context:
        signals = injection_signals(chunk.text)
        if signals:
            flagged_chunk_ids.append(chunk.chunk_id)
            chunk_signals.update(signals)
    report = {
        "question": injection_signals(question),
        "chunk_signals": sorted(chunk_signals),
        "flagged_chunk_ids": flagged_chunk_ids,
    }
    if report["question"] or flagged_chunk_ids:
        logger.warning("possible prompt injection", extra={"fields": report})
    return report


# A query's audit details: the documents searched (when filtered), retrieved and, for an
# answer, cited, by id; never the question or any text.
def _query_details(
    document_ids: list[str] | None, retrieved: list[RetrievedChunk], answer: Answer | None = None
) -> dict:
    retrieved_ids = set()
    for chunk in retrieved:
        retrieved_ids.add(chunk.document_id)
    details = {
        "document_filter": None if document_ids is None else sorted(document_ids),
        "retrieved_document_ids": sorted(retrieved_ids),
    }
    if answer is not None:
        cited_ids = set()
        for citation in answer.citations:
            cited_ids.add(citation.document_id)
        details["cited_document_ids"] = sorted(cited_ids)
        details["answer_found"] = answer.answer_found
        details["trace_id"] = answer.trace_id
    return details


# Returns a copy of the answer carrying its trace id (Answer is frozen).
def _with_trace_id(answer: Answer, trace_id: str) -> Answer:
    return replace(answer, trace_id=trace_id)


# The trace record of one question: ids, scores, timings, tokens and cost. It never holds
# the question or document text: the question is kept only as a hash and a length, plus,
# when trace_masked_questions is on (debugging), with personal data masked.
def _trace_record(
    access,
    trace_id,
    question,
    question_rewritten,
    document_ids,
    retrieved,
    answer,
    stage_seconds,
    settings,
    injection,
    route="single_pass",
):
    retrieved_entries = []
    for chunk in retrieved:
        retrieved_entries.append(
            {"chunk_id": chunk.chunk_id, "similarity": round(chunk.similarity, 4)}
        )
    record = {
        "trace_id": trace_id,
        "time": datetime.now(UTC).isoformat(),
        "tenant_id": access.tenant_id,
        "user_id": access.user_id,
        "question_sha256": hashlib.sha256(question.encode()).hexdigest(),
        "question_length": len(question),
        "document_filter": document_ids,
        "question_rewritten": question_rewritten,
        "retrieval_strategy": settings.retrieval_strategy,
        "reranker": settings.reranker,
        "query_transform": settings.query_transform,
        "query_prompt_version": QUERY_TRANSFORM_PROMPT_VERSION,
        "context_expansion": settings.context_expansion,
        "route": route,  # single_pass, agent (P7) or cache (M8.3)
        "retrieved": retrieved_entries,
        "answer_found": answer.answer_found,
        "abstain_reason": answer.abstain_reason,
        "cited_chunk_ids": [citation.chunk_id for citation in answer.citations],
        "citation_problems": answer.citation_problems,
        "prompt_version": answer.prompt_version,
        "generation_model": settings.generation_model,
        "embedding_model": settings.embedding_model,
        "input_tokens": answer.input_tokens,
        "output_tokens": answer.output_tokens,
        "cost_usd": answer.cost_usd,
        "stage_seconds": {name: round(value, 4) for name, value in stage_seconds.items()},
        "injection_signals": injection,
    }
    if settings.trace_masked_questions:
        record["question_masked"] = redact_pii(question)
    return record


# Creates the real parts, each with its own file or folder under settings.data_dir.
def build_service(settings: Settings) -> RagService:
    data_dir = settings.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    database_url = resolve_database_url(settings.database_url, data_dir)
    engine = create_db_engine(database_url)
    prepare_database(engine)
    with tenant_scope(DEFAULT_TENANT_ID):  # the old registry had only the default tenant
        imported = import_old_registry(engine, data_dir / "registry.sqlite3")
    if imported:
        logger.info("imported documents from the old registry", extra={"documents": imported})
    usage_ledger = UsageLedger(data_dir / "usage.sqlite3")
    embedding_cache = EmbeddingCache(data_dir / "embedding_cache.sqlite3")
    provider = GeminiProvider(build_client(settings), settings, usage_ledger, embedding_cache)
    name = collection_name(
        settings.embedding_model,
        settings.embedding_dimensions,
        settings_chunker_id(settings),
    )
    if settings.vector_store == "pgvector":
        vector_index = PgVectorIndex(engine, name, settings.embedding_dimensions)
    else:
        vector_index = VectorIndex(data_dir / "chroma", name)
    rerank = None
    if settings.reranker == "cohere":
        rerank = CohereReranker(
            settings.cohere_api_key.get_secret_value(),
            settings.rerank_model,
            settings.rerank_timeout_seconds,
        ).rerank
    # One exporter (one Langfuse client) both sends traces and scores user feedback.
    exporter = build_exporter(settings)
    # Where paused agent runs are kept; only when the agent may pause (ADR-0028).
    checkpointer = None
    if settings.agent_clarification:
        checkpointer = build_checkpointer(settings, database_url)
    return RagService(
        clarifications=ClarificationRepository(engine),
        checkpointer=checkpointer,
        settings=settings,
        rerank=rerank,
        score_trace=None if exporter is None else exporter.score,
        embed_documents=provider.embed_documents,
        embed_query=provider.embed_query,
        generate_json=provider.generate_json,
        vector_index=vector_index,
        registry=DocumentRepository(engine),
        jobs=JobQueue(engine, settings.job_lease_seconds, settings.job_retry_seconds),
        conversations=ConversationRepository(engine),
        users=UserRepository(engine),
        audit=AuditLog(engine),
        assets=AssetRepository(engine),
        read_image_json=provider.read_image_json,
        file_store=FileStore(data_dir / "files"),
        usage_ledger=usage_ledger,
        traces=TraceWriter(data_dir / "traces", exporters=[] if exporter is None else [exporter]),
    )
