"""RagService, the use-case layer, and build_service, the one place the real parts are wired.

The UI and the scripts call RagService and never the modules behind it. Its parts arrive as
constructor arguments, so tests can pass fakes (for example a FakeEmbedder for Gemini).
Use cases: ingest, ask, list_documents and delete_document.
"""

import hashlib
import logging
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from ragops.config import Settings
from ragops.generation.answer import answer_question
from ragops.ingestion.chunking import chunker_id
from ragops.ingestion.pipeline import ingest_file
from ragops.logging_setup import TraceWriter, trace_id_var
from ragops.models import Answer, Chunk, DocumentRecord, IngestionResult
from ragops.providers.gemini import GeminiProvider, build_client
from ragops.storage.document_registry import DocumentNotFoundError, DocumentRegistry
from ragops.storage.file_store import FileStore
from ragops.storage.usage_ledger import UsageLedger
from ragops.storage.vector_index import VectorIndex, collection_name

logger = logging.getLogger(__name__)

# Control characters (NUL, escape, ...) have no place in a question; tabs and newlines are
# whitespace and are collapsed instead.
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class InvalidQuestionError(ValueError):
    """The question is empty or too long. The message is shown to the user."""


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
        vector_index: VectorIndex,
        registry: DocumentRegistry,
        file_store: FileStore,
        usage_ledger: UsageLedger,
        traces: TraceWriter,
    ):
        self.settings = settings
        self.embed_documents = embed_documents
        self.embed_query = embed_query
        self.generate_json = generate_json
        self.traces = traces
        self.vector_index = vector_index
        self.registry = registry
        self.file_store = file_store
        # Scripts and the UI read today's spend from it.
        self.usage_ledger = usage_ledger

    # Ingests one uploaded file; see ingestion/pipeline.py for the stages.
    def ingest(self, path: Path, original_filename: str) -> IngestionResult:
        return ingest_file(
            path,
            original_filename,
            settings=self.settings,
            registry=self.registry,
            file_store=self.file_store,
            vector_index=self.vector_index,
            embed_documents=self.embed_documents,
        )

    # Every document, the most recent upload first.
    def list_documents(self) -> list[DocumentRecord]:
        return self.registry.list_documents()

    # Deletes a document completely: chunks, stored file, then the registry row. It is marked
    # "deleting" first, so it can't be half-deleted silently; every step is safe to repeat.
    def delete_document(self, document_id: str) -> None:
        if self.registry.get(document_id) is None:
            raise DocumentNotFoundError(f"no document with id {document_id}")
        self.registry.update_status(document_id, "deleting")
        self.vector_index.delete_document(document_id)
        self.file_store.delete(document_id)
        remaining = self.vector_index.count(document_id)
        if remaining != 0:  # keep the row (still "deleting"), so the delete can be repeated
            raise RuntimeError(f"{remaining} chunks of document {document_id} remain")
        self.registry.delete(document_id)

    # Answers a question from the indexed documents (or only those in document_ids), with
    # page citations, or abstains. One trace record is written per question.
    def ask(self, question: str, document_ids: list[str] | None = None) -> Answer:
        question = self._clean_question(question)
        trace_id = uuid.uuid4().hex
        token = trace_id_var.set(trace_id)
        try:
            stage_seconds = {}
            started = time.perf_counter()
            query_vector = self.embed_query(question)
            stage_seconds["embed_query"] = time.perf_counter() - started

            started = time.perf_counter()
            retrieved = self.vector_index.search(
                query_vector, self.settings.retrieval_top_k, document_ids
            )
            stage_seconds["search"] = time.perf_counter() - started

            started = time.perf_counter()
            answer = answer_question(question, retrieved, self.settings, self.generate_json)
            stage_seconds["answer"] = time.perf_counter() - started

            answer = _with_trace_id(answer, trace_id)
            self.traces.write(
                _trace_record(
                    trace_id,
                    question,
                    document_ids,
                    retrieved,
                    answer,
                    stage_seconds,
                    self.settings,
                )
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
            return answer
        finally:
            trace_id_var.reset(token)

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


# Returns a copy of the answer carrying its trace id (Answer is frozen).
def _with_trace_id(answer: Answer, trace_id: str) -> Answer:
    return replace(answer, trace_id=trace_id)


# The trace record of one question: ids, scores, timings, tokens and cost. It never holds
# the question or document text: the question is kept only as a hash and a length.
def _trace_record(trace_id, question, document_ids, retrieved, answer, stage_seconds, settings):
    retrieved_entries = []
    for chunk in retrieved:
        retrieved_entries.append(
            {"chunk_id": chunk.chunk_id, "similarity": round(chunk.similarity, 4)}
        )
    return {
        "trace_id": trace_id,
        "time": datetime.now(UTC).isoformat(),
        "question_sha256": hashlib.sha256(question.encode()).hexdigest(),
        "question_length": len(question),
        "document_filter": document_ids,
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
    }


# Creates the real parts, each with its own file or folder under settings.data_dir.
def build_service(settings: Settings) -> RagService:
    data_dir = settings.data_dir
    usage_ledger = UsageLedger(data_dir / "usage.sqlite3")
    provider = GeminiProvider(build_client(settings), settings, usage_ledger)
    name = collection_name(
        settings.embedding_model,
        settings.embedding_dimensions,
        chunker_id(settings.chunk_size_tokens, settings.chunk_overlap_tokens),
    )
    return RagService(
        settings=settings,
        embed_documents=provider.embed_documents,
        embed_query=provider.embed_query,
        generate_json=provider.generate_json,
        vector_index=VectorIndex(data_dir / "chroma", name),
        registry=DocumentRegistry(data_dir / "registry.sqlite3"),
        file_store=FileStore(data_dir / "files"),
        usage_ledger=usage_ledger,
        traces=TraceWriter(data_dir / "traces"),
    )
