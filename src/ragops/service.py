"""RagService, the use-case layer, and build_service, the one place the real parts are wired.

The UI and the scripts call RagService and never the modules behind it. Its parts arrive as
constructor arguments, so tests can pass fakes (for example a FakeEmbedder for Gemini).
Use cases: ingest, ask (and retrieve, its search step; ask_with_details for evaluation),
list_documents and delete_document.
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
from ragops.ingestion.pipeline import ingest_file, settings_chunker_id
from ragops.logging_setup import TraceWriter, trace_id_var
from ragops.models import Answer, Chunk, DocumentRecord, IngestionResult, RetrievedChunk
from ragops.providers.gemini import GeminiProvider, build_client
from ragops.retrieval.fusion import reciprocal_rank_fusion, relative_score_fusion
from ragops.retrieval.keyword import keyword_search
from ragops.retrieval.rerank import CohereReranker, RerankError
from ragops.storage.document_registry import DocumentNotFoundError, DocumentRegistry
from ragops.storage.embedding_cache import EmbeddingCache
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
        rerank: Callable[[str, list[str], int], list[tuple[int, float]]] | None = None,
    ):
        self.settings = settings
        self.embed_documents = embed_documents
        self.embed_query = embed_query
        self.generate_json = generate_json
        # Orders candidate texts for a question (retrieval/rerank.py), or None: no reranking.
        self.rerank = rerank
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
        answer, _retrieved, _stage_seconds = self.ask_with_details(question, document_ids)
        return answer

    # ask, plus what evaluation needs: every retrieved chunk (the answer's sources are only
    # those sent to the model) and the seconds each stage took. One query embedding.
    def ask_with_details(
        self, question: str, document_ids: list[str] | None = None
    ) -> tuple[Answer, list[RetrievedChunk], dict[str, float]]:
        question = self._clean_question(question)
        trace_id = uuid.uuid4().hex
        token = trace_id_var.set(trace_id)
        try:
            retrieved, stage_seconds = self.retrieve(question, document_ids)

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
            return answer, retrieved, stage_seconds
        finally:
            trace_id_var.reset(token)

    # Finds the best retrieval_top_k chunks for a question with the configured strategy, best
    # first, and returns how long each stage took. Every chunk carries its cosine similarity
    # to the question, whatever the strategy, so the abstention gate and the score shown to
    # users keep one meaning. That is why bm25 also embeds the question. With a reranker,
    # rerank_candidates chunks are found first and the reranker picks the best of them.
    def retrieve(
        self, question: str, document_ids: list[str] | None = None
    ) -> tuple[list[RetrievedChunk], dict[str, float]]:
        settings = self.settings
        strategy = settings.retrieval_strategy
        reranking = self.rerank is not None
        keep = settings.rerank_candidates if reranking else settings.retrieval_top_k
        stage_seconds = {}
        started = time.perf_counter()
        query_vector = self.embed_query(question)
        stage_seconds["embed_query"] = time.perf_counter() - started

        if strategy == "vector":
            started = time.perf_counter()
            retrieved = self.vector_index.search(query_vector, keep, document_ids)
            stage_seconds["vector_search"] = time.perf_counter() - started
        else:
            ranked = self._fused_ranking(question, query_vector, document_ids, stage_seconds)
            retrieved = self._lookup(query_vector, ranked[:keep], stage_seconds)

        if reranking:
            retrieved = self._reranked(question, retrieved, stage_seconds)
        return retrieved[: settings.retrieval_top_k], stage_seconds

    # The chunk ids of a keyword or hybrid search, best first, with their scores.
    def _fused_ranking(self, question, query_vector, document_ids, stage_seconds):
        settings = self.settings
        started = time.perf_counter()
        allowed_chunks = []
        for chunk in self.vector_index.all_chunks():
            if document_ids is None or chunk.document_id in document_ids:
                allowed_chunks.append(chunk)
        keyword_scored = keyword_search(allowed_chunks, question, settings.fusion_candidates)
        stage_seconds["keyword_search"] = time.perf_counter() - started
        if settings.retrieval_strategy == "bm25":
            return keyword_scored

        started = time.perf_counter()
        vector_found = self.vector_index.search(
            query_vector, settings.fusion_candidates, document_ids
        )
        stage_seconds["vector_search"] = time.perf_counter() - started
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
    def _lookup(self, query_vector, ranked, stage_seconds) -> list[RetrievedChunk]:
        started = time.perf_counter()
        top_ids = [chunk_id for chunk_id, _score in ranked]
        found_by_id = {}
        for chunk in self.vector_index.search(query_vector, len(top_ids), chunk_ids=top_ids):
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
        "retrieval_strategy": settings.retrieval_strategy,
        "reranker": settings.reranker,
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
    embedding_cache = EmbeddingCache(data_dir / "embedding_cache.sqlite3")
    provider = GeminiProvider(build_client(settings), settings, usage_ledger, embedding_cache)
    name = collection_name(
        settings.embedding_model,
        settings.embedding_dimensions,
        settings_chunker_id(settings),
    )
    rerank = None
    if settings.reranker == "cohere":
        rerank = CohereReranker(
            settings.cohere_api_key.get_secret_value(),
            settings.rerank_model,
            settings.rerank_timeout_seconds,
        ).rerank
    return RagService(
        settings=settings,
        rerank=rerank,
        embed_documents=provider.embed_documents,
        embed_query=provider.embed_query,
        generate_json=provider.generate_json,
        vector_index=VectorIndex(data_dir / "chroma", name),
        registry=DocumentRegistry(data_dir / "registry.sqlite3"),
        file_store=FileStore(data_dir / "files"),
        usage_ledger=usage_ledger,
        traces=TraceWriter(data_dir / "traces"),
    )
