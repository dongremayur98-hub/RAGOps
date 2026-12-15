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
from ragops.db.documents import DocumentNotFoundError, DocumentRepository, import_old_registry
from ragops.db.engine import create_db_engine, prepare_database, resolve_database_url
from ragops.generation.answer import answer_question
from ragops.ingestion.pipeline import ingest_file, settings_chunker_id
from ragops.logging_setup import TraceWriter, trace_id_var
from ragops.models import Answer, Chunk, DocumentRecord, IngestionResult, RetrievedChunk
from ragops.providers.gemini import GeminiProvider, build_client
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
        vector_index: ChunkIndex,
        registry: DocumentRepository,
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
    # history holds the chat's earlier questions, oldest first; a follow-up is rewritten into
    # a standalone question before retrieval (follow_up_rewriting).
    def ask(
        self,
        question: str,
        document_ids: list[str] | None = None,
        history: list[str] | None = None,
    ) -> Answer:
        answer, _retrieved, _stage_seconds = self.ask_with_details(question, document_ids, history)
        return answer

    # ask, plus what evaluation needs: every retrieved chunk (the answer's sources are only
    # those sent to the model) and the seconds each stage took. One query embedding.
    def ask_with_details(
        self,
        question: str,
        document_ids: list[str] | None = None,
        history: list[str] | None = None,
    ) -> tuple[Answer, list[RetrievedChunk], dict[str, float]]:
        question = self._clean_question(question)
        trace_id = uuid.uuid4().hex
        token = trace_id_var.set(trace_id)
        try:
            stage_seconds = {}
            asked = question
            if history:
                question = self._standalone(question, history, stage_seconds)
            retrieved, retrieve_seconds = self.retrieve(question, document_ids)
            stage_seconds.update(retrieve_seconds)

            context = retrieved
            if self.settings.context_expansion == "neighbors":
                started = time.perf_counter()
                context = expand_with_neighbors(retrieved, self.vector_index.get_chunks)
                stage_seconds["expand_context"] = time.perf_counter() - started

            started = time.perf_counter()
            answer = answer_question(question, context, self.settings, self.generate_json)
            stage_seconds["answer"] = time.perf_counter() - started

            answer = _with_trace_id(answer, trace_id)
            self.traces.write(
                _trace_record(
                    trace_id,
                    question,
                    question != asked,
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
    # history (earlier questions) makes a follow-up standalone first; query_transform may
    # search a rewritten query or several phrasings (fused with RRF).
    def retrieve(
        self,
        question: str,
        document_ids: list[str] | None = None,
        history: list[str] | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, float]]:
        settings = self.settings
        reranking = self.rerank is not None
        keep = settings.rerank_candidates if reranking else settings.retrieval_top_k
        stage_seconds = {}
        if history:
            question = self._standalone(question, history, stage_seconds)
        started = time.perf_counter()
        query_vector = self.embed_query(question)
        _add_seconds(stage_seconds, "embed_query", started)

        searches = self._searches(question, query_vector, stage_seconds)
        only_the_question = len(searches) == 1 and searches[0][0] == question
        if settings.retrieval_strategy == "vector" and only_the_question:
            started = time.perf_counter()
            retrieved = self.vector_index.search(query_vector, keep, document_ids)
            _add_seconds(stage_seconds, "vector_search", started)
        else:
            rankings = []
            for text, vector in searches:
                rankings.append(self._ranking(text, vector, document_ids, keep, stage_seconds))
            if len(rankings) == 1:
                ranked = rankings[0]
            else:
                id_lists = [[chunk_id for chunk_id, _score in ranking] for ranking in rankings]
                ranked = reciprocal_rank_fusion(id_lists, settings.rrf_k)
            retrieved = self._lookup(query_vector, ranked[:keep], stage_seconds)

        if reranking:
            retrieved = self._reranked(question, retrieved, stage_seconds)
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
    def _ranking(self, text, vector, document_ids, keep, stage_seconds):
        if self.settings.retrieval_strategy == "vector":
            started = time.perf_counter()
            found = self.vector_index.search(vector, keep, document_ids)
            _add_seconds(stage_seconds, "vector_search", started)
            return [(chunk.chunk_id, chunk.similarity) for chunk in found]
        return self._fused_ranking(text, vector, document_ids, stage_seconds)

    # The chunk ids of a keyword or hybrid search, best first, with their scores.
    def _fused_ranking(self, question, query_vector, document_ids, stage_seconds):
        settings = self.settings
        started = time.perf_counter()
        keyword_scored = self.vector_index.keyword_search(
            question, settings.fusion_candidates, document_ids
        )
        _add_seconds(stage_seconds, "keyword_search", started)
        if settings.retrieval_strategy == "bm25":
            return keyword_scored

        started = time.perf_counter()
        vector_found = self.vector_index.search(
            query_vector, settings.fusion_candidates, document_ids
        )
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


# Adds the seconds since started to a stage, so a stage run several times (multi-query)
# reports its total.
def _add_seconds(stage_seconds: dict[str, float], stage: str, started: float) -> None:
    stage_seconds[stage] = stage_seconds.get(stage, 0.0) + time.perf_counter() - started


# Returns a copy of the answer carrying its trace id (Answer is frozen).
def _with_trace_id(answer: Answer, trace_id: str) -> Answer:
    return replace(answer, trace_id=trace_id)


# The trace record of one question: ids, scores, timings, tokens and cost. It never holds
# the question or document text: the question is kept only as a hash and a length.
def _trace_record(
    trace_id, question, question_rewritten, document_ids, retrieved, answer, stage_seconds, settings
):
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
        "question_rewritten": question_rewritten,
        "retrieval_strategy": settings.retrieval_strategy,
        "reranker": settings.reranker,
        "query_transform": settings.query_transform,
        "query_prompt_version": QUERY_TRANSFORM_PROMPT_VERSION,
        "context_expansion": settings.context_expansion,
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
    data_dir.mkdir(parents=True, exist_ok=True)
    engine = create_db_engine(resolve_database_url(settings.database_url, data_dir))
    prepare_database(engine)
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
    return RagService(
        settings=settings,
        rerank=rerank,
        embed_documents=provider.embed_documents,
        embed_query=provider.embed_query,
        generate_json=provider.generate_json,
        vector_index=vector_index,
        registry=DocumentRepository(engine),
        file_store=FileStore(data_dir / "files"),
        usage_ledger=usage_ledger,
        traces=TraceWriter(data_dir / "traces"),
    )
