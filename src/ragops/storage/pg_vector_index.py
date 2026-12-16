"""The chunk index in PostgreSQL: pgvector for similarity, full-text search for keywords (M4.2).

It offers the same methods as the Chroma index (storage/chunk_index.py), on the chunks table
(ragops.db.tables.ChunkRow). Every search joins the documents table, so only chunks of a
document's current version are found, and none of a deleted document. Every search also
takes a SearchScope (M5.3): only the scope's tenant and documents are searched, and on
PostgreSQL Row-Level Security limits the rows to the transaction's tenant underneath.

Keyword search is PostgreSQL's, not BM25: to_tsvector('english') stems words and drops
stopwords, ts_rank scores a match by how often the words occur, divided by 1 + log(length).
The question's words are joined with OR, so a chunk needs only some of them, as with BM25.
Its ranking differs from BM25's; eval/configs/pgvector-keyword.toml measures by how much.
"""

import re

from sqlalchemy import Engine, bindparam, delete, func, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from ragops.db.tables import (
    CHUNK_VECTOR_DIMENSIONS,
    ChunkRow,
    Document,
    utc_now,
)
from ragops.models import Chunk, RetrievedChunk, SearchScope, version_id_of

UPSERT_BATCH_SIZE = 500

# Letters and digits only. The words are joined into a tsquery, whose own operators
# (& | ! ( ) : *) must never come from the question.
_WORD = re.compile(r"[^\W_]+")


# "Form W-4 deductions?" -> "form | w | 4 | deductions" for to_tsquery, or None if no words.
def or_query(question: str) -> str | None:
    words = _WORD.findall(question.lower())
    if not words:
        return None
    return " | ".join(words)


class PgVectorIndex:
    """Stores, searches, counts and deletes chunks of one collection in PostgreSQL."""

    # engine: a PostgreSQL engine whose schema is at the newest migration.
    def __init__(self, engine: Engine, collection_name: str, dimensions: int):
        if engine.dialect.name != "postgresql":
            raise ValueError("the pgvector index needs a PostgreSQL database")
        if dimensions != CHUNK_VECTOR_DIMENSIONS:
            raise ValueError(
                f"the chunks table stores {CHUNK_VECTOR_DIMENSIONS}-dimension vectors, not"
                f" {dimensions}; another size needs a new migration"
            )
        self.engine = engine
        self.collection_name = collection_name

    # Writes chunks of one tenant's documents with their vectors; the same id in this
    # collection replaces the old row.
    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], tenant_id: str) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        rows = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            rows.append(
                {
                    "collection_name": self.collection_name,
                    "id": chunk.id,
                    "tenant_id": tenant_id,
                    "document_id": chunk.document_id,
                    "document_version_id": version_id_of(chunk.id),
                    "filename": chunk.filename,
                    "title": chunk.title,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                    "kind": chunk.kind,
                    "asset_id": chunk.asset_id,
                    "embedding": vector,
                    "created_at": utc_now(),
                }
            )
        with Session(self.engine) as session, session.begin():
            for start in range(0, len(rows), UPSERT_BATCH_SIZE):
                statement = insert(ChunkRow).values(rows[start : start + UPSERT_BATCH_SIZE])
                replaced = {}
                for column in (
                    "filename",
                    "title",
                    "page_number",
                    "chunk_index",
                    "text",
                    "kind",
                    "asset_id",
                ):
                    replaced[column] = statement.excluded[column]
                replaced["embedding"] = statement.excluded.embedding
                session.execute(
                    statement.on_conflict_do_update(
                        index_elements=["collection_name", "id"], set_=replaced
                    )
                )

    # Removes every chunk of one document from this collection.
    def delete_document(self, document_id: str) -> None:
        with Session(self.engine) as session, session.begin():
            session.execute(
                delete(ChunkRow).where(
                    ChunkRow.collection_name == self.collection_name,
                    ChunkRow.document_id == document_id,
                )
            )

    # Removes the chunks of one version of a document from this collection.
    def delete_version(self, document_id: str, version_id: str) -> None:
        with Session(self.engine) as session, session.begin():
            session.execute(
                delete(ChunkRow).where(
                    ChunkRow.collection_name == self.collection_name,
                    ChunkRow.document_id == document_id,
                    ChunkRow.document_version_id == version_id,
                )
            )

    # Counts every stored chunk of the collection, of one document, or of one of its versions.
    def count(self, document_id: str | None = None, version_id: str | None = None) -> int:
        query = select(func.count()).where(ChunkRow.collection_name == self.collection_name)
        if document_id is not None:
            query = query.where(ChunkRow.document_id == document_id)
        if version_id is not None:
            query = query.where(ChunkRow.document_version_id == version_id)
        with Session(self.engine) as session:
            return session.scalar(query)

    # A query over the chunks retrieval may use: this collection, the documents' current
    # versions, no deleted document; with a scope, only its tenant and documents.
    def _searchable(self, scope: SearchScope | None, *columns):
        query = (
            select(*columns)
            .join(
                Document,
                (Document.id == ChunkRow.document_id)
                & (Document.current_version_id == ChunkRow.document_version_id),
            )
            .where(
                ChunkRow.collection_name == self.collection_name,
                Document.deleted_at.is_(None),
            )
        )
        if scope is not None:
            query = query.where(
                ChunkRow.tenant_id == scope.tenant_id,
                Document.tenant_id == scope.tenant_id,
                ChunkRow.document_id.in_(sorted(scope.document_ids)),
            )
        return query

    # Every searchable chunk of the collection, in id order (operator tools only).
    def all_chunks(self) -> list[Chunk]:
        with Session(self.engine) as session:
            rows = session.scalars(self._searchable(None, ChunkRow).order_by(ChunkRow.id)).all()
            return [_chunk(row) for row in rows]

    # The searchable chunks in scope with these ids; unknown ids are skipped.
    def get_chunks(self, chunk_ids: list[str], scope: SearchScope) -> list[Chunk]:
        if not chunk_ids or not scope.document_ids:
            return []
        with Session(self.engine) as session:
            rows = session.scalars(
                self._searchable(scope, ChunkRow).where(ChunkRow.id.in_(list(chunk_ids)))
            ).all()
            return [_chunk(row) for row in rows]

    # The top_k chunks in scope nearest the query vector by cosine distance, nearest first.
    def search(
        self,
        query_vector: list[float],
        top_k: int,
        scope: SearchScope,
        chunk_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        if not scope.document_ids:
            return []
        if chunk_ids is not None and not chunk_ids:
            return []
        distance = ChunkRow.embedding.cosine_distance(query_vector).label("distance")
        query = self._searchable(scope, ChunkRow, distance)
        if chunk_ids is not None:
            query = query.where(ChunkRow.id.in_(list(chunk_ids)))
        query = query.order_by(distance, ChunkRow.id).limit(top_k)
        results = []
        # The results are read inside the transaction: its commit expires the loaded rows.
        with Session(self.engine) as session, session.begin():
            # Filters can leave an index scan short of top_k; iterative scans keep reading the
            # HNSW graph until there are enough, in exact distance order (pgvector 0.8+).
            session.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
            for row in session.execute(query).all():
                chunk = row.ChunkRow
                results.append(
                    RetrievedChunk(
                        chunk_id=chunk.id,
                        document_id=chunk.document_id,
                        filename=chunk.filename,
                        title=chunk.title,
                        page_number=chunk.page_number,
                        chunk_index=chunk.chunk_index,
                        text=chunk.text,
                        similarity=1.0 - float(row.distance),  # cosine distance = 1 - similarity
                        kind=chunk.kind,
                        asset_id=chunk.asset_id,
                    )
                )
        return results

    # Up to top_k (chunk id, ts_rank score) pairs, best first, for chunks that contain any of
    # the question's words (after stemming and dropping stopwords).
    def keyword_search(
        self, question: str, top_k: int, scope: SearchScope
    ) -> list[tuple[str, float]]:
        if not scope.document_ids:
            return []
        words = or_query(question)
        if words is None:
            return []
        tsquery = func.to_tsquery("english", bindparam("words", words))
        # Normalization 1 divides by 1 + log(chunk length), so long chunks don't win by size.
        score = func.ts_rank(ChunkRow.text_search, tsquery, 1).label("score")
        query = self._searchable(scope, ChunkRow.id, score).where(
            ChunkRow.text_search.bool_op("@@")(tsquery)
        )
        query = query.order_by(score.desc(), ChunkRow.id).limit(top_k)
        with Session(self.engine) as session:
            rows = session.execute(query).all()
        results = []
        for row in rows:
            if row.score > 0:
                results.append((row.id, float(row.score)))
        return results


# A ChunkRow as the package's own Chunk.
def _chunk(row: ChunkRow) -> Chunk:
    return Chunk(
        id=row.id,
        document_id=row.document_id,
        filename=row.filename,
        title=row.title,
        page_number=row.page_number,
        chunk_index=row.chunk_index,
        text=row.text,
        kind=row.kind,
        asset_id=row.asset_id,
    )
