"""The vector index: chunk vectors in Chroma, embedded in this process (ADR-0003).

This is the only module that imports chromadb. The index can always be rebuilt from the
database and the stored originals, so it is never the source of truth. It has the methods of
storage/chunk_index.py, like the pgvector index.

Authorization (M5.3): every search is limited to the scope's document ids, which the
database chose for the caller. Chroma stores no tenant: document ids are unique UUIDs, and
only the database decides which of them a caller may read.

Chroma never embeds anything here: we hand it the vectors Gemini made. Passing
embedding_function=None also stops it from downloading its default ONNX model.
"""

from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from ragops.models import Chunk, RetrievedChunk, SearchScope, version_id_of
from ragops.retrieval.keyword import keyword_search as bm25_search


# Names the collection after everything that shapes its vectors, for example
# "chunks__gemini-embedding-2__768__sentence-512-64", so vectors from different setups never mix.
def collection_name(embedding_model: str, embedding_dimensions: int, chunker_id: str) -> str:
    return f"chunks__{embedding_model}__{embedding_dimensions}__{chunker_id}"


class VectorIndex:
    """Stores, counts and deletes chunk vectors in one Chroma collection on disk."""

    # Opens (or creates) the collection in persist_dir. Telemetry is switched off: Chroma
    # sends anonymous usage data by default.
    def __init__(self, persist_dir: Path, collection_name: str):
        self.collection_name = collection_name
        persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=persist_dir, settings=ChromaSettings(anonymized_telemetry=False)
        )
        # Cosine distance, so similarity = 1 - distance. Gemini's vectors are normalized,
        # so the ranking is the same as with Chroma's default (L2).
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )

    # Writes chunks with their vectors. The same chunk id written again replaces the old
    # record, so re-indexing a document never creates duplicates. tenant_id is not stored:
    # searches filter by document ids the database chose (see the module docstring).
    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], tenant_id: str) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")

        # Chroma limits how many records one call may write.
        batch_size = self.client.get_max_batch_size()
        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            ids = []
            documents = []
            metadatas = []
            for chunk in batch_chunks:
                ids.append(chunk.id)
                documents.append(chunk.text)
                metadatas.append(
                    {
                        "document_id": chunk.document_id,
                        "filename": chunk.filename,
                        "title": chunk.title,
                        "page_number": chunk.page_number,
                        "chunk_index": chunk.chunk_index,
                        "kind": chunk.kind,
                        "asset_id": chunk.asset_id or "",  # Chroma metadata can't hold None
                    }
                )
            self.collection.upsert(
                ids=ids,
                embeddings=vectors[start : start + batch_size],
                documents=documents,
                metadatas=metadatas,
            )

    # Removes every chunk of one document. Doing nothing when there are none makes a
    # repeated or interrupted delete safe.
    def delete_document(self, document_id: str) -> None:
        self.collection.delete(where={"document_id": document_id})

    # The ids of one version's chunks: the document's chunk ids that start with the version id.
    def _version_chunk_ids(self, document_id: str, version_id: str) -> list[str]:
        found = self.collection.get(where={"document_id": document_id}, include=[])
        chunk_ids = []
        for chunk_id in found["ids"]:
            if version_id_of(chunk_id) == version_id:
                chunk_ids.append(chunk_id)
        return chunk_ids

    # Removes the chunks of one version of a document.
    def delete_version(self, document_id: str, version_id: str) -> None:
        chunk_ids = self._version_chunk_ids(document_id, version_id)
        if chunk_ids:
            self.collection.delete(ids=chunk_ids)

    # Counts the chunks in the whole collection, of one document, or of one of its versions.
    def count(self, document_id: str | None = None, version_id: str | None = None) -> int:
        if document_id is None:
            return self.collection.count()
        if version_id is not None:
            return len(self._version_chunk_ids(document_id, version_id))
        found = self.collection.get(where={"document_id": document_id}, include=[])
        return len(found["ids"])

    # Every chunk in the collection with its text and metadata (no vectors), for sampling
    # golden-set candidates. ~2,000 chunks of text fit easily in memory.
    def all_chunks(self) -> list[Chunk]:
        found = self.collection.get(include=["documents", "metadatas"])
        return self._chunks_from(found)

    # Every chunk with the vector Chroma stores for it, in the same order. For copying a
    # collection into another store without embedding anything again (see
    # storage/chroma_to_pgvector.py). Vectors come back as plain lists of floats.
    def all_chunks_with_vectors(self) -> list[tuple[Chunk, list[float]]]:
        found = self.collection.get(include=["documents", "metadatas", "embeddings"])
        chunks = self._chunks_from(found)
        pairs = []
        for chunk, vector in zip(chunks, found["embeddings"], strict=True):
            pairs.append((chunk, [float(value) for value in vector]))
        return pairs

    # Turns a Chroma get() result into Chunk objects.
    def _chunks_from(self, found) -> list[Chunk]:
        chunks = []
        for chunk_id, text, metadata in zip(
            found["ids"], found["documents"], found["metadatas"], strict=True
        ):
            chunks.append(
                Chunk(
                    id=chunk_id,
                    document_id=metadata["document_id"],
                    filename=metadata["filename"],
                    title=metadata["title"],
                    page_number=metadata["page_number"],
                    chunk_index=metadata["chunk_index"],
                    text=text,
                    kind=metadata.get("kind", "text"),  # chunks from before P6 have none
                    asset_id=metadata.get("asset_id") or None,
                )
            )
        return chunks

    # The chunks in scope with these ids (text and metadata, no vectors), in no particular
    # order. Unknown ids are skipped. Context expansion uses it to fetch neighbors.
    def get_chunks(self, chunk_ids: list[str], scope: SearchScope) -> list[Chunk]:
        if not chunk_ids or not scope.document_ids:
            return []
        found = self.collection.get(
            ids=list(chunk_ids),
            where=_in_scope(scope),
            include=["documents", "metadatas"],
        )
        return self._chunks_from(found)

    # Returns the top_k chunks in scope most similar to the query vector, most similar first.
    # chunk_ids, when given, limits the search to those chunks (hybrid search uses it to get
    # the similarity of chunks BM25 found).
    def search(
        self,
        query_vector: list[float],
        top_k: int,
        scope: SearchScope,
        chunk_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        chunk_total = self.collection.count()
        if chunk_total == 0:
            return []  # Chroma refuses to search an empty collection
        if chunk_ids is not None and not chunk_ids:
            return []  # no chunks chosen
        if not scope.document_ids:
            return []  # nothing the caller may read; Chroma rejects an empty "$in" list
        found = self.collection.query(
            query_embeddings=[query_vector],
            ids=chunk_ids,
            n_results=min(top_k, chunk_total),
            where=_in_scope(scope),
            include=["documents", "metadatas", "distances"],
        )

        # Chroma answers one list per query vector; we sent one.
        results = []
        for chunk_id, text, metadata, distance in zip(
            found["ids"][0],
            found["documents"][0],
            found["metadatas"][0],
            found["distances"][0],
            strict=True,
        ):
            results.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    document_id=metadata["document_id"],
                    filename=metadata["filename"],
                    title=metadata["title"],
                    page_number=metadata["page_number"],
                    chunk_index=metadata["chunk_index"],
                    text=text,
                    similarity=1.0 - distance,  # cosine distance = 1 - cosine similarity
                    kind=metadata.get("kind", "text"),
                    asset_id=metadata.get("asset_id") or None,
                )
            )
        return results

    # Up to top_k (chunk id, BM25 score) pairs, best first. BM25 needs every chunk's text:
    # it is built over the chunks in scope on each call, so scores never depend on chunks
    # the caller may not read.
    def keyword_search(
        self, question: str, top_k: int, scope: SearchScope
    ) -> list[tuple[str, float]]:
        if not scope.document_ids:
            return []
        found = self.collection.get(where=_in_scope(scope), include=["documents", "metadatas"])
        return bm25_search(self._chunks_from(found), question, top_k)


# A Chroma filter for the chunks of the scope's documents.
def _in_scope(scope: SearchScope) -> dict:
    return {"document_id": {"$in": sorted(scope.document_ids)}}
