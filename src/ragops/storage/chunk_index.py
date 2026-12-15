"""What every chunk store offers: Chroma (storage/vector_index.py) and pgvector
(storage/pg_vector_index.py). The service, the pipeline and the scripts depend on this, never
on one store, so settings.vector_store can switch between them.

A Protocol lists methods without implementing them; any class with these methods fits.
"""

from typing import Protocol

from ragops.models import Chunk, RetrievedChunk


class ChunkIndex(Protocol):
    """Stores chunks with their vectors, finds them by vector or by keywords, and deletes them.

    Searches (search, keyword_search, get_chunks, all_chunks) see the chunks retrieval may use.
    pgvector checks this in each query: only chunks of a document's current version, and never
    of a deleted document. Chroma can't join tables; the pipeline and the purge job keep it
    close by removing chunks of failed, replaced and deleted versions.
    shortcut: with Chroma, a deleted document stays findable until its purge job runs, and a
    new version's chunks and the old one's are both found between the new one's indexing and
    the old one's removal (moments, in one job); use pgvector where that matters.
    count sees every stored chunk.
    """

    # Names the setup the vectors belong to (model, dimensions, chunker).
    collection_name: str

    # Writes chunks with their vectors; the same chunk id written again replaces the old one.
    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None: ...

    # Removes every chunk of one document; nothing to remove is fine.
    def delete_document(self, document_id: str) -> None: ...

    # Removes the chunks of one version of a document; nothing to remove is fine.
    def delete_version(self, document_id: str, version_id: str) -> None: ...

    # Counts stored chunks: in the whole collection, of one document, or of one of its versions.
    def count(self, document_id: str | None = None, version_id: str | None = None) -> int: ...

    # Every searchable chunk, with text and metadata, no vectors.
    def all_chunks(self) -> list[Chunk]: ...

    # The searchable chunks with these ids, in no particular order; unknown ids are skipped.
    def get_chunks(self, chunk_ids: list[str]) -> list[Chunk]: ...

    # The top_k chunks most similar to the query vector, most similar first, limited to
    # document_ids or chunk_ids when given.
    def search(
        self,
        query_vector: list[float],
        top_k: int,
        document_ids: list[str] | None = None,
        chunk_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]: ...

    # Up to top_k (chunk id, score) pairs for the question's words, best first; chunks that
    # share no word with it are left out.
    def keyword_search(
        self, question: str, top_k: int, document_ids: list[str] | None = None
    ) -> list[tuple[str, float]]: ...
