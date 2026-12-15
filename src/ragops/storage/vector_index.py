"""The vector index: chunk vectors in Chroma, embedded in this process (ADR-0003).

This is the only module that imports chromadb. The index can always be rebuilt from the
registry and the stored originals, so it is never the source of truth.

Chroma never embeds anything here: we hand it the vectors Gemini made. Passing
embedding_function=None also stops it from downloading its default ONNX model.
"""

from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from ragops.models import Chunk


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
    # record, so re-indexing a document never creates duplicates.
    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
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

    # Counts the chunks in the whole collection, or of one document.
    def count(self, document_id: str | None = None) -> int:
        if document_id is None:
            return self.collection.count()
        found = self.collection.get(where={"document_id": document_id}, include=[])
        return len(found["ids"])
