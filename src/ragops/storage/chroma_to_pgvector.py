"""Copies the vectors Chroma already holds into another chunk index (M4.2 parity runs).

Moving from Chroma to pgvector normally means re-chunking and re-embedding every document,
and anything the embedding cache has never seen costs Gemini quota. But the vectors are
already on disk in Chroma, each stored with its chunk's text and metadata. This copies them
as they are: no embedding call, and the very same vectors, so a parity run compares the
two stores' search rather than two sets of embeddings.

The destination is any ChunkIndex (in practice PgVectorIndex). Chroma stores no tenant, so
the caller says which tenant each document belongs to, taken from the database.
"""

from ragops.models import Chunk
from ragops.storage.chunk_index import ChunkIndex
from ragops.storage.vector_index import VectorIndex

DEFAULT_BATCH_SIZE = 200


# Writes every chunk and vector of the Chroma collection into destination and returns how
# many it wrote. tenant_of_document maps a document id to its tenant id; a chunk of a
# document missing from it raises ValueError before anything is written, so a copy never
# lands half-done because of a mismatch between Chroma and the database.
# Batches hold chunks of one tenant only, because upsert takes one tenant at a time.
def copy_chroma_vectors(
    source: VectorIndex,
    destination: ChunkIndex,
    tenant_of_document: dict[str, str],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    pairs_by_tenant: dict[str, list[tuple[Chunk, list[float]]]] = {}
    for chunk, vector in source.all_chunks_with_vectors():
        tenant_id = tenant_of_document.get(chunk.document_id)
        if tenant_id is None:
            raise ValueError(
                f"chunk {chunk.id}: document {chunk.document_id} is not in the database"
            )
        pairs_by_tenant.setdefault(tenant_id, []).append((chunk, vector))

    copied = 0
    for tenant_id, pairs in pairs_by_tenant.items():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            chunks = [chunk for chunk, _vector in batch]
            vectors = [vector for _chunk, vector in batch]
            destination.upsert(chunks, vectors, tenant_id=tenant_id)
            copied += len(batch)
    return copied
