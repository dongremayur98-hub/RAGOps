"""Copying stored vectors from Chroma into another chunk index, with no embedding calls (M4.2)."""

import pytest

from ragops.models import Chunk
from ragops.storage.chroma_to_pgvector import copy_chroma_vectors
from ragops.storage.vector_index import VectorIndex

DOCUMENT_A = "aaaaaaaa-0000-4000-8000-000000000001"
DOCUMENT_B = "bbbbbbbb-0000-4000-8000-000000000002"


# A chunk whose id follows {document id}:{page}:{n}, the way the pipeline names them.
def make_chunk(document_id: str, page: int, number: int, **extra) -> Chunk:
    return Chunk(
        id=f"{document_id}:{page}:{number}",
        document_id=document_id,
        filename="policy.pdf",
        title="Policy",
        page_number=page,
        chunk_index=number,
        text=f"text of page {page} chunk {number}",
        **extra,
    )


# Remembers what it was asked to store, instead of writing anywhere.
class RecordingIndex:
    def __init__(self):
        self.calls = []

    def upsert(self, chunks, vectors, tenant_id):
        self.calls.append((list(chunks), [list(vector) for vector in vectors], tenant_id))


@pytest.fixture
def chroma(tmp_path):
    index = VectorIndex(tmp_path / "chroma", "chunks__test__3__sentence-512-64")
    chunks = [
        make_chunk(DOCUMENT_A, 1, 0),
        make_chunk(DOCUMENT_A, 2, 0, kind="table", asset_id="asset-1"),
        make_chunk(DOCUMENT_B, 1, 0),
    ]
    index.upsert(chunks, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], tenant_id="ignored")
    return index


def test_every_chunk_arrives_with_its_own_vector_and_metadata(chroma):
    destination = RecordingIndex()
    tenants = {DOCUMENT_A: "tenant-a", DOCUMENT_B: "tenant-b"}

    copied = copy_chroma_vectors(chroma, destination, tenants, batch_size=2)

    assert copied == 3
    arrived = {}
    for chunks, vectors, tenant_id in destination.calls:
        for chunk, vector in zip(chunks, vectors, strict=True):
            arrived[chunk.id] = (chunk, vector, tenant_id)
    assert set(arrived) == {f"{DOCUMENT_A}:1:0", f"{DOCUMENT_A}:2:0", f"{DOCUMENT_B}:1:0"}
    table_chunk, table_vector, table_tenant = arrived[f"{DOCUMENT_A}:2:0"]
    assert table_chunk.kind == "table"
    assert table_chunk.asset_id == "asset-1"
    assert table_chunk.text == "text of page 2 chunk 0"
    assert table_vector == [0.0, 1.0, 0.0]
    assert table_tenant == "tenant-a"
    assert arrived[f"{DOCUMENT_B}:1:0"][2] == "tenant-b"


def test_batches_never_mix_tenants_or_exceed_the_size(chroma):
    destination = RecordingIndex()
    tenants = {DOCUMENT_A: "tenant-a", DOCUMENT_B: "tenant-b"}

    copy_chroma_vectors(chroma, destination, tenants, batch_size=1)

    assert [len(chunks) for chunks, _vectors, _tenant in destination.calls] == [1, 1, 1]


def test_a_chunk_of_an_unknown_document_stops_the_copy_before_any_write(chroma):
    destination = RecordingIndex()

    with pytest.raises(ValueError, match=DOCUMENT_B):
        copy_chroma_vectors(chroma, destination, {DOCUMENT_A: "tenant-a"})

    assert destination.calls == []
