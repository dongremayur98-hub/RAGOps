"""Tests for the Chroma vector index, using a real embedded Chroma in a temporary folder."""

import pytest

from ragops.db.tables import DEFAULT_TENANT_ID
from ragops.models import Chunk, SearchScope
from ragops.storage.vector_index import VectorIndex, collection_name

COLLECTION = "chunks__test-model__3__sentence-512-64"


# A search scope over these documents.
def scope(*document_ids):
    return SearchScope(DEFAULT_TENANT_ID, frozenset(document_ids))


@pytest.fixture
def index(tmp_path):
    return VectorIndex(tmp_path / "chroma", COLLECTION)


def make_chunk(document_id, chunk_index, text="Some chunk text."):
    return Chunk(
        id=f"{document_id}:1:{chunk_index}",
        document_id=document_id,
        filename=f"{document_id}.pdf",
        title=f"Title of {document_id}",
        page_number=1,
        chunk_index=chunk_index,
        text=text,
    )


# Three-value unit vectors are enough for Chroma; the real ones have 768 values.
def make_vectors(count):
    vectors = []
    for index in range(count):
        vectors.append([1.0, 0.0, 0.0] if index % 2 == 0 else [0.0, 1.0, 0.0])
    return vectors


def test_collection_name_encodes_model_dimensions_and_chunker():
    name = collection_name("gemini-embedding-2", 768, "sentence-512-64")

    assert name == "chunks__gemini-embedding-2__768__sentence-512-64"


def test_upsert_stores_text_and_metadata(index):
    chunks = [make_chunk("doc-a", 0, "First text."), make_chunk("doc-a", 1, "Second text.")]

    index.upsert(chunks, make_vectors(2), tenant_id=DEFAULT_TENANT_ID)

    assert index.count() == 2
    stored = index.collection.get(ids=["doc-a:1:1"], include=["documents", "metadatas"])
    assert stored["documents"] == ["Second text."]
    assert stored["metadatas"] == [
        {
            "document_id": "doc-a",
            "filename": "doc-a.pdf",
            "title": "Title of doc-a",
            "page_number": 1,
            "chunk_index": 1,
            "kind": "text",
            "asset_id": "",
        }
    ]


# Ids are deterministic, so writing the same chunks again replaces them instead of adding.
def test_upserting_the_same_chunks_again_keeps_the_count(index):
    chunks = [make_chunk("doc-a", 0), make_chunk("doc-a", 1)]

    index.upsert(chunks, make_vectors(2), tenant_id=DEFAULT_TENANT_ID)
    index.upsert(chunks, make_vectors(2), tenant_id=DEFAULT_TENANT_ID)

    assert index.count() == 2


def test_delete_document_removes_only_that_document(index):
    index.upsert(
        [make_chunk("doc-a", 0), make_chunk("doc-a", 1)],
        make_vectors(2),
        tenant_id=DEFAULT_TENANT_ID,
    )
    index.upsert([make_chunk("doc-b", 0)], make_vectors(1), tenant_id=DEFAULT_TENANT_ID)

    index.delete_document("doc-a")
    index.delete_document("doc-a")  # repeating a delete is safe

    assert index.count() == 1
    assert index.count("doc-a") == 0
    assert index.count("doc-b") == 1


# A missing vector would pair chunks with the wrong vectors, so nothing is written.
def test_mismatched_lengths_raise_and_write_nothing(index):
    with pytest.raises(ValueError):
        index.upsert(
            [make_chunk("doc-a", 0), make_chunk("doc-a", 1)],
            make_vectors(1),
            tenant_id=DEFAULT_TENANT_ID,
        )

    assert index.count() == 0


# Chroma limits how many records one call may write; larger documents are written in parts.
def test_large_upserts_are_split_into_batches(index, monkeypatch):
    monkeypatch.setattr(index.client, "get_max_batch_size", lambda: 2)
    chunks = []
    for chunk_index in range(5):
        chunks.append(make_chunk("doc-a", chunk_index))

    index.upsert(chunks, make_vectors(5), tenant_id=DEFAULT_TENANT_ID)

    assert index.count() == 5


# Chroma sends anonymous usage data unless told not to.
def test_telemetry_is_off(index):
    assert index.client.get_settings().anonymized_telemetry is False


def test_search_returns_nearest_first_with_similarity(index):
    index.upsert(
        [make_chunk("doc-a", 0, "Far text."), make_chunk("doc-a", 1, "Near text.")],
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
        tenant_id=DEFAULT_TENANT_ID,
    )

    results = index.search([1.0, 0.0, 0.0], 2, scope("doc-a"))

    assert [result.chunk_id for result in results] == ["doc-a:1:1", "doc-a:1:0"]
    assert results[0].similarity == pytest.approx(1.0, abs=1e-5)
    assert results[1].similarity == pytest.approx(0.0, abs=1e-5)
    assert results[0].text == "Near text."
    assert results[0].filename == "doc-a.pdf"
    assert results[0].page_number == 1


def test_search_can_be_limited_to_documents(index):
    index.upsert([make_chunk("doc-a", 0)], [[1.0, 0.0, 0.0]], tenant_id=DEFAULT_TENANT_ID)
    index.upsert([make_chunk("doc-b", 0)], [[1.0, 0.0, 0.0]], tenant_id=DEFAULT_TENANT_ID)

    results = index.search([1.0, 0.0, 0.0], 5, scope("doc-b"))

    assert [result.document_id for result in results] == ["doc-b"]


# Asking before anything is ingested must give no sources, not a Chroma error.
def test_search_of_an_empty_collection_returns_nothing(index):
    assert index.search([1.0, 0.0, 0.0], 5, scope("doc-a")) == []


# A scope with no documents (the caller may read none) searches nothing: no sources, not a
# Chroma error.
def test_search_with_an_empty_scope_returns_nothing(index):
    index.upsert([make_chunk("doc-a", 0)], [[1.0, 0.0, 0.0]], tenant_id=DEFAULT_TENANT_ID)

    assert index.search([1.0, 0.0, 0.0], 5, scope()) == []
    assert index.keyword_search("chunk", 5, scope()) == []
    assert index.get_chunks(["doc-a:1:0"], scope()) == []


# Hybrid search asks for the similarity of chunks BM25 found, by id.
def test_search_can_be_limited_to_chunk_ids(index):
    index.upsert(
        [make_chunk("doc-a", 0), make_chunk("doc-a", 1), make_chunk("doc-a", 2)],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.6, 0.8, 0.0]],
        tenant_id=DEFAULT_TENANT_ID,
    )

    results = index.search([1.0, 0.0, 0.0], 5, scope("doc-a"), ["doc-a:1:1", "doc-a:1:2"])

    assert [result.chunk_id for result in results] == ["doc-a:1:2", "doc-a:1:1"]
    assert results[0].similarity == pytest.approx(0.6, abs=1e-5)


def test_search_with_no_chunk_ids_returns_nothing(index):
    index.upsert([make_chunk("doc-a", 0)], [[1.0, 0.0, 0.0]], tenant_id=DEFAULT_TENANT_ID)

    assert index.search([1.0, 0.0, 0.0], 5, scope("doc-a"), chunk_ids=[]) == []


# Candidate drafting samples from every indexed chunk, so it needs each one's text and place.
def test_all_chunks_returns_every_chunk_with_text_and_metadata(index):
    chunks = [make_chunk("doc-a", 0, "First text."), make_chunk("doc-b", 0, "Second text.")]
    index.upsert(chunks, make_vectors(2), tenant_id=DEFAULT_TENANT_ID)

    found = index.all_chunks()

    assert sorted(found, key=lambda chunk: chunk.id) == sorted(chunks, key=lambda chunk: chunk.id)


def test_all_chunks_of_an_empty_collection_is_empty(index):
    assert index.all_chunks() == []
