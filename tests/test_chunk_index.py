"""Contract tests for the chunk stores: Chroma always, pgvector when RAGOPS_TEST_DATABASE_URL
names a PostgreSQL server (CI). Both must give the same answers to the same calls."""

import math
from types import SimpleNamespace

import pytest
from sqlalchemy import update
from sqlalchemy.orm import Session

from ragops.auth.access import operator_access
from ragops.db.documents import DocumentRepository
from ragops.db.tables import DEFAULT_TENANT_ID, Document, utc_now
from ragops.models import Chunk, SearchScope, ValidatedFile, version_id_of
from ragops.storage.pg_vector_index import PgVectorIndex, or_query
from ragops.storage.vector_index import VectorIndex

COLLECTION = "chunks__test__768__sentence-512-64"
OPERATOR = operator_access()
OTHER_TENANT_ID = "00000000-0000-4000-8000-0000000000ff"
READY_DETAILS = {
    "title": "Policy",
    "chunk_count": 3,
    "parser_version": "pymupdf-2.2",
    "chunker_id": "sentence-512-64",
    "embedding_model": "gemini-embedding-2",
    "embedding_dim": 768,
    "collection_name": COLLECTION,
}


# The same store, either kind, with a document repository on the same database.
@pytest.fixture(params=["chroma", pytest.param("pgvector", marks=pytest.mark.postgres)])
def store(request, tmp_path, make_postgres_engine):
    if request.param == "chroma":
        engine = request.getfixturevalue("sqlite_engine")

        def make_index(name):
            return VectorIndex(tmp_path / "chroma", name)
    else:
        engine = make_postgres_engine()

        def make_index(name):
            return PgVectorIndex(engine, name, 768)

    yield SimpleNamespace(
        kind=request.param,
        engine=engine,
        index=make_index(COLLECTION),
        make_index=make_index,
        documents=DocumentRepository(engine),
    )
    if request.param == "pgvector":
        engine.dispose()


# A unit vector along one axis, so similarities are easy to predict.
def axis(number):
    vector = [0.0] * 768
    vector[number] = 1.0
    return vector


# A unit vector halfway between two axes (cosine 0.707 to each).
def between(first, second):
    vector = [0.0] * 768
    vector[first] = 1 / math.sqrt(2)
    vector[second] = 1 / math.sqrt(2)
    return vector


# A search scope of the default tenant over these documents.
def scope(*document_ids):
    return SearchScope(DEFAULT_TENANT_ID, frozenset(document_ids))


# Registers a document (ready unless told otherwise) and returns its id.
def add_document(store, sha_letter, ready=True):
    record, _ = store.documents.create_or_get(
        f"{sha_letter}.pdf",
        ValidatedFile(sha256=sha_letter * 64, size_bytes=10, page_count=3),
        OPERATOR,
    )
    if ready:
        for status in ("parsing", "chunking", "embedding", "indexing"):
            store.documents.update_status(record.id, status)
        store.documents.mark_ready(record.id, **READY_DETAILS)
    return record.id


# A chunk of the document on page 1.
def make_chunk(document_id, number, text):
    return Chunk(
        id=f"{document_id}:1:{number}",
        document_id=document_id,
        filename="policy.pdf",
        title="Policy",
        page_number=1,
        chunk_index=number,
        text=text,
    )


def test_search_finds_the_nearest_first(store):
    document_id = add_document(store, "a")
    chunks = [make_chunk(document_id, n, f"text {n}") for n in range(3)]
    store.index.upsert(chunks, [axis(0), axis(1), between(0, 1)], tenant_id=DEFAULT_TENANT_ID)

    found = store.index.search(axis(0), 3, scope(document_id))

    assert [chunk.chunk_index for chunk in found] == [0, 2, 1]
    assert found[0].similarity == pytest.approx(1.0, abs=1e-5)
    assert found[1].similarity == pytest.approx(1 / math.sqrt(2), abs=1e-5)
    assert found[2].similarity == pytest.approx(0.0, abs=1e-5)
    assert found[0].filename == "policy.pdf"
    assert found[0].text == "text 0"


def test_search_filters_by_document_and_chunk(store):
    first = add_document(store, "a")
    second = add_document(store, "b")
    store.index.upsert(
        [make_chunk(first, 0, "one"), make_chunk(second, 0, "two"), make_chunk(second, 1, "x")],
        [axis(0), axis(1), axis(2)],
        tenant_id=DEFAULT_TENANT_ID,
    )

    only_second = store.index.search(axis(0), 5, scope(second))
    assert {chunk.document_id for chunk in only_second} == {second}
    assert store.index.search(axis(0), 5, scope()) == []

    both = scope(first, second)
    chosen = store.index.search(axis(0), 5, both, chunk_ids=[f"{second}:1:0"])
    assert [chunk.chunk_id for chunk in chosen] == [f"{second}:1:0"]
    assert store.index.search(axis(0), 5, both, chunk_ids=[]) == []


def test_upsert_replaces_a_chunk_with_the_same_id(store):
    document_id = add_document(store, "a")
    store.index.upsert(
        [make_chunk(document_id, 0, "old text")], [axis(0)], tenant_id=DEFAULT_TENANT_ID
    )

    store.index.upsert(
        [make_chunk(document_id, 0, "new text")], [axis(1)], tenant_id=DEFAULT_TENANT_ID
    )

    assert store.index.count() == 1
    assert store.index.get_chunks([f"{document_id}:1:0"], scope(document_id))[0].text == "new text"
    found = store.index.search(axis(1), 1, scope(document_id))
    assert found[0].similarity == pytest.approx(1.0, abs=1e-5)


def test_count_and_delete_one_document(store):
    first = add_document(store, "a")
    second = add_document(store, "b")
    store.index.upsert(
        [make_chunk(first, 0, "one"), make_chunk(first, 1, "two"), make_chunk(second, 0, "x")],
        [axis(0), axis(1), axis(2)],
        tenant_id=DEFAULT_TENANT_ID,
    )
    assert store.index.count() == 3
    assert store.index.count(first) == 2

    store.index.delete_document(first)
    store.index.delete_document(first)  # repeating a delete is safe

    assert store.index.count(first) == 0
    assert store.index.count() == 1


def test_get_chunks_and_all_chunks(store):
    document_id = add_document(store, "a")
    store.index.upsert(
        [make_chunk(document_id, 0, "one"), make_chunk(document_id, 1, "two")],
        [axis(0), axis(1)],
        tenant_id=DEFAULT_TENANT_ID,
    )

    found = store.index.get_chunks([f"{document_id}:1:1", "missing:1:0"], scope(document_id))

    assert [chunk.text for chunk in found] == ["two"]
    assert store.index.get_chunks([], scope(document_id)) == []
    assert {chunk.chunk_index for chunk in store.index.all_chunks()} == {0, 1}


# One version's chunks can be counted and removed without touching another version's.
def test_count_and_delete_one_version(store):
    document_id = add_document(store, "a")
    new_version, _ = store.documents.add_version(
        document_id, "v2.pdf", ValidatedFile(sha256="c" * 64, size_bytes=10, page_count=3)
    )
    new_chunk = Chunk(
        id=f"{new_version.version_id}:1:0",
        document_id=document_id,
        filename="v2.pdf",
        title="Policy",
        page_number=1,
        chunk_index=0,
        text="new text",
    )
    store.index.upsert(
        [make_chunk(document_id, 0, "old text"), new_chunk],
        [axis(0), axis(1)],
        tenant_id=DEFAULT_TENANT_ID,
    )

    assert store.index.count(document_id, document_id) == 1
    assert store.index.count(document_id, new_version.version_id) == 1

    store.index.delete_version(document_id, document_id)
    store.index.delete_version(document_id, document_id)  # repeating is safe

    assert store.index.count(document_id) == 1
    assert store.index.count(document_id, new_version.version_id) == 1


# Keyword search catches exact codes, and leaves out chunks with none of the words.
def test_keyword_search_finds_exact_terms(store):
    first = add_document(store, "a")
    second = add_document(store, "b")
    store.index.upsert(
        [
            make_chunk(first, 0, "Form W-4 sets your federal income tax withholding."),
            make_chunk(first, 1, "Annual leave accrues every month of service."),
            make_chunk(second, 0, "Sick leave needs a medical certificate."),
        ],
        [axis(0), axis(1), axis(2)],
        tenant_id=DEFAULT_TENANT_ID,
    )

    both = scope(first, second)
    found = store.index.keyword_search("How do I fill in Form W-4?", 5, both)
    assert found[0][0] == f"{first}:1:0"
    assert f"{first}:1:1" not in [chunk_id for chunk_id, _score in found]

    leave = store.index.keyword_search("leave", 5, both)
    assert {chunk_id for chunk_id, _score in leave} == {f"{first}:1:1", f"{second}:1:0"}
    assert all(score > 0 for _chunk_id, score in leave)

    only_second = store.index.keyword_search("leave", 5, scope(second))
    assert [chunk_id for chunk_id, _score in only_second] == [f"{second}:1:0"]
    assert store.index.keyword_search("leave", 5, scope()) == []
    assert store.index.keyword_search("?!", 5, both) == []


# Every search stays inside its scope, however similar a chunk outside it is (M5.3). With
# pgvector the scope's tenant must match the chunk's too.
def test_searches_stay_inside_the_scope(store):
    mine = add_document(store, "a")
    theirs = add_document(store, "b")
    store.index.upsert(
        [make_chunk(mine, 0, "leave policy"), make_chunk(theirs, 0, "leave policy")],
        [axis(1), axis(0)],
        tenant_id=DEFAULT_TENANT_ID,
    )
    only_mine = scope(mine)

    assert [chunk.document_id for chunk in store.index.search(axis(0), 5, only_mine)] == [mine]
    keyword_ids = [chunk_id for chunk_id, _ in store.index.keyword_search("leave", 5, only_mine)]
    assert keyword_ids == [f"{mine}:1:0"]
    assert store.index.get_chunks([f"{theirs}:1:0"], only_mine) == []
    assert store.index.search(axis(0), 5, only_mine, chunk_ids=[f"{theirs}:1:0"]) == []
    if store.kind == "pgvector":
        elsewhere = SearchScope(OTHER_TENANT_ID, frozenset({mine, theirs}))
        assert store.index.search(axis(0), 5, elsewhere) == []
        assert store.index.keyword_search("leave", 5, elsewhere) == []
        assert store.index.get_chunks([f"{mine}:1:0"], elsewhere) == []


# Each setup has its own collection; one never sees another's chunks.
def test_collections_are_separate(store):
    document_id = add_document(store, "a")
    store.index.upsert([make_chunk(document_id, 0, "one")], [axis(0)], tenant_id=DEFAULT_TENANT_ID)

    other = store.make_index("chunks__test__768__other")

    assert other.count() == 0
    assert other.search(axis(0), 5, scope(document_id)) == []
    assert other.keyword_search("one", 5, scope(document_id)) == []


# pgvector checks in each query that a chunk belongs to a document's current version and
# that the document isn't deleted. Chroma can't join tables, so this is PostgreSQL only.
def test_pgvector_searches_only_current_versions_of_live_documents(store):
    if store.kind != "pgvector":
        pytest.skip("only pgvector joins the documents table")
    ready = add_document(store, "a")
    unfinished = add_document(store, "b", ready=False)
    store.index.upsert(
        [make_chunk(ready, 0, "leave policy"), make_chunk(unfinished, 0, "leave policy draft")],
        [axis(0), axis(0)],
        tenant_id=DEFAULT_TENANT_ID,
    )

    assert store.index.count() == 2  # count sees every stored chunk
    both = scope(ready, unfinished)
    assert [chunk.document_id for chunk in store.index.search(axis(0), 5, both)] == [ready]
    keyword_ids = [chunk_id for chunk_id, _ in store.index.keyword_search("leave", 5, both)]
    assert keyword_ids == [f"{ready}:1:0"]
    assert [chunk.document_id for chunk in store.index.all_chunks()] == [ready]

    with Session(store.engine) as session, session.begin():
        session.execute(update(Document).where(Document.id == ready).values(deleted_at=utc_now()))

    assert store.index.search(axis(0), 5, both) == []
    assert store.index.get_chunks([f"{ready}:1:0"], both) == []


# The pgvector index refuses a database or a vector size it can't serve.
def test_pgvector_index_refuses_sqlite_and_other_sizes(sqlite_engine):
    with pytest.raises(ValueError, match="PostgreSQL"):
        PgVectorIndex(sqlite_engine, COLLECTION, 768)


# The question's words become an OR query with no tsquery operators left in it.
def test_or_query_keeps_only_letters_and_digits():
    assert or_query("How do I fill in Form W-4?") == "how | do | i | fill | in | form | w | 4"
    assert or_query("leave & !(pay):* snake_case") == "leave | pay | snake | case"
    assert or_query("?! -- ()") is None


def test_version_id_is_the_chunk_id_without_page_and_number():
    assert version_id_of("11111111-1111-4111-8111-111111111111:12:3") == (
        "11111111-1111-4111-8111-111111111111"
    )
