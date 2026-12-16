"""Tests for ragops.db.copy: moving every row from the SQLite file into another database
(SQLite here, PostgreSQL too in CI) keeps ids, statuses and times."""

import pytest

from ragops.auth.access import operator_access
from ragops.db.copy import DestinationNotEmptyError, copy_database
from ragops.db.documents import DocumentRepository
from ragops.db.engine import create_db_engine, prepare_database
from ragops.models import ValidatedFile

OPERATOR = operator_access()


# A source database with one ready and one failed document.
@pytest.fixture
def source(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'source' / 'ragops.sqlite3'}")
    prepare_database(engine)
    documents = DocumentRepository(engine)
    ready, _ = documents.create_or_get("leave.pdf", ValidatedFile("a" * 64, 100, 3), OPERATOR)
    for status in ("parsing", "chunking", "embedding", "indexing"):
        documents.update_status(ready.id, status)
    documents.mark_ready(
        ready.id,
        title="Leave Policy",
        chunk_count=7,
        parser_version="pymupdf-2.2",
        chunker_id="sentence-512-64",
        embedding_model="gemini-embedding-2",
        embedding_dim=768,
        collection_name="chunks__x",
    )
    failed, _ = documents.create_or_get("big.pdf", ValidatedFile("b" * 64, 900, 80), OPERATOR)
    documents.update_status(failed.id, "failed", error_message="quota")
    yield engine
    engine.dispose()


def test_copy_keeps_every_document_and_refuses_a_second_copy(source, database_engine):
    copied = copy_database(source, database_engine)

    assert copied["documents"] == 2
    assert copied["document_versions"] == 2
    assert copied["tenants"] == 0  # the default tenant was already there
    assert "chunks" not in copied
    assert DocumentRepository(database_engine).list_documents(OPERATOR) == (
        DocumentRepository(source).list_documents(OPERATOR)
    )
    with pytest.raises(DestinationNotEmptyError, match="documents"):
        copy_database(source, database_engine)
