"""RagService end to end with chunks in PostgreSQL + pgvector: ingest, every retrieval
strategy, and delete, through the real pipeline with the fake Gemini parts. PostgreSQL only
(CI), like the other tests marked postgres."""

import pytest

from ragops.config import Settings
from ragops.db.documents import DocumentRepository
from ragops.logging_setup import TraceWriter
from ragops.models import Chunk
from ragops.service import RagService
from ragops.storage.file_store import FileStore
from ragops.storage.pg_vector_index import PgVectorIndex
from ragops.storage.usage_ledger import UsageLedger

pytestmark = pytest.mark.postgres

LEAVE_TEXT = "Employees accrue annual leave every month."
FORM_TEXT = "Form W-4 sets your federal income tax withholding."


@pytest.fixture
def pg_service(tmp_path, fake_embedder, fake_llm):
    from conftest import fresh_postgres_engine

    engine = fresh_postgres_engine()

    def embed_query(question):
        return fake_embedder.embed_documents([Chunk("q", "q", "q", "q", 1, 0, question)])[0]

    service = RagService(
        settings=Settings(_env_file=None, gemini_api_key="fake-key", data_dir=tmp_path),
        embed_documents=fake_embedder.embed_documents,
        embed_query=embed_query,
        generate_json=fake_llm.generate_json,
        vector_index=PgVectorIndex(engine, "chunks__test__768__sentence-512-64", 768),
        registry=DocumentRepository(engine),
        file_store=FileStore(tmp_path / "files"),
        usage_ledger=UsageLedger(tmp_path / "usage.sqlite3"),
        traces=TraceWriter(tmp_path / "traces"),
    )
    yield service
    engine.dispose()


@pytest.mark.parametrize("strategy", ["vector", "bm25", "hybrid_rrf", "hybrid_relative"])
def test_ingest_and_retrieve_with_each_strategy(pg_service, make_pdf, strategy):
    pg_service.ingest(make_pdf([LEAVE_TEXT], filename="leave.pdf"), "leave.pdf")
    pg_service.ingest(make_pdf([FORM_TEXT], filename="form.pdf"), "form.pdf")
    pg_service.settings = pg_service.settings.model_copy(update={"retrieval_strategy": strategy})

    retrieved, _stage_seconds = pg_service.retrieve(FORM_TEXT)

    assert retrieved[0].filename == "form.pdf"
    assert retrieved[0].similarity == pytest.approx(1.0, abs=1e-5)


def test_delete_removes_chunks_and_rows(pg_service, make_pdf):
    result = pg_service.ingest(make_pdf([LEAVE_TEXT]), "leave.pdf")
    document_id = result.record.id
    assert result.record.status == "ready"
    assert pg_service.vector_index.count(document_id) > 0

    pg_service.delete_document(document_id)

    assert pg_service.vector_index.count(document_id) == 0
    assert pg_service.registry.get(document_id) is None
    assert pg_service.retrieve(LEAVE_TEXT)[0] == []
