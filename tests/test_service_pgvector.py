"""RagService end to end with chunks in PostgreSQL + pgvector: ingest, every retrieval
strategy, and delete, through the real pipeline with the fake Gemini parts. PostgreSQL only
(CI), like the other tests marked postgres."""

import pytest

from ragops.auth.access import operator_access
from ragops.config import Settings
from ragops.db.assets import AssetRepository
from ragops.db.audit import AuditLog
from ragops.db.conversations import ConversationRepository
from ragops.db.documents import DocumentRepository
from ragops.db.jobs import JobQueue
from ragops.db.users import UserRepository
from ragops.logging_setup import TraceWriter
from ragops.models import Chunk
from ragops.service import RagService
from ragops.storage.file_store import FileStore
from ragops.storage.pg_vector_index import PgVectorIndex
from ragops.storage.usage_ledger import UsageLedger

OPERATOR = operator_access()

pytestmark = pytest.mark.postgres

LEAVE_TEXT = "Employees accrue annual leave every month."
FORM_TEXT = "Form W-4 sets your federal income tax withholding."


@pytest.fixture
def pg_service(tmp_path, fake_embedder, fake_llm, make_postgres_engine):
    engine = make_postgres_engine()

    def embed_query(question):
        return fake_embedder.embed_documents([Chunk("q", "q", "q", "q", 1, 0, question)])[0]

    service = RagService(
        settings=Settings(_env_file=None, gemini_api_key="fake-key", data_dir=tmp_path),
        embed_documents=fake_embedder.embed_documents,
        embed_query=embed_query,
        generate_json=fake_llm.generate_json,
        vector_index=PgVectorIndex(engine, "chunks__test__768__sentence-512-64", 768),
        registry=DocumentRepository(engine),
        jobs=JobQueue(engine, lease_seconds=1800, retry_seconds=30),
        conversations=ConversationRepository(engine),
        users=UserRepository(engine),
        audit=AuditLog(engine),
        assets=AssetRepository(engine),
        file_store=FileStore(tmp_path / "files"),
        usage_ledger=UsageLedger(tmp_path / "usage.sqlite3"),
        traces=TraceWriter(tmp_path / "traces"),
    )
    yield service
    engine.dispose()


@pytest.mark.parametrize("strategy", ["vector", "bm25", "hybrid_rrf", "hybrid_relative"])
def test_ingest_and_retrieve_with_each_strategy(pg_service, make_pdf, strategy):
    pg_service.ingest(OPERATOR, make_pdf([LEAVE_TEXT], filename="leave.pdf"), "leave.pdf")
    pg_service.ingest(OPERATOR, make_pdf([FORM_TEXT], filename="form.pdf"), "form.pdf")
    pg_service.settings = pg_service.settings.model_copy(update={"retrieval_strategy": strategy})

    retrieved, _stage_seconds = pg_service.retrieve(OPERATOR, FORM_TEXT)

    assert retrieved[0].filename == "form.pdf"
    assert retrieved[0].similarity == pytest.approx(1.0, abs=1e-5)


def test_delete_removes_chunks_and_rows(pg_service, make_pdf):
    result = pg_service.ingest(OPERATOR, make_pdf([LEAVE_TEXT]), "leave.pdf")
    document_id = result.record.id
    assert result.record.status == "ready"
    assert pg_service.vector_index.count(document_id) > 0

    pg_service.delete_document(OPERATOR, document_id)

    assert pg_service.vector_index.count(document_id) == 0
    assert pg_service.registry.get(document_id) is None
    assert pg_service.retrieve(OPERATOR, LEAVE_TEXT)[0] == []


# On pgvector the switch is atomic: the new version is found the moment it is ready, and the
# old version's chunks are gone once its job finishes.
def test_a_new_version_replaces_the_old_one(pg_service, make_pdf):
    first = pg_service.ingest(OPERATOR, make_pdf([LEAVE_TEXT], filename="v1.pdf"), "leave.pdf")
    document_id = first.record.id

    second = pg_service.ingest(
        OPERATOR,
        make_pdf([FORM_TEXT], filename="v2.pdf"),
        "leave-2027.pdf",
        document_id=document_id,
    )

    assert second.record.current_version_id == second.record.version_id
    assert pg_service.vector_index.count(document_id, document_id) == 0
    retrieved = pg_service.retrieve(OPERATOR, FORM_TEXT)[0]
    assert [chunk.text for chunk in retrieved] == [FORM_TEXT]


# The backup of a database holding real rows (documents, chunks with vectors, a conversation)
# restores completely: rows, schema revision, pgvector and row-level security. Needs pg_dump
# and pg_restore of the server's major version on PATH (CI installs them).
def test_a_backup_of_this_database_restores_completely(pg_service, make_pdf):
    import os

    from ragops.db.restore_check import check_restore

    pg_service.ingest(OPERATOR, make_pdf([LEAVE_TEXT], filename="leave.pdf"), "leave.pdf")
    pg_service.chat(OPERATOR, LEAVE_TEXT)

    problems, counts = check_restore(os.environ["RAGOPS_TEST_DATABASE_URL"])

    assert problems == []
    assert counts["documents"] == 1 and counts["chunks"] > 0 and counts["messages"] == 2


# A restore that produces nothing readable is an error, never a pass.
def test_a_restore_that_produces_nothing_fails_loudly(pg_service):
    import os

    from ragops.db.restore_check import RestoreCheckError, check_restore

    with pytest.raises(RestoreCheckError, match="could not be read"):
        check_restore(os.environ["RAGOPS_TEST_DATABASE_URL"], pg_restore="true")
