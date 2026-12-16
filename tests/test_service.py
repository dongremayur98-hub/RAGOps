"""Tests for RagService and build_service, the place where the real parts are wired together."""

from ragops.auth.access import operator_access
from ragops.config import Settings
from ragops.db.assets import AssetRepository
from ragops.db.audit import AuditLog
from ragops.db.conversations import ConversationRepository
from ragops.db.documents import DocumentRepository
from ragops.db.jobs import JobQueue
from ragops.db.users import UserRepository
from ragops.logging_setup import TraceWriter
from ragops.service import RagService, build_service
from ragops.storage.file_store import FileStore
from ragops.storage.usage_ledger import UsageLedger
from ragops.storage.vector_index import VectorIndex

OPERATOR = operator_access()


# build_service creates every store under data_dir and makes no network call (the Gemini
# client only connects when it is used).
def test_build_service_wires_the_real_parts_under_the_data_dir(tmp_path):
    settings = Settings(_env_file=None, gemini_api_key="fake-key", data_dir=tmp_path)

    service = build_service(settings)

    assert (tmp_path / "ragops.sqlite3").exists()
    assert (tmp_path / "usage.sqlite3").exists()
    assert (tmp_path / "chroma").is_dir()
    assert service.file_store.root == tmp_path / "files"
    assert service.usage_ledger.database_path == tmp_path / "usage.sqlite3"
    assert service.vector_index.collection_name == (
        "chunks__gemini-embedding-2__768__sentence-512-64"
    )


def test_service_ingests_through_the_pipeline(tmp_path, make_pdf, fake_embedder, sqlite_engine):
    settings = Settings(_env_file=None, gemini_api_key="fake-key", data_dir=tmp_path)
    service = RagService(
        settings=settings,
        embed_documents=fake_embedder.embed_documents,
        embed_query=lambda question: [1.0] + [0.0] * 767,
        generate_json=None,
        vector_index=VectorIndex(tmp_path / "chroma", "chunks__test__768__sentence-512-64"),
        registry=DocumentRepository(sqlite_engine),
        jobs=JobQueue(sqlite_engine, lease_seconds=1800, retry_seconds=30),
        conversations=ConversationRepository(sqlite_engine),
        users=UserRepository(sqlite_engine),
        audit=AuditLog(sqlite_engine),
        assets=AssetRepository(sqlite_engine),
        file_store=FileStore(tmp_path / "files"),
        usage_ledger=UsageLedger(tmp_path / "usage.sqlite3"),
        traces=TraceWriter(tmp_path / "traces"),
    )

    result = service.ingest(
        OPERATOR, make_pdf(["Employees accrue annual leave every month."]), "leave.pdf"
    )

    assert result.record.status == "ready"
