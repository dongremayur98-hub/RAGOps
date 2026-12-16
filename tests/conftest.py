"""Shared test helpers. pytest loads this file itself and offers its fixtures to every test."""

import hashlib
import math
import os
import random

import docx  # tests build their own Word files; the app reads them only in sections.py
import pymupdf  # tests build their own PDFs; the app reads PDFs only in pdf_parser.py
import pytest

# Signs test logins; never used outside tests.
TEST_JWT_SECRET = "test-only-secret-0123456789abcdef0123456789"


# Stops every Chroma system a test started. Chroma keeps one per folder for the whole process,
# each with its own pool of Rust threads, and every test uses a new folder: without this, a
# full run piles up about 2,000 threads and hangs inside chromadb. _identifier_to_system is
# private; Client.close() does the same per client, but tests don't keep their clients.
@pytest.fixture(autouse=True)
def stop_chroma_systems():
    yield
    from chromadb.api.shared_system_client import SharedSystemClient

    for system in list(SharedSystemClient._identifier_to_system.values()):
        system.stop()
    SharedSystemClient.clear_system_cache()


# Gives tests a function that writes a small PDF with known text on known pages, so parsing
# can be checked without any real document or network access.
@pytest.fixture
def make_pdf(tmp_path):
    def make(
        page_texts,
        title=None,
        user_password=None,
        owner_password=None,
        filename="sample.pdf",
    ):
        document = pymupdf.open()
        for page_text in page_texts:
            page = document.new_page()
            page.insert_text((72, 72), page_text)
        if title is not None:
            document.set_metadata({"title": title})

        path = tmp_path / filename
        if user_password is None and owner_password is None:
            document.save(path)
        else:
            # A user password is needed to open the file; an owner password only limits
            # printing or copying, so anyone can still read the text.
            document.save(
                path,
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                owner_pw=owner_password,
                user_pw=user_password,
            )
        document.close()
        return path

    return make


# Gives tests a function that writes a one-page PDF with a paragraph, a caption line and a
# table drawn with ruling lines (as most printed tables are), for table detection (P6).
@pytest.fixture
def make_table_pdf(tmp_path):
    def make(header, rows, caption="Table 1. Leave by years of service", filename="table.pdf"):
        document = pymupdf.open()
        page = document.new_page()
        page.insert_text((72, 72), "Employees earn leave as shown in the table below.")
        left, top, column_width, row_height = 72, 150, 140, 22
        page.insert_text((left, top - 10), caption)
        all_rows = [header] + rows
        for row_number, cells in enumerate(all_rows):
            for column_number, cell in enumerate(cells):
                position = (
                    left + column_number * column_width + 4,
                    top + row_number * row_height + 15,
                )
                page.insert_text(position, cell, fontsize=10)
        right = left + column_width * len(header)
        bottom = top + row_height * len(all_rows)
        for row_number in range(len(all_rows) + 1):
            y = top + row_number * row_height
            page.draw_line((left, y), (right, y))
        for column_number in range(len(header) + 1):
            x = left + column_number * column_width
            page.draw_line((x, top), (x, bottom))
        path = tmp_path / filename
        document.save(path)
        document.close()
        return path

    return make


# Gives tests a function that writes a small Word file. blocks are ("heading", level, text),
# ("paragraph", text) or ("table", [[cell, ...], ...]), written in order.
@pytest.fixture
def make_docx(tmp_path):
    def make(blocks, title=None, filename="sample.docx"):
        document = docx.Document()
        for block in blocks:
            if block[0] == "heading":
                document.add_heading(block[2], level=block[1])
            elif block[0] == "paragraph":
                document.add_paragraph(block[1])
            else:
                rows = block[1]
                table = document.add_table(rows=len(rows), cols=len(rows[0]))
                for row_number, row in enumerate(rows):
                    for column_number, cell_text in enumerate(row):
                        table.cell(row_number, column_number).text = cell_text
        if title is not None:
            document.core_properties.title = title
        path = tmp_path / filename
        document.save(str(path))
        return path

    return make


class FakeEmbedder:
    """Stands in for the Gemini embedder: the same text always gets the same unit vector.

    It records the chunk ids of every call, and raises error_to_raise when that is set.
    """

    def __init__(self, dimensions=768):
        self.dimensions = dimensions
        self.calls = []
        self.error_to_raise = None

    def embed_documents(self, chunks):
        chunk_ids = []
        for chunk in chunks:
            chunk_ids.append(chunk.id)
        self.calls.append(chunk_ids)
        if self.error_to_raise is not None:
            raise self.error_to_raise

        vectors = []
        for chunk in chunks:
            # sha256 (unlike hash()) gives the same seed in every run.
            seed = int.from_bytes(hashlib.sha256(chunk.text.encode()).digest()[:8], "big")
            generator = random.Random(seed)
            values = []
            for _ in range(self.dimensions):
                values.append(generator.gauss(0.0, 1.0))
            length = math.sqrt(sum(value * value for value in values))
            vectors.append([value / length for value in values])
        return vectors


# A fresh FakeEmbedder for each test, so tests can count its calls or make it fail.
@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


class FakeLLM:
    """Stands in for Gemini generation: returns a preset answer and records every prompt.

    Set .answer to change what it returns, or .error_to_raise to make it fail. Query
    rewrites (M3.4) return .rewrite (empty by default, which means "keep the question") and
    .alternatives. The agent (P7) gets .alternatives as its sub-questions (none means "the
    question itself") and grades that ask to search .rewrite next.
    """

    def __init__(self):
        from ragops.generation.answer import ModelAnswer, ModelSentence

        self.answer = ModelAnswer(
            answer_found=True,
            sentences=[ModelSentence(text="Leave accrues every month.", source_ids=["S1"])],
        )
        self.rewrite = ""
        self.alternatives = []
        self.prompts = []
        self.images = []  # the images sent with each prompt (None for none)
        self.error_to_raise = None

    def generate_json(self, prompt, schema, *, system_instruction, images=None):
        from ragops.agents.nodes import EvidenceGrade, SubQuestions
        from ragops.providers.gemini import GenerationResult
        from ragops.retrieval.query_transform import AlternativeQueries, RewrittenQuestion

        self.prompts.append(prompt)
        self.images.append(images)
        if self.error_to_raise is not None:
            raise self.error_to_raise
        value = self.answer
        if schema is RewrittenQuestion:
            value = RewrittenQuestion(question=self.rewrite)
        elif schema is AlternativeQueries:
            value = AlternativeQueries(queries=list(self.alternatives))
        elif schema is SubQuestions:
            value = SubQuestions(questions=list(self.alternatives))
        elif schema is EvidenceGrade:
            value = EvidenceGrade(answered=not self.rewrite, next_query=self.rewrite)
        return GenerationResult(value=value, input_tokens=100, output_tokens=20, cost_usd=0.0001)


# A fresh FakeLLM for each test.
@pytest.fixture
def fake_llm():
    return FakeLLM()


# A RagService on a temporary folder with real storage and fake Gemini parts. The fake
# embedder embeds a question like a chunk, so a question equal to a chunk's text finds that
# chunk with similarity 1.0.
@pytest.fixture
def fake_service(tmp_path, fake_embedder, fake_llm, sqlite_engine):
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
    from ragops.storage.usage_ledger import UsageLedger
    from ragops.storage.vector_index import VectorIndex

    def embed_query(question):
        return fake_embedder.embed_documents([Chunk("q", "q", "q", "q", 1, 0, question)])[0]

    return RagService(
        settings=Settings(
            _env_file=None, gemini_api_key="fake-key", data_dir=tmp_path, jwt_secret=TEST_JWT_SECRET
        ),
        embed_documents=fake_embedder.embed_documents,
        embed_query=embed_query,
        generate_json=fake_llm.generate_json,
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


# A migrated, empty SQLite database in tmp_path, with the default tenant.
@pytest.fixture
def sqlite_engine(tmp_path):
    from ragops.db.engine import create_db_engine, prepare_database

    engine = create_db_engine(f"sqlite:///{tmp_path / 'ragops.sqlite3'}")
    prepare_database(engine)
    yield engine
    engine.dispose()


# A migrated, empty PostgreSQL database at RAGOPS_TEST_DATABASE_URL: every migration is
# undone, then applied again. Skips the test when no server is configured (outside CI).
def fresh_postgres_engine():
    from alembic import command

    from ragops.db.engine import (
        alembic_config,
        create_db_engine,
        prepare_database,
        upgrade_to_head,
    )

    url = os.environ.get("RAGOPS_TEST_DATABASE_URL")
    if not url:
        # CI always provides a server, so a missing URL there is a broken setup, not a skip.
        if os.environ.get("CI"):
            pytest.fail("RAGOPS_TEST_DATABASE_URL must be set in CI")
        pytest.skip("RAGOPS_TEST_DATABASE_URL is not set")
    engine = create_db_engine(url)
    config = alembic_config(url)
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.downgrade(config, "base")
    upgrade_to_head(engine)
    prepare_database(engine)
    return engine


# fresh_postgres_engine for tests in any folder. Importing it from "conftest" would pick up
# whichever conftest.py Python found first (tests/security has its own).
@pytest.fixture
def make_postgres_engine():
    return fresh_postgres_engine


# The same empty database on each backend the code supports: SQLite always, and PostgreSQL
# when RAGOPS_TEST_DATABASE_URL names a server (CI starts one).
@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def database_engine(request):
    if request.param == "sqlite":
        yield request.getfixturevalue("sqlite_engine")
        return
    engine = fresh_postgres_engine()
    yield engine
    engine.dispose()


# Makes a user of the default tenant with this role. Without a password no Argon2 hash is
# computed, which keeps tests fast; such a user can still be given a token.
@pytest.fixture
def make_user(fake_service):
    import uuid

    from ragops.db.tables import DEFAULT_TENANT_ID

    def make(role="admin", password=None, email=None):
        email = email or f"{role}-{uuid.uuid4().hex[:8]}@example.com"
        return fake_service.users.create_user(
            DEFAULT_TENANT_ID, email, role.title(), role, password
        )

    return make


# Headers that log a request in as a new user with this role (a token signed for tests).
@pytest.fixture
def auth_headers(make_user):
    from ragops.auth.tokens import create_access_token

    def headers(role="admin", user=None):
        user = user or make_user(role)
        token = create_access_token(user.id, user.tenant_id, TEST_JWT_SECRET, 30)
        return {"Authorization": f"Bearer {token}"}

    return headers
