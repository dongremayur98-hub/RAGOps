"""Row-Level Security on PostgreSQL (M5.3): connected as the app's own role, a transaction
sees and writes only its tenant's rows, nothing at all without a tenant, and the whole
service still works that way. Threat model E2 and E3. PostgreSQL only (CI).

The CI database user is a superuser, which Row-Level Security never filters; so each test
creates a role the way an administrator would (db/app_role.py) and connects as it.
"""

import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from ragops.auth.access import AccessContext
from ragops.config import Settings
from ragops.db.app_role import grant_statements
from ragops.db.assets import AssetDraft, AssetRepository
from ragops.db.audit import AuditLog
from ragops.db.clarifications import ClarificationRepository
from ragops.db.conversations import ConversationRepository
from ragops.db.documents import DocumentRepository
from ragops.db.engine import create_db_engine
from ragops.db.jobs import JobQueue
from ragops.db.tables import DEFAULT_TENANT_ID, utc_now
from ragops.db.tenancy import tenant_scope
from ragops.db.users import UserRepository
from ragops.logging_setup import TraceWriter
from ragops.models import AclEntry, Chunk
from ragops.service import RagService
from ragops.storage.file_store import FileStore
from ragops.storage.pg_vector_index import PgVectorIndex
from ragops.storage.usage_ledger import UsageLedger

pytestmark = pytest.mark.postgres

OTHER_TENANT_ID = "00000000-0000-4000-8000-0000000000c3"
COLLECTION = "chunks__test__768__sentence-512-64"
PASSWORD = "correct horse battery"

# Every table with a tenant_id column, from the catalog, so a new table can't be forgotten.
TENANT_TABLES_SQL = text(
    "SELECT c.relname FROM pg_class c"
    " JOIN pg_namespace n ON n.oid = c.relnamespace"
    " JOIN pg_attribute a ON a.attrelid = c.oid"
    " WHERE n.nspname = 'public' AND c.relkind = 'r' AND a.attname = 'tenant_id'"
    " AND NOT a.attisdropped ORDER BY c.relname"
)
SET_TENANT = text("SELECT set_config('app.tenant_id', :tenant_id, true)")


# The owner (the CI superuser) and an engine connected as a new app role, plus a second
# tenant. The role is dropped afterwards; roles belong to the whole server.
@pytest.fixture
def databases(make_postgres_engine):
    owner = make_postgres_engine()
    role = f"ragops_app_{uuid.uuid4().hex[:8]}"
    password = uuid.uuid4().hex
    with owner.begin() as connection:
        connection.execute(text(f"CREATE ROLE {role} LOGIN PASSWORD '{password}'"))
        for statement in grant_statements(role):
            connection.execute(text(statement))
        connection.execute(
            text(
                "INSERT INTO tenants (id, slug, name, created_at)"
                " VALUES (:id, 'other', 'Other', now())"
            ),
            {"id": OTHER_TENANT_ID},
        )
    app_url = owner.url.set(username=role, password=password)
    app = create_db_engine(app_url.render_as_string(hide_password=False))
    yield SimpleNamespace(owner=owner, app=app, role=role)
    app.dispose()
    with owner.begin() as connection:
        connection.execute(text(f"DROP OWNED BY {role}"))
        connection.execute(text(f"DROP ROLE {role}"))
    owner.dispose()


# A RagService on one engine with pgvector and the fake Gemini parts.
def make_service(engine, tmp_path, fake_embedder, fake_llm) -> RagService:
    def embed_query(question):
        return fake_embedder.embed_documents([Chunk("q", "q", "q", "q", 1, 0, question)])[0]

    return RagService(
        settings=Settings(_env_file=None, gemini_api_key="fake-key", data_dir=tmp_path),
        embed_documents=fake_embedder.embed_documents,
        embed_query=embed_query,
        generate_json=fake_llm.generate_json,
        vector_index=PgVectorIndex(engine, COLLECTION, 768),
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


# Two tenants, each with a user in a group, a document shared with that group, its chunks,
# a job, a chat, a rating of its answer and a paused run: a row in every tenant-scoped table.
def seed(service, make_pdf, make_canary):
    canaries = {}
    callers = {}
    for name, tenant_id in (("first", DEFAULT_TENANT_ID), ("second", OTHER_TENANT_ID)):
        user = service.users.create_user(tenant_id, f"{name}@example.com", name, "editor", PASSWORD)
        group = service.users.create_group(tenant_id, f"{name} group")
        service.users.add_member(tenant_id, group.id, user.id)
        access = AccessContext(tenant_id, user.id, "editor", frozenset({group.id}))
        canaries[name] = make_canary(name)
        text_of_document = f"Employees accrue annual leave every month. Code {canaries[name]}."
        path = make_pdf([text_of_document], filename=f"{name}.pdf")
        document = service.ingest(access, path, f"{name}.pdf").record
        service.set_acl(access, document.id, [AclEntry("group", group.id, "read")])
        table = AssetDraft(str(uuid.uuid4()), "table", 1, None, None, "| a |", None, None, "test")
        service.assets.replace_for_version(tenant_id, document.id, document.version_id, [table])
        _conversation, answer, _seconds = service.chat(access, text_of_document)
        service.rate_answer(access, answer.trace_id, "up")
        with tenant_scope(tenant_id):  # a paused agent run (M7.3 part 2)
            ClarificationRepository(service.conversations.engine).create(
                access, str(uuid.uuid4()), None, None, utc_now(), 30
            )
        callers[name] = SimpleNamespace(access=access, text=text_of_document, document=document)
    return canaries, callers


def test_every_tenant_table_has_forced_row_level_security(databases):
    with databases.owner.connect() as connection:
        tables = connection.scalars(TENANT_TABLES_SQL).all()
        flags = connection.execute(
            text(
                "SELECT relname, relrowsecurity, relforcerowsecurity FROM pg_class"
                " WHERE relname = ANY(:names) AND relkind = 'r'"
            ),
            {"names": list(tables)},
        ).all()

    assert {"documents", "chunks", "messages", "users", "document_acl"} <= set(tables)
    assert sorted(row.relname for row in flags) == sorted(tables)
    for row in flags:
        assert row.relrowsecurity and row.relforcerowsecurity, row.relname


# The app's role is the kind Row-Level Security binds: no superuser, no BYPASSRLS, no tables.
def test_the_app_role_cannot_bypass_row_level_security(databases):
    with databases.owner.connect() as connection:
        role = connection.execute(
            text("SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = :role"),
            {"role": databases.role},
        ).one()
        owned = connection.scalar(
            text("SELECT count(*) FROM pg_tables WHERE tableowner = :role"),
            {"role": databases.role},
        )

    assert (role.rolsuper, role.rolbypassrls, owned) == (False, False, 0)


def test_without_a_tenant_the_app_role_sees_nothing(
    databases, tmp_path, fake_embedder, fake_llm, make_pdf, make_canary
):
    seed(make_service(databases.owner, tmp_path, fake_embedder, fake_llm), make_pdf, make_canary)

    with databases.app.connect() as connection:
        tables = connection.scalars(TENANT_TABLES_SQL).all()
        for table in tables:
            assert connection.scalar(text(f'SELECT count(*) FROM "{table}"')) == 0, table
        assert connection.scalar(text("SELECT count(*) FROM tenants")) >= 2


def test_a_tenant_sees_and_changes_only_its_own_rows(
    databases, tmp_path, fake_embedder, fake_llm, make_pdf, make_canary
):
    seed(make_service(databases.owner, tmp_path, fake_embedder, fake_llm), make_pdf, make_canary)

    with databases.app.begin() as connection:
        connection.execute(SET_TENANT, {"tenant_id": DEFAULT_TENANT_ID})
        for table in connection.scalars(TENANT_TABLES_SQL).all():
            found = set(connection.scalars(text(f'SELECT DISTINCT tenant_id FROM "{table}"')))
            assert found == {DEFAULT_TENANT_ID}, table  # seed() put rows of both in each
        other = {"other": OTHER_TENANT_ID}
        changed = connection.execute(
            text("UPDATE documents SET title = 'taken' WHERE tenant_id = :other"), other
        )
        removed = connection.execute(text("DELETE FROM chunks WHERE tenant_id = :other"), other)
        assert (changed.rowcount, removed.rowcount) == (0, 0)

    # A row for another tenant can't be written, nor a row moved to another tenant.
    for statement in (
        "INSERT INTO groups (id, tenant_id, name, created_at)"
        " VALUES (gen_random_uuid()::text, :other, 'Spies', now())",
        "UPDATE documents SET tenant_id = :other",
    ):
        with pytest.raises(DBAPIError, match="row-level security"):
            with databases.app.begin() as connection:
                connection.execute(SET_TENANT, {"tenant_id": DEFAULT_TENANT_ID})
                connection.execute(text(statement), {"other": OTHER_TENANT_ID})


# The worker setting opens the job queue across tenants, and nothing else.
def test_the_worker_scope_opens_only_the_job_queue(
    databases, tmp_path, fake_embedder, fake_llm, make_pdf, make_canary
):
    seed(make_service(databases.owner, tmp_path, fake_embedder, fake_llm), make_pdf, make_canary)

    with databases.app.begin() as connection:
        connection.execute(text("SELECT set_config('app.worker', 'on', true)"))
        tenants = set(connection.scalars(text("SELECT DISTINCT tenant_id FROM ingestion_jobs")))
        documents = connection.scalar(text("SELECT count(*) FROM documents"))

    assert tenants == {DEFAULT_TENANT_ID, OTHER_TENANT_ID}
    assert documents == 0


# The app's role changes rows, never the schema, the migration record or the audit log.
def test_the_app_role_cannot_change_the_schema(databases):
    for statement in (
        "DROP TABLE documents",
        "ALTER TABLE documents DISABLE ROW LEVEL SECURITY",
        "DROP POLICY tenant_isolation ON documents",
        "UPDATE alembic_version SET version_num = 'old'",
        "ALTER TABLE audit_events DISABLE TRIGGER audit_events_insert_only",
    ):
        with pytest.raises(DBAPIError):
            with databases.app.begin() as connection:
                connection.execute(text(statement))
    for statement in ("UPDATE audit_events SET outcome = 'failure'", "DELETE FROM audit_events"):
        with pytest.raises(DBAPIError, match="permission denied"):
            with databases.app.begin() as connection:
                connection.execute(SET_TENANT, {"tenant_id": DEFAULT_TENANT_ID})
                connection.execute(text(statement))


# The whole service runs as the app's role: ingest, a worker claiming another tenant's job,
# retrieval, chat, login and delete, each tenant seeing only its own document.
def test_the_service_runs_under_row_level_security(
    databases, tmp_path, fake_embedder, fake_llm, make_pdf, make_canary, leaks
):
    service = make_service(databases.app, tmp_path, fake_embedder, fake_llm)
    first_user = service.users.create_user(DEFAULT_TENANT_ID, "a@example.com", "A", "admin", None)
    second_user = service.users.create_user(
        OTHER_TENANT_ID, "b@example.com", "B", "admin", PASSWORD
    )
    first = AccessContext(DEFAULT_TENANT_ID, first_user.id, "admin")
    second = AccessContext(OTHER_TENANT_ID, second_user.id, "admin")
    canaries = {"first": make_canary("first-rls"), "second": make_canary("second-rls")}
    texts = {}
    for name, canary in canaries.items():
        texts[name] = f"Annual leave accrues monthly. Code {canary}."
    filenames = {"first": "a.pdf", "second": "b.pdf"}

    ingested = service.ingest(first, make_pdf([texts["first"]], filename="a.pdf"), "a.pdf")
    submitted = service.submit(second, make_pdf([texts["second"]], filename="b.pdf"), "b.pdf")
    claimed = service.run_next_job("worker-rls")  # claims tenant two's job across tenants

    assert ingested.record.status == "ready"
    assert claimed.id == submitted.job.id
    assert service.get_job(second, claimed.id).status == "succeeded"
    for access, mine, theirs in ((first, "first", "second"), (second, "second", "first")):
        retrieved, _ = service.retrieve(access, texts[theirs])
        assert {chunk.filename for chunk in retrieved} <= {filenames[mine]}
        _conversation, answer, _ = service.chat(access, texts[theirs])
        returned = [chunk.text for chunk in retrieved + answer.sources]
        leaks.assert_no_canary(returned, [canaries[theirs]], f"{mine} under RLS")
        listed = [record.filename for record in service.list_documents(access)]
        assert listed == [filenames[mine]]
        found, _ = service.retrieve(access, texts[mine])
        assert found[0].filename == filenames[mine]
    assert service.users.authenticate(OTHER_TENANT_ID, "b@example.com", PASSWORD) is not None
    assert service.users.authenticate(DEFAULT_TENANT_ID, "b@example.com", PASSWORD) is None

    service.delete_document(first, ingested.record.id)
    assert service.list_documents(first) == []
    assert len(service.list_documents(second)) == 1
