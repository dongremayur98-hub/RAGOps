"""Tests for who may read and change documents (M5.3): DocumentRepository's permission SQL,
on SQLite and on PostgreSQL."""

import pytest
from sqlalchemy.orm import Session

from ragops.auth.access import AccessContext
from ragops.db.app_role import grant_statements
from ragops.db.documents import DocumentRepository
from ragops.db.tables import DEFAULT_TENANT_ID, Tenant
from ragops.models import AclEntry, ValidatedFile

OTHER_TENANT_ID = "00000000-0000-4000-8000-0000000000d4"
OWNER = AccessContext(DEFAULT_TENANT_ID, "00000000-0000-4000-8000-00000000a001", "editor")
READY = {
    "title": "Policy",
    "chunk_count": 1,
    "parser_version": "pymupdf-2.2",
    "chunker_id": "sentence-512-64",
    "embedding_model": "gemini-embedding-2",
    "embedding_dim": 768,
    "collection_name": "chunks__test",
}


def caller(user_number, role="viewer", groups=(), tenant_id=DEFAULT_TENANT_ID):
    return AccessContext(
        tenant_id, f"00000000-0000-4000-8000-00000000b{user_number:03d}", role, frozenset(groups)
    )


@pytest.fixture
def registry(database_engine):
    with Session(database_engine) as session, session.begin():
        session.add(Tenant(id=OTHER_TENANT_ID, slug="elsewhere", name="Elsewhere"))
    return DocumentRepository(database_engine)


# Registers a document owned by owner, ready unless told otherwise; returns its id.
def add_document(registry, letter, owner=OWNER, ready=True):
    validated = ValidatedFile(sha256=letter * 64, size_bytes=10, page_count=1)
    record, _ = registry.create_or_get(f"{letter}.pdf", validated, owner)
    if ready:
        for status in ("parsing", "chunking", "embedding", "indexing"):
            registry.update_status(record.id, status)
        registry.mark_ready(record.id, **READY)
    return record.id


def test_who_may_read_a_document(registry):
    document = add_document(registry, "a")
    group_member = caller(1, groups={"group-hr"})
    named_user = caller(2)
    colleague = caller(3)
    stranger = caller(4, role="admin", tenant_id=OTHER_TENANT_ID)
    admin = caller(5, role="admin")

    assert registry.readable_document_ids(OWNER) == {document}
    assert registry.readable_document_ids(admin) == {document}
    for nobody in (group_member, named_user, colleague, stranger):
        assert registry.readable_document_ids(nobody) == frozenset()

    registry.replace_acl(
        document,
        [AclEntry("group", "group-hr", "read"), AclEntry("user", named_user.user_id, "read")],
    )
    assert registry.readable_document_ids(group_member) == {document}
    assert registry.readable_document_ids(named_user) == {document}
    assert registry.readable_document_ids(colleague) == frozenset()

    registry.replace_acl(document, [AclEntry("tenant", DEFAULT_TENANT_ID, "read")])
    assert registry.readable_document_ids(colleague) == {document}
    assert registry.readable_document_ids(group_member) == {document}
    assert registry.readable_document_ids(stranger) == frozenset()  # never across tenants


# Retrieval searches only ready documents that are not being deleted; the owner still sees
# an unfinished upload in their list.
def test_readable_ids_are_ready_and_live(registry):
    ready = add_document(registry, "a")
    unfinished = add_document(registry, "b", ready=False)
    deleted = add_document(registry, "c")
    registry.soft_delete(deleted)

    assert registry.readable_document_ids(OWNER) == {ready}
    assert registry.readable_document_ids(OWNER, [unfinished, deleted]) == frozenset()
    listed = {record.id for record in registry.list_documents(OWNER)}
    assert listed == {ready, unfinished}


def test_read_and_write_permissions(registry):
    document = add_document(registry, "a")
    reader = caller(1)
    writer = caller(2, role="editor", groups={"group-legal"})
    registry.replace_acl(
        document,
        [AclEntry("user", reader.user_id, "read"), AclEntry("group", "group-legal", "write")],
    )

    assert registry.permission(OWNER, document) == "write"
    assert registry.permission(caller(9, role="admin"), document) == "write"
    assert registry.permission(reader, document) == "read"
    assert registry.permission(writer, document) == "write"
    assert registry.permission(caller(3), document) is None
    assert registry.permission(caller(9, role="admin", tenant_id=OTHER_TENANT_ID), document) is None
    assert registry.permission(OWNER, "no-such-document") is None
    registry.soft_delete(document)
    assert registry.permission(OWNER, document) is None
    assert registry.permission(OWNER, document, include_deleted=True) == "write"


# replace_acl replaces the whole list; grant adds one entry once.
def test_grants_are_replaced_and_added_once(registry):
    document = add_document(registry, "a")
    registry.replace_acl(document, [AclEntry("user", "u1", "read"), AclEntry("user", "u1", "read")])
    registry.grant(document, AclEntry("user", "u2", "read"))
    registry.grant(document, AclEntry("user", "u2", "read"))

    assert registry.acl(document) == [
        AclEntry("user", "u1", "read"),
        AclEntry("user", "u2", "read"),
    ]
    registry.replace_acl(document, [])
    assert registry.acl(document) == []


# The same file in two tenants is two documents, each in its own tenant.
def test_identical_files_are_separate_per_tenant(registry):
    first = add_document(registry, "a")
    elsewhere = caller(7, role="editor", tenant_id=OTHER_TENANT_ID)
    record, created = registry.create_or_get(
        "a.pdf", ValidatedFile(sha256="a" * 64, size_bytes=10, page_count=1), elsewhere
    )

    assert created is True
    assert record.id != first
    assert (record.tenant_id, record.owner_user_id) == (OTHER_TENANT_ID, elsewhere.user_id)


def test_role_names_in_grants_must_be_plain_identifiers():
    assert grant_statements("ragops_app")[0] == "GRANT USAGE ON SCHEMA public TO ragops_app"
    for bad in ("app; DROP TABLE documents", "App", ""):
        with pytest.raises(ValueError):
            grant_statements(bad)
