"""Tests for the audit log repository (M5.4) on SQLite and PostgreSQL: events are listed
newest first per tenant, carry the request id, and can't be changed or deleted."""

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from ragops.db.audit import AuditLog
from ragops.db.tables import DEFAULT_TENANT_ID, Tenant
from ragops.logging_setup import request_id_var

OTHER_TENANT_ID = "00000000-0000-4000-8000-0000000000d4"


@pytest.fixture
def audit(database_engine):
    with Session(database_engine) as session, session.begin():
        session.add(Tenant(id=OTHER_TENANT_ID, slug="audited", name="Audited"))
    return AuditLog(database_engine)


def test_events_are_listed_newest_first_within_the_tenant(audit):
    audit.record(DEFAULT_TENANT_ID, "user-1", "login", resource_type="user", resource_id="user-1")
    audit.record(DEFAULT_TENANT_ID, "user-1", "query", details={"retrieved_document_ids": ["d"]})
    audit.record(OTHER_TENANT_ID, "user-9", "login")

    events = audit.list_events(DEFAULT_TENANT_ID)

    assert [event.action for event in events] == ["query", "login"]
    assert events[0].details == {"retrieved_document_ids": ["d"]}
    assert events[1].outcome == "success"
    assert [event.action for event in audit.list_events(DEFAULT_TENANT_ID, action="login")] == [
        "login"
    ]
    assert len(audit.list_events(DEFAULT_TENANT_ID, limit=1)) == 1
    assert [event.actor_user_id for event in audit.list_events(OTHER_TENANT_ID)] == ["user-9"]


def test_an_event_carries_the_request_id(audit):
    audit.record(DEFAULT_TENANT_ID, None, "document.purge")
    token = request_id_var.set("req-0123456789")
    try:
        audit.record(DEFAULT_TENANT_ID, "user-1", "query")
    finally:
        request_id_var.reset(token)

    newest, oldest = audit.list_events(DEFAULT_TENANT_ID)
    assert (newest.request_id, oldest.request_id) == ("req-0123456789", None)


def test_bad_values_are_refused_or_cut(audit):
    with pytest.raises(ValueError, match="outcome"):
        audit.record(DEFAULT_TENANT_ID, "user-1", "login", outcome="maybe")

    audit.record(DEFAULT_TENANT_ID, "u", "document.read", resource_id="x" * 500, outcome="denied")
    assert audit.list_events(DEFAULT_TENANT_ID)[0].resource_id == "x" * 120


# Insert-only, enforced by the database itself (threat model R1), even for the table owner.
def test_events_cannot_be_changed_or_deleted(audit, database_engine):
    audit.record(DEFAULT_TENANT_ID, "user-1", "login")
    statements = ["UPDATE audit_events SET outcome = 'failure'", "DELETE FROM audit_events"]
    if database_engine.dialect.name == "postgresql":
        statements.append("TRUNCATE audit_events")
    for statement in statements:
        with pytest.raises(DBAPIError, match="insert-only"):
            with database_engine.begin() as connection:
                connection.execute(text(statement))

    assert [event.outcome for event in audit.list_events(DEFAULT_TENANT_ID)] == ["success"]
