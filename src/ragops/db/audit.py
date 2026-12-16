"""The audit log (M5.4): one insert-only row per security-relevant action.

Recorded (threat model R1): uploads, delete requests and completed purges, sharing changes,
every question (the documents retrieved and cited, by id), refused document access, logins
(success and failure) and user and group administration. An event made while serving an
API request carries that request's id (X-Request-ID), so it can be matched with the
request's log lines.

Events hold ids, counts and flags only: never document text, questions, answers or email
addresses, so the log can be kept longer than the data it describes. Writing one fails
loudly: an action whose event can't be written is reported as failed, not done silently.
"""

import uuid

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from ragops.db.tables import AUDIT_OUTCOMES, AuditEvent, iso_utc, utc_now
from ragops.db.tenancy import tenant_scope
from ragops.logging_setup import request_id_var
from ragops.models import AuditRecord

MAX_LISTED_EVENTS = 1000
MAX_RESOURCE_ID_CHARS = 120


def _audit_record(event: AuditEvent) -> AuditRecord:
    return AuditRecord(
        id=event.id,
        tenant_id=event.tenant_id,
        actor_user_id=event.actor_user_id,
        action=event.action,
        resource_type=event.resource_type,
        resource_id=event.resource_id,
        outcome=event.outcome,
        request_id=event.request_id,
        details=dict(event.details),
        created_at=iso_utc(event.created_at),
    )


class AuditLog:
    """Writes audit events and lists them, always within one tenant."""

    def __init__(self, engine: Engine):
        self.engine = engine

    # Records one event of this tenant. actor_user_id is None for a worker or an unknown
    # user. details must hold ids, counts and flags only.
    def record(
        self,
        tenant_id: str,
        actor_user_id: str | None,
        action: str,
        *,
        outcome: str = "success",
        resource_type: str | None = None,
        resource_id: str | None = None,
        details: dict | None = None,
    ) -> None:
        if outcome not in AUDIT_OUTCOMES:
            raise ValueError(f"outcome must be one of {', '.join(AUDIT_OUTCOMES)}")
        request_id = request_id_var.get()
        event = AuditEvent(
            id=str(uuid.uuid4()),
            tenant_id=tenant_id,
            actor_user_id=actor_user_id,
            action=action,
            resource_type=resource_type,
            # An id from a URL can be anything a client sent; the column holds 120 characters.
            resource_id=None if resource_id is None else resource_id[:MAX_RESOURCE_ID_CHARS],
            outcome=outcome,
            request_id=None if request_id == "-" else request_id,
            details=details or {},
            created_at=utc_now(),
        )
        with tenant_scope(tenant_id), Session(self.engine) as session, session.begin():
            session.add(event)

    # The tenant's newest events first, at most limit; only one action's when given.
    def list_events(
        self, tenant_id: str, limit: int = 100, action: str | None = None
    ) -> list[AuditRecord]:
        statement = select(AuditEvent).where(AuditEvent.tenant_id == tenant_id)
        if action is not None:
            statement = statement.where(AuditEvent.action == action)
        statement = statement.order_by(AuditEvent.created_at.desc(), AuditEvent.id).limit(
            min(limit, MAX_LISTED_EVENTS)
        )
        with tenant_scope(tenant_id), Session(self.engine) as session:
            return [_audit_record(event) for event in session.scalars(statement).all()]
