"""Paused agent runs (M7.3 part 2, ADR-0028).

A row says: this user, in this tenant, has a run paused under this checkpoint thread, until
this time. Every read takes the caller's AccessContext and finds nothing for anybody else, or
for an expired row, so a stolen or stale id resumes nothing.
"""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session

from ragops.auth.access import AccessContext
from ragops.db.tables import PendingClarification, Tenant


@dataclass(frozen=True)
class ClarificationRecord:
    id: str
    thread_id: str
    conversation_id: str | None
    document_ids: list[str] | None
    expires_at: datetime


class ClarificationNotFoundError(LookupError):
    """No live paused question with this id belongs to this user."""


class ClarificationRepository:
    def __init__(self, engine: Engine):
        self.engine = engine

    # Records a paused run of this caller. Returns the row, with the id to give the client.
    def create(
        self,
        access: AccessContext,
        thread_id: str,
        conversation_id: str | None,
        document_ids: list[str] | None,
        now: datetime,
        ttl_minutes: int,
    ) -> ClarificationRecord:
        row = PendingClarification(
            id=str(uuid.uuid4()),
            tenant_id=access.tenant_id,
            user_id=access.user_id,
            conversation_id=conversation_id,
            document_ids=document_ids,
            thread_id=thread_id,
            created_at=now,
            expires_at=now + timedelta(minutes=ttl_minutes),
        )
        with Session(self.engine) as session, session.begin():
            session.add(row)
            session.flush()
            return _record(row)

    # This caller's live pause, or None (also for somebody else's id, or an expired one).
    def get(
        self, clarification_id: str, access: AccessContext, now: datetime
    ) -> ClarificationRecord | None:
        with Session(self.engine) as session:
            row = session.scalar(
                select(PendingClarification).where(
                    PendingClarification.id == clarification_id,
                    PendingClarification.user_id == access.user_id,
                    PendingClarification.tenant_id == access.tenant_id,
                )
            )
            if row is None or _aware(row.expires_at) <= now:
                return None
            return _record(row)

    # Removes one pause; returns its thread id (so its checkpoint can be removed), or None.
    def remove(self, clarification_id: str, access: AccessContext) -> str | None:
        with Session(self.engine) as session, session.begin():
            row = session.scalar(
                select(PendingClarification).where(
                    PendingClarification.id == clarification_id,
                    PendingClarification.user_id == access.user_id,
                    PendingClarification.tenant_id == access.tenant_id,
                )
            )
            if row is None:
                return None
            thread_id = row.thread_id
            session.execute(
                delete(PendingClarification).where(PendingClarification.id == clarification_id)
            )
            return thread_id

    # Removes one tenant's expired pauses (that tenant must be the one in scope) and
    # returns their thread ids.
    def remove_expired(self, tenant_id: str, now: datetime) -> list[str]:
        with Session(self.engine) as session, session.begin():
            rows = session.scalars(
                select(PendingClarification).where(
                    PendingClarification.tenant_id == tenant_id,
                    PendingClarification.expires_at <= now,
                )
            ).all()
            thread_ids = [row.thread_id for row in rows]
            for row in rows:
                session.delete(row)
            return thread_ids


# Every tenant's id, so a sweep can visit each in its own scope (the tenants table is not
# row-level secured).
def all_tenant_ids(engine: Engine) -> list[str]:
    with Session(engine) as session:
        return list(session.scalars(select(Tenant.id)))


# SQLite returns naive datetimes; they were stored as UTC.
def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def _record(row: PendingClarification) -> ClarificationRecord:
    return ClarificationRecord(
        id=row.id,
        thread_id=row.thread_id,
        conversation_id=row.conversation_id,
        document_ids=row.document_ids,
        expires_at=_aware(row.expires_at),
    )
