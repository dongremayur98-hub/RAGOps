"""The job queue: ingestion and purge work, stored in the ingestion_jobs table (M4.3).

A worker claims the oldest job that is due, runs it, then marks it succeeded or failed.
- **Claiming is safe with many workers.** PostgreSQL locks the chosen row with
  FOR UPDATE SKIP LOCKED, so other workers skip to the next job instead of waiting. On both
  databases the claim is a conditional UPDATE that only matches if the job's attempt count is
  still the one that was read; if another worker got there first, nothing is claimed.
- **A lease** (locked_at) marks a running job. If a worker dies, its job is claimed again once
  the lease is older than lease_seconds.
- **Retries** wait longer each time (retry_seconds, then twice that, ...) until max_attempts;
  then the job stays failed with its last error.
"""

import uuid
from datetime import timedelta

from sqlalchemy import Engine, and_, or_, select, update
from sqlalchemy.orm import Session

from ragops.db.tables import IngestionJob, iso_utc, utc_now
from ragops.models import JobRecord

# Stored error messages are cut to this length; the full error is in the worker's log.
MAX_ERROR_CHARS = 2000


def _record(job: IngestionJob) -> JobRecord:
    return JobRecord(
        id=job.id,
        kind=job.kind,
        status=job.status,
        document_id=job.document_id,
        document_version_id=job.document_version_id,
        attempts=job.attempts,
        max_attempts=job.max_attempts,
        last_error=job.last_error,
        run_after=iso_utc(job.run_after),
        created_at=iso_utc(job.created_at),
        updated_at=iso_utc(job.updated_at),
        tenant_id=job.tenant_id,
    )


class JobNotFoundError(LookupError):
    """No job with this id is visible to the caller. The message is shown to users."""


class JobQueue:
    """Adds, claims and finishes jobs in the database."""

    # lease_seconds: how long a running job may go without finishing before another worker
    # may claim it. retry_seconds: the wait before the first retry; it doubles each time.
    def __init__(self, engine: Engine, lease_seconds: float, retry_seconds: float):
        self.engine = engine
        self.lease_seconds = lease_seconds
        self.retry_seconds = retry_seconds

    # Queues a job of this tenant's document that may run at once.
    def enqueue(
        self,
        kind: str,
        document_id: str,
        version_id: str | None,
        max_attempts: int,
        tenant_id: str,
    ) -> JobRecord:
        now = utc_now()
        job = IngestionJob(
            id=str(uuid.uuid4()),
            tenant_id=tenant_id,
            document_id=document_id,
            document_version_id=version_id,
            kind=kind,
            status="queued",
            attempts=0,
            max_attempts=max_attempts,
            run_after=now,
            created_at=now,
            updated_at=now,
        )
        with Session(self.engine) as session, session.begin():
            session.add(job)
            session.flush()
            return _record(job)

    # One job, or None if no job has this id.
    def get(self, job_id: str) -> JobRecord | None:
        with Session(self.engine) as session:
            job = session.get(IngestionJob, job_id)
            return None if job is None else _record(job)

    # The queued or running job for one version, or None.
    def active_for_version(self, version_id: str) -> JobRecord | None:
        with Session(self.engine) as session:
            job = session.scalar(
                select(IngestionJob)
                .where(
                    IngestionJob.document_version_id == version_id,
                    IngestionJob.status.in_(("queued", "running")),
                )
                .order_by(IngestionJob.created_at.desc())
                .limit(1)
            )
            return None if job is None else _record(job)

    # The jobs of one document, newest first.
    def for_document(self, document_id: str) -> list[JobRecord]:
        with Session(self.engine) as session:
            jobs = session.scalars(
                select(IngestionJob)
                .where(IngestionJob.document_id == document_id)
                .order_by(IngestionJob.created_at.desc())
            ).all()
            return [_record(job) for job in jobs]

    # Claims the oldest due job (or the job with job_id, if it is due) for worker_id and
    # returns it, running, with one more attempt counted. None when nothing can be claimed.
    def claim(self, worker_id: str, job_id: str | None = None) -> JobRecord | None:
        now = utc_now()
        lease_expired_before = now - timedelta(seconds=self.lease_seconds)
        claimable = or_(
            and_(IngestionJob.status == "queued", IngestionJob.run_after <= now),
            and_(
                IngestionJob.status == "running",
                IngestionJob.locked_at < lease_expired_before,
                IngestionJob.attempts < IngestionJob.max_attempts,
            ),
        )
        query = select(IngestionJob.id, IngestionJob.attempts).where(claimable)
        if job_id is not None:
            query = query.where(IngestionJob.id == job_id)
        query = (
            query.order_by(IngestionJob.run_after, IngestionJob.created_at)
            .limit(1)
            .with_for_update(skip_locked=True)  # PostgreSQL only; SQLite ignores it
        )
        with Session(self.engine) as session, session.begin():
            # A job whose worker died on its last attempt can't be retried: it fails here.
            session.execute(
                update(IngestionJob)
                .where(
                    IngestionJob.status == "running",
                    IngestionJob.locked_at < lease_expired_before,
                    IngestionJob.attempts >= IngestionJob.max_attempts,
                )
                .values(
                    status="failed",
                    last_error="the worker stopped before finishing the last attempt",
                    locked_by=None,
                    locked_at=None,
                    updated_at=now,
                )
            )
            candidate = session.execute(query).first()
            if candidate is None:
                return None
            result = session.execute(
                update(IngestionJob)
                .where(
                    IngestionJob.id == candidate.id,
                    IngestionJob.attempts == candidate.attempts,
                )
                .values(
                    status="running",
                    attempts=candidate.attempts + 1,
                    locked_by=worker_id,
                    locked_at=now,
                    updated_at=now,
                )
            )
            if result.rowcount != 1:
                return None  # another worker claimed it between the read and the update
            return _record(session.get(IngestionJob, candidate.id, populate_existing=True))

    # Marks a job this worker holds as succeeded.
    def succeed(self, job_id: str, worker_id: str) -> None:
        self._finish(job_id, worker_id, {"status": "succeeded", "last_error": None})

    # Records a failed attempt: the job is queued again after a growing wait, or stays failed
    # once it has used max_attempts. Returns the job as it is now.
    def fail(self, job_id: str, worker_id: str, error_message: str) -> JobRecord | None:
        job = self.get(job_id)
        if job is None:
            return None
        values = {"last_error": error_message[:MAX_ERROR_CHARS]}
        if job.attempts >= job.max_attempts:
            values["status"] = "failed"
        else:
            wait_seconds = self.retry_seconds * 2 ** (job.attempts - 1)
            values["status"] = "queued"
            values["run_after"] = utc_now() + timedelta(seconds=wait_seconds)
        self._finish(job_id, worker_id, values)
        return self.get(job_id)

    # Ends this worker's hold on a running job. If the lease was lost (another worker claimed
    # the job meanwhile), nothing changes: that worker's result counts.
    def _finish(self, job_id: str, worker_id: str, values: dict) -> None:
        with Session(self.engine) as session, session.begin():
            session.execute(
                update(IngestionJob)
                .where(
                    IngestionJob.id == job_id,
                    IngestionJob.status == "running",
                    IngestionJob.locked_by == worker_id,
                )
                .values(**values, locked_by=None, locked_at=None, updated_at=utc_now())
            )
