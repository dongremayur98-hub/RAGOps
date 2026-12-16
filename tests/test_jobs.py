"""Tests for ragops.db.jobs: claiming, finishing, retrying and taking over jobs.
They run on SQLite, and on PostgreSQL too when RAGOPS_TEST_DATABASE_URL is set (CI)."""

from datetime import timedelta

import pytest
from sqlalchemy import update
from sqlalchemy.orm import Session

from ragops.db.jobs import JobQueue
from ragops.db.tables import DEFAULT_TENANT_ID, IngestionJob, utc_now


@pytest.fixture
def queue(database_engine):
    return JobQueue(database_engine, lease_seconds=60, retry_seconds=30)


# Moves a job's times back, as if it had been queued or claimed that long ago.
def shift_back(engine, job_id, seconds, column):
    with Session(engine) as session, session.begin():
        session.execute(
            update(IngestionJob)
            .where(IngestionJob.id == job_id)
            .values({column: utc_now() - timedelta(seconds=seconds)})
        )


def test_a_queued_job_is_claimed_once_then_succeeds(queue):
    queued = queue.enqueue("ingest", "doc-1", "doc-1", max_attempts=3, tenant_id=DEFAULT_TENANT_ID)
    assert queued.status == "queued"
    assert queued.attempts == 0

    claimed = queue.claim("worker-a")
    assert claimed.id == queued.id
    assert claimed.status == "running"
    assert claimed.attempts == 1
    assert queue.claim("worker-b") is None  # a running job is not claimed twice

    queue.succeed(claimed.id, "worker-a")

    assert queue.get(claimed.id).status == "succeeded"
    assert queue.claim("worker-b") is None


def test_the_oldest_due_job_comes_first(queue, database_engine):
    first = queue.enqueue("ingest", "doc-1", "doc-1", max_attempts=3, tenant_id=DEFAULT_TENANT_ID)
    second = queue.enqueue("purge", "doc-2", None, max_attempts=3, tenant_id=DEFAULT_TENANT_ID)
    shift_back(database_engine, first.id, 5, "run_after")

    assert queue.claim("worker-a").id == first.id
    assert queue.claim("worker-a").id == second.id


def test_claim_by_id_takes_only_that_job(queue):
    queue.enqueue("ingest", "doc-1", "doc-1", max_attempts=3, tenant_id=DEFAULT_TENANT_ID)
    wanted = queue.enqueue("ingest", "doc-2", "doc-2", max_attempts=3, tenant_id=DEFAULT_TENANT_ID)

    claimed = queue.claim("inline", job_id=wanted.id)

    assert claimed.id == wanted.id
    assert queue.claim("inline", job_id=wanted.id) is None


# A failure is retried after a wait that doubles, then stays failed after max_attempts.
def test_failures_are_retried_with_a_growing_wait_then_fail(queue, database_engine):
    job = queue.enqueue("ingest", "doc-1", "doc-1", max_attempts=2, tenant_id=DEFAULT_TENANT_ID)

    claimed = queue.claim("worker-a")
    retried = queue.fail(claimed.id, "worker-a", "RuntimeError: quota exhausted")
    assert retried.status == "queued"
    assert retried.last_error == "RuntimeError: quota exhausted"
    assert retried.run_after > retried.updated_at  # waits about retry_seconds
    assert queue.claim("worker-a") is None  # not due yet

    shift_back(database_engine, job.id, 31, "run_after")
    claimed_again = queue.claim("worker-a")
    assert claimed_again.attempts == 2
    final = queue.fail(claimed_again.id, "worker-a", "RuntimeError: quota exhausted")

    assert final.status == "failed"
    assert queue.claim("worker-a") is None


# A worker that dies leaves its job running; once the lease is old, another worker takes it,
# and the first worker's late result no longer counts.
def test_an_expired_lease_is_taken_over(queue, database_engine):
    job = queue.enqueue("ingest", "doc-1", "doc-1", max_attempts=3, tenant_id=DEFAULT_TENANT_ID)
    queue.claim("worker-a")
    shift_back(database_engine, job.id, 61, "locked_at")

    taken = queue.claim("worker-b")
    assert taken.id == job.id
    assert taken.attempts == 2

    queue.fail(job.id, "worker-a", "late failure from the dead worker")
    assert queue.get(job.id).status == "running"
    queue.succeed(job.id, "worker-b")
    assert queue.get(job.id).status == "succeeded"


# A job whose worker died on its last attempt can't be retried: it is marked failed.
def test_an_expired_last_attempt_fails(queue, database_engine):
    job = queue.enqueue("ingest", "doc-1", "doc-1", max_attempts=1, tenant_id=DEFAULT_TENANT_ID)
    queue.claim("worker-a")
    shift_back(database_engine, job.id, 61, "locked_at")

    assert queue.claim("worker-b") is None

    failed = queue.get(job.id)
    assert failed.status == "failed"
    assert "worker stopped" in failed.last_error


def test_jobs_of_a_document_newest_first(queue, database_engine):
    first = queue.enqueue("ingest", "doc-1", "doc-1", max_attempts=3, tenant_id=DEFAULT_TENANT_ID)
    second = queue.enqueue("purge", "doc-1", None, max_attempts=3, tenant_id=DEFAULT_TENANT_ID)
    queue.enqueue("ingest", "doc-2", "doc-2", max_attempts=3, tenant_id=DEFAULT_TENANT_ID)
    shift_back(database_engine, first.id, 5, "created_at")

    assert [job.id for job in queue.for_document("doc-1")] == [second.id, first.id]
