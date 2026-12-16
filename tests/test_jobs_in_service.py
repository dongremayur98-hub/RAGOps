"""RagService with the job queue (M4.3): uploads queued for a worker, new document versions
switched atomically, and deletes that hide at once and purge in a job. Real storage, fake
Gemini parts (the fake_service fixture)."""

import threading
from datetime import timedelta

import pytest
from sqlalchemy import update
from sqlalchemy.orm import Session

from ragops.auth.access import operator_access
from ragops.db.tables import IngestionJob, utc_now
from ragops.ingestion.pipeline import IngestionError
from ragops.models import Chunk, version_id_of
from ragops.worker import run_worker

OPERATOR = operator_access()

OLD_TEXT = "Employees accrue annual leave every month."
NEW_TEXT = "Employees accrue annual leave every two weeks from 2027."


def test_an_upload_is_queued_and_a_worker_ingests_it(fake_service, make_pdf):
    submission = fake_service.submit(OPERATOR, make_pdf([OLD_TEXT]), "leave.pdf")

    assert submission.created is True
    assert submission.record.status == "uploaded"
    assert submission.job.status == "queued"
    assert fake_service.retrieve(OPERATOR, OLD_TEXT)[0] == []  # nothing is searchable yet

    jobs_run = run_worker(
        fake_service, "worker-test", threading.Event(), poll_seconds=0.01, max_jobs=1
    )

    assert jobs_run == 1
    assert fake_service.jobs.get(submission.job.id).status == "succeeded"
    assert fake_service.list_documents(OPERATOR)[0].status == "ready"
    assert fake_service.retrieve(OPERATOR, OLD_TEXT)[0][0].text == OLD_TEXT


# The same file again gets no second job.
def test_a_ready_file_gets_no_new_job(fake_service, make_pdf):
    path = make_pdf([OLD_TEXT])
    fake_service.ingest(OPERATOR, path, "leave.pdf")

    again = fake_service.submit(OPERATOR, path, "leave.pdf")

    assert again.created is False
    assert again.job is None


# A failed job is retried by the queue and recorded with its error.
def test_a_worker_records_a_failure_for_a_retry(fake_service, make_pdf, fake_embedder):
    submission = fake_service.submit(OPERATOR, make_pdf([OLD_TEXT]), "leave.pdf")
    fake_embedder.error_to_raise = RuntimeError("quota exhausted")

    fake_service.run_next_job("worker-test")

    job = fake_service.jobs.get(submission.job.id)
    assert job.status == "queued"  # waits job_retry_seconds, then runs again
    assert job.last_error == "RuntimeError: quota exhausted"
    assert fake_service.list_documents(OPERATOR)[0].status == "failed"


# A new version is ingested next to the old one, then replaces it in one switch; the old
# version's chunks, file and row are removed.
def test_a_new_version_replaces_the_old_one(fake_service, make_pdf):
    first = fake_service.ingest(OPERATOR, make_pdf([OLD_TEXT], filename="v1.pdf"), "leave.pdf")
    document_id = first.record.id

    second = fake_service.ingest(
        OPERATOR, make_pdf([NEW_TEXT], filename="v2.pdf"), "leave-2027.pdf", document_id=document_id
    )

    record = second.record
    assert record.id == document_id
    assert record.version_no == 2
    assert record.version_id != document_id
    assert record.current_version_id == record.version_id
    assert record.status == "ready"
    assert fake_service.registry.version_ids(document_id) == [record.version_id]
    assert not fake_service.file_store.path_for(document_id).exists()
    assert fake_service.vector_index.count(document_id, document_id) == 0

    retrieved = fake_service.retrieve(OPERATOR, NEW_TEXT)[0]
    assert retrieved[0].text == NEW_TEXT
    assert version_id_of(retrieved[0].chunk_id) == record.version_id
    assert OLD_TEXT not in [chunk.text for chunk in retrieved]
    assert [document.version_no for document in fake_service.list_documents(OPERATOR)] == [2]


# Until the new version is ready, the old one keeps answering.
def test_the_old_version_answers_until_the_new_one_is_ready(fake_service, make_pdf):
    first = fake_service.ingest(OPERATOR, make_pdf([OLD_TEXT], filename="v1.pdf"), "leave.pdf")

    fake_service.submit(
        OPERATOR,
        make_pdf([NEW_TEXT], filename="v2.pdf"),
        "leave-2027.pdf",
        document_id=first.record.id,
    )

    assert fake_service.retrieve(OPERATOR, OLD_TEXT)[0][0].text == OLD_TEXT
    listed = fake_service.list_documents(OPERATOR)[0]
    assert listed.status == "uploaded"  # the newest version, still queued
    assert listed.current_version_id == first.record.id


def test_a_delete_hides_at_once_and_the_purge_job_removes_everything(fake_service, make_pdf):
    document_id = fake_service.ingest(OPERATOR, make_pdf([OLD_TEXT]), "leave.pdf").record.id

    job = fake_service.request_delete(OPERATOR, document_id)

    assert job.kind == "purge"
    assert fake_service.list_documents(OPERATOR) == []
    assert fake_service.registry.get(document_id).deleted_at is not None

    fake_service.run_next_job("worker-test")

    assert fake_service.jobs.get(job.id).status == "succeeded"
    assert fake_service.registry.get(document_id) is None
    assert fake_service.vector_index.count(document_id) == 0
    assert not fake_service.file_store.path_for(document_id).exists()


# Re-uploading a file whose document is being deleted is refused with a clear message.
def test_uploading_a_file_being_deleted_is_refused(fake_service, make_pdf):
    path = make_pdf([OLD_TEXT])
    document_id = fake_service.ingest(OPERATOR, path, "leave.pdf").record.id
    fake_service.request_delete(OPERATOR, document_id)

    with pytest.raises(IngestionError, match="being deleted"):
        fake_service.submit(OPERATOR, path, "leave.pdf")


# An ingest job whose document was deleted meanwhile has nothing left to do.
def test_an_ingest_job_for_a_deleted_document_does_nothing(fake_service, make_pdf, fake_embedder):
    submission = fake_service.submit(OPERATOR, make_pdf([OLD_TEXT]), "leave.pdf")
    fake_service.registry.soft_delete(submission.record.id)

    fake_service.run_next_job("worker-test")

    assert fake_service.jobs.get(submission.job.id).status == "succeeded"
    assert fake_embedder.calls == []


# A worker killed mid-ingestion leaves its version "indexing" with some chunks written. Once
# the lease runs out another worker retries it, and the version ends ready with no duplicates.
def test_a_worker_killed_mid_ingestion_is_retried_without_duplicates(fake_service, make_pdf):
    submission = fake_service.submit(OPERATOR, make_pdf([OLD_TEXT, NEW_TEXT]), "leave.pdf")
    version_id = submission.record.version_id
    fake_service.jobs.claim("worker-a")  # worker A starts, then dies without finishing
    for status in ("parsing", "chunking", "embedding", "indexing"):
        fake_service.registry.update_status(version_id, status)
    stray = Chunk(f"{version_id}:1:0", version_id, "leave.pdf", "x", 1, 0, OLD_TEXT)
    fake_service.vector_index.upsert([stray], [[1.0] + [0.0] * 767], tenant_id=OPERATOR.tenant_id)
    with Session(fake_service.registry.engine) as session, session.begin():
        session.execute(
            update(IngestionJob)
            .where(IngestionJob.id == submission.job.id)
            .values(locked_at=utc_now() - timedelta(seconds=3600))
        )

    fake_service.run_next_job("worker-b")

    record = fake_service.registry.get(submission.record.id)
    assert fake_service.jobs.get(submission.job.id).status == "succeeded"
    assert record.status == "ready"
    assert fake_service.vector_index.count(record.id) == record.chunk_count


# Uploading a file again while its ingestion is queued reuses that job.
def test_a_repeated_upload_reuses_the_queued_job(fake_service, make_pdf, fake_embedder):
    path = make_pdf([OLD_TEXT])
    fake_embedder.error_to_raise = RuntimeError("quota exhausted")
    first = fake_service.submit(OPERATOR, path, "leave.pdf")
    fake_service.run_next_job("worker-test")  # fails, queued again for a retry

    again = fake_service.submit(OPERATOR, path, "leave.pdf")

    assert again.job.id == first.job.id
