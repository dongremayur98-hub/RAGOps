"""The ingestion worker: claims queued jobs (ingest, purge) and runs them (M4.4 adds the API
that queues them).

    uv run python -m ragops.worker

Several workers can run at once against PostgreSQL: each claim skips rows another worker has
locked. With Chroma (the local default) the API runs one worker thread in its own process
instead, because Chroma's files must not be written by two processes; this command refuses
to start then. Ctrl-C or SIGTERM stops it after the job in progress.
"""

import logging
import os
import signal
import socket
import sys
import threading
import time

from ragops.config import Settings
from ragops.logging_setup import configure_logging
from ragops.service import RagService, build_service

logger = logging.getLogger(__name__)

# How often an idle worker removes expired paused agent questions (ADR-0028).
PAUSE_SWEEP_SECONDS = 60


# A name for this worker, recorded on the jobs it claims: host and process id.
def worker_name() -> str:
    return f"{socket.gethostname()}:{os.getpid()}"


# Runs jobs until stop is set, or until max_jobs have run. When there is nothing to do it
# waits poll_seconds (waking at once if stop is set). Returns how many jobs it ran.
def run_worker(
    service: RagService,
    worker_id: str,
    stop: threading.Event,
    poll_seconds: float,
    max_jobs: int | None = None,
) -> int:
    jobs_run = 0
    next_sweep = 0.0
    while not stop.is_set():
        job = service.run_next_job(worker_id)
        if job is None:
            # Idle: remove expired paused questions of every tenant, once a minute.
            if time.monotonic() >= next_sweep:
                next_sweep = time.monotonic() + PAUSE_SWEEP_SECONDS
                try:
                    service.purge_all_expired_pauses()
                except Exception as error:  # a failed sweep must not stop the worker
                    logger.warning(
                        "pause sweep failed", extra={"fields": {"error": type(error).__name__}}
                    )
            stop.wait(poll_seconds)
            continue
        jobs_run += 1
        if max_jobs is not None and jobs_run >= max_jobs:
            break
    return jobs_run


# Starts run_worker on a background thread, for a process that also serves requests (the
# local API with Chroma). Set the returned event to stop it.
def start_worker_thread(service: RagService) -> tuple[threading.Thread, threading.Event]:
    stop = threading.Event()
    thread = threading.Thread(
        target=run_worker,
        args=(service, f"{worker_name()}:thread", stop, service.settings.worker_poll_seconds),
        name="ragops-worker",
        daemon=True,
    )
    thread.start()
    return thread, stop


def main() -> int:
    configure_logging()
    settings = Settings()
    if settings.vector_store == "chroma":
        print(
            "The worker runs as its own process only with vector_store = 'pgvector'. With"
            " Chroma, the API runs the worker in its own process (or ingest with the scripts)."
        )
        return 1
    service = build_service(settings)
    stop = threading.Event()

    # Stops after the job in progress, so no job is left half-done by a normal shutdown.
    def request_stop(signal_number, _frame):
        logger.info("worker stopping", extra={"fields": {"signal": signal_number}})
        stop.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    name = worker_name()
    logger.info("worker started", extra={"fields": {"worker": name}})
    jobs_run = run_worker(service, name, stop, settings.worker_poll_seconds)
    logger.info("worker stopped", extra={"fields": {"worker": name, "jobs_run": jobs_run}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
