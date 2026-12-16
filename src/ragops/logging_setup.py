"""JSON log lines and per-question trace records (ADR-0009: JSONL now, Langfuse in P8).

Every log line is one JSON object with the current trace id, so all lines of one question
can be found together. Never log document text, questions in full, or secrets.
"""

import json
import logging
from collections.abc import Callable
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger(__name__)

# The trace id of the question being answered. A ContextVar keeps it separate per thread,
# so two Streamlit sessions answering at once never mix their ids.
trace_id_var: ContextVar[str] = ContextVar("trace_id", default="-")
# The id of the API request being served (its X-Request-ID), set by the API's middleware;
# "-" outside a request (scripts, the worker). Log lines and audit events carry it.
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


class JsonFormatter(logging.Formatter):
    """Formats a log record as one line of JSON. Extra values go in record.fields (a dict)."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "trace_id": trace_id_var.get(),
            "request_id": request_id_var.get(),
        }
        entry.update(getattr(record, "fields", {}))
        if record.exc_info:
            entry["error_type"] = record.exc_info[0].__name__
        return json.dumps(entry)


# Sends RAGOps' own log lines (the "ragops" logger) to stderr as JSON. Libraries' loggers
# are left alone.
def configure_logging(level: str = "INFO") -> None:
    logger = logging.getLogger("ragops")
    logger.setLevel(level)
    if not any(isinstance(h.formatter, JsonFormatter) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)


# The current time in UTC; tests pass their own clock instead.
def _utc_now() -> datetime:
    return datetime.now(UTC)


class TraceWriter:
    """Appends one JSON line per question to <folder>/<UTC date>.jsonl, then hands the record
    to each exporter (Langfuse, M8.2)."""

    def __init__(
        self,
        folder: Path,
        now: Callable[[], datetime] = _utc_now,
        exporters: list[Callable[[dict], None]] | None = None,
    ):
        self.folder = folder
        self.now = now
        self.exporters = exporters or []

    # Writes one trace record. The caller decides what goes in; it must hold no document
    # text, no full question and no secrets.
    def write(self, record: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{self.now().date().isoformat()}.jsonl"
        with open(path, "a", encoding="utf-8") as trace_file:
            trace_file.write(json.dumps(record) + "\n")
        # The local record is the source of truth. A tracing outage must never fail an answer,
        # so an exporter's error is logged (its class only) and the next exporter still runs.
        for export in self.exporters:
            try:
                export(record)
            except Exception as error:
                logger.warning(
                    "trace export failed", extra={"fields": {"error": type(error).__name__}}
                )
