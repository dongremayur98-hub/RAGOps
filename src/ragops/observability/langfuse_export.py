"""Sends a summary of each question's trace to Langfuse Cloud (M8.2, ADR-0009).

The local JSONL trace stays the source of truth. After each record is written, this exporter
sends a reviewed subset of it: ids, timings, token counts, cost, scores, model and prompt
versions. Never any question, answer or document text. Two layers keep it so:
1. safe_trace_metadata copies only fields on an allowlist, so a field added to the trace
   record later is NOT exported until someone reviews it and adds it here.
2. mask() runs inside the Langfuse SDK on whatever is attached to an observation, and
   redacts personal data and cuts long strings, in case text ever slips through.
Langfuse is built on OpenTelemetry; this file is the only one that imports it.
"""

import logging

from ragops.config import Settings
from ragops.redaction import redact_pii

logger = logging.getLogger(__name__)

MAX_MASKED_STRING_CHARS = 200

# Trace-record fields that are safe to send: ids, hashes, numbers, model codes and versions.
SAFE_FIELDS = (
    "question_sha256",
    "question_length",
    "question_rewritten",
    "retrieval_strategy",
    "reranker",
    "query_transform",
    "context_expansion",
    "route",
    "answer_found",
    "abstain_reason",
    "prompt_version",
    "query_prompt_version",
    "generation_model",
    "embedding_model",
)


# Hides what must not leave this machine, whatever the SDK is given: strings are redacted and
# cut short, numbers and booleans pass, containers are masked item by item. The SDK calls it
# with keyword arguments, and substitutes a fixed value if it raises.
def mask(*, data, **_ignored):
    if isinstance(data, str):
        return redact_pii(data)[:MAX_MASKED_STRING_CHARS]
    if isinstance(data, dict):
        return {key: mask(data=value) for key, value in data.items()}
    if isinstance(data, list | tuple):
        return [mask(data=value) for value in data]
    return data


# The reviewed subset of a trace record that goes to Langfuse as observation metadata.
def safe_trace_metadata(record: dict) -> dict:
    metadata = {}
    for field in SAFE_FIELDS:
        if field in record:
            metadata[field] = record[field]
    metadata["retrieved_count"] = len(record.get("retrieved", []))
    metadata["cited_count"] = len(record.get("cited_chunk_ids", []))
    metadata["citation_problem_count"] = len(record.get("citation_problems", []))
    metadata["stage_seconds"] = dict(record.get("stage_seconds", {}))
    return metadata


class LangfuseExporter:
    """Turns one trace record into a Langfuse trace, a generation with cost, and scores."""

    def __init__(self, client):
        self.client = client

    # Sends one question. Called by TraceWriter after the local record is written.
    # propagate_attributes puts the user, tenant and route on the trace, so Langfuse's
    # dashboards can filter and group by them (cost per tenant per day).
    def __call__(self, record: dict) -> None:
        from langfuse import propagate_attributes

        trace_id = record["trace_id"]
        with propagate_attributes(
            user_id=str(record.get("user_id", "")) or None,
            trace_name="ask",
            tags=[str(record.get("route", "single_pass"))],
            metadata={"tenant_id": str(record.get("tenant_id", ""))},
        ):
            with self.client.start_as_current_observation(
                trace_context={"trace_id": trace_id},
                name="ask",
                as_type="span",
                metadata=safe_trace_metadata(record),
            ):
                with self.client.start_as_current_observation(
                    name="answer",
                    as_type="generation",
                    model=record.get("generation_model"),
                    usage_details={
                        "input": record.get("input_tokens", 0),
                        "output": record.get("output_tokens", 0),
                    },
                    cost_details={"total": record.get("cost_usd", 0.0)},
                    metadata={"prompt_version": record.get("prompt_version")},
                ):
                    pass
        total_seconds = sum(record.get("stage_seconds", {}).values())
        self.score(trace_id, "latency_seconds", total_seconds)
        self.score(trace_id, "answer_found", 1.0 if record.get("answer_found") else 0.0)

    # Attaches a numeric score to a trace; Langfuse draws latency and quality charts from them.
    def score(self, trace_id: str, name: str, value: float) -> None:
        self.client.create_score(trace_id=trace_id, name=name, value=value, data_type="NUMERIC")


# The exporter for these settings, or None when no Langfuse keys are set (the default: nothing
# leaves this machine). The SDK is imported here, so it loads only when it is used.
def build_exporter(settings: Settings) -> LangfuseExporter | None:
    if settings.langfuse_public_key is None or settings.langfuse_secret_key is None:
        return None
    from langfuse import Langfuse

    client = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        base_url=settings.langfuse_base_url,
        environment=settings.langfuse_environment,
        mask=mask,
    )
    return LangfuseExporter(client)
