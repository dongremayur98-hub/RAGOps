"""Tests for the Langfuse export: what is sent, masking, and that a failure never breaks answers."""

import json
from contextlib import contextmanager

import pytest
from pydantic import ValidationError

from ragops.config import Settings
from ragops.logging_setup import TraceWriter
from ragops.observability.langfuse_export import (
    LangfuseExporter,
    build_exporter,
    mask,
    safe_trace_metadata,
)

RECORD = {
    "trace_id": "a" * 32,
    "time": "2026-12-16T10:00:00+00:00",
    "tenant_id": "tenant-1",
    "user_id": "user-1",
    "question_sha256": "f" * 64,
    "question_length": 31,
    "question_masked": "What is Jane Doe's SSN 123-45-6789?",  # text: must never be sent
    "document_filter": ["doc-1"],
    "retrieval_strategy": "vector",
    "route": "single_pass",
    "retrieved": [{"chunk_id": "doc-1:1:0", "similarity": 0.8}],
    "answer_found": True,
    "abstain_reason": None,
    "citation_problems": [],
    "prompt_version": "answer-v1",
    "generation_model": "gemini-3.5-flash-lite",
    "input_tokens": 120,
    "output_tokens": 30,
    "cost_usd": 0.0004,
    "stage_seconds": {"embed_query": 0.1, "answer": 0.9},
    "injection_signals": {"count": 0},
    "some_future_field": "free text that nobody reviewed",
}


class FakeClient:
    """Records what the exporter sends, like a Langfuse client with the network cut."""

    def __init__(self, fail=False):
        self.observations = []
        self.scores = []
        self.fail = fail

    @contextmanager
    def start_as_current_observation(self, **arguments):
        if self.fail:
            raise ConnectionError("langfuse is down")
        self.observations.append(arguments)
        yield self

    def create_score(self, **arguments):
        self.scores.append(arguments)


def sent_values(client):
    return json.dumps([client.observations, client.scores], default=str)


# Only reviewed fields are sent: a new field in the trace record is not exported by accident.
def test_metadata_holds_only_allowlisted_fields_and_never_question_text():
    metadata = safe_trace_metadata(RECORD)

    assert "question_masked" not in metadata
    assert "some_future_field" not in metadata
    assert metadata["question_length"] == 31
    assert metadata["retrieval_strategy"] == "vector"
    assert metadata["retrieved_count"] == 1


def test_export_sends_a_trace_a_generation_with_cost_and_scores_but_no_text():
    client = FakeClient()

    LangfuseExporter(client)(RECORD)

    root, generation = client.observations
    assert root["trace_context"] == {"trace_id": "a" * 32}
    assert generation["as_type"] == "generation"
    assert generation["model"] == "gemini-3.5-flash-lite"
    assert generation["usage_details"] == {"input": 120, "output": 30}
    assert generation["cost_details"] == {"total": 0.0004}
    scores = {score["name"]: score["value"] for score in client.scores}
    assert scores == {"latency_seconds": pytest.approx(1.0), "answer_found": 1.0}
    assert all(score["trace_id"] == "a" * 32 for score in client.scores)
    everything = sent_values(client)
    assert "Jane Doe" not in everything and "123-45-6789" not in everything
    assert "free text that nobody reviewed" not in everything


# The second layer: if text ever reaches the SDK, mask() redacts or hides it.
def test_mask_redacts_personal_data_and_shortens_long_text():
    assert mask(data="SSN 123-45-6789") == "SSN [SSN]"
    assert len(mask(data="x" * 5000)) <= 200
    assert mask(data={"a": [1, 2.5, True, None], "b": "ok"}) == {
        "a": [1, 2.5, True, None],
        "b": "ok",
    }


def test_trace_writer_exports_after_writing_and_survives_a_failing_exporter(tmp_path):
    seen = []

    def failing_exporter(record):
        raise ConnectionError("langfuse is down")

    writer = TraceWriter(tmp_path, exporters=[failing_exporter, seen.append])

    writer.write({"trace_id": "t1"})

    assert seen == [{"trace_id": "t1"}]  # the next exporter still ran
    assert len(list(tmp_path.glob("*.jsonl"))) == 1  # the local record is the source of truth


def test_a_client_that_fails_does_not_raise_out_of_the_exporter_when_run_by_the_writer(tmp_path):
    writer = TraceWriter(tmp_path, exporters=[LangfuseExporter(FakeClient(fail=True))])

    writer.write(RECORD)  # must not raise

    assert len(list(tmp_path.glob("*.jsonl"))) == 1


def test_no_keys_means_no_exporter():
    assert build_exporter(Settings(_env_file=None, gemini_api_key="fake-key")) is None


def test_langfuse_keys_must_be_set_together():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, gemini_api_key="fake-key", langfuse_public_key="pk-lf-1")
