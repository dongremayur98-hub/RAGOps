"""Tests for JSON logging: one JSON object per line, carrying the current trace id."""

import json
import logging

from ragops.logging_setup import JsonFormatter, trace_id_var


def test_log_line_is_json_with_the_trace_id():
    record = logging.LogRecord("ragops.service", logging.INFO, __file__, 1, "answered", None, None)
    record.fields = {"seconds": 1.5}
    token = trace_id_var.set("abc123")
    try:
        line = JsonFormatter().format(record)
    finally:
        trace_id_var.reset(token)

    entry = json.loads(line)
    assert entry["message"] == "answered"
    assert entry["level"] == "INFO"
    assert entry["trace_id"] == "abc123"
    assert entry["seconds"] == 1.5
