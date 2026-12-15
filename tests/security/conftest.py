"""The security test harness (M5.1): canaries and the scanners that look for them.

A canary is a unique string, such as CANARY-tenant-b-3f2a91c4d7e0, planted in a document or a
question. A test then asserts that it never shows up where it must not: in logs, traces,
error bodies, or any response to someone who may not read its document. See
docs/threat-model.md, section 6.
"""

import json
import logging
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from ragops.logging_setup import JsonFormatter


# Makes unique canary strings. The label says where the canary was planted, so a failure
# message shows which path leaked.
@pytest.fixture
def make_canary():
    def make(label: str) -> str:
        return f"CANARY-{label}-{uuid.uuid4().hex[:12]}"

    return make


# Every string inside a JSON-like value (dicts, lists, strings), for scanning API responses.
def strings_in(value) -> list[str]:
    found = []
    if isinstance(value, str):
        found.append(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            found.extend(strings_in(key))
            found.extend(strings_in(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            found.extend(strings_in(item))
    return found


# Fails the test if any canary appears in any of the texts; says which canary and where.
def assert_no_canary(texts, canaries, where: str) -> None:
    for text in texts:
        for canary in canaries:
            assert canary not in text, f"{canary} leaked into {where}: {text[:200]!r}"


class LogScanner:
    """Collects every log record from every logger while a test runs."""

    def __init__(self, caplog):
        self.caplog = caplog
        caplog.set_level(logging.DEBUG)

    # Each record as our JSON formatter writes it, plus its plain message and extra values,
    # so a canary is found whichever handler would have printed it.
    def lines(self) -> list[str]:
        formatter = JsonFormatter()
        lines = []
        for record in self.caplog.records:
            lines.append(formatter.format(record))
            lines.append(record.getMessage())
            lines.append(json.dumps(getattr(record, "fields", {}), default=str))
        return lines

    def assert_clean(self, *canaries: str) -> None:
        assert self.caplog.records, "no log records were captured; is logging set up?"
        assert_no_canary(self.lines(), canaries, "the logs")


@pytest.fixture
def log_scanner(caplog):
    return LogScanner(caplog)


# Fails the test if a canary is in any trace file under the folder.
def assert_traces_clean(folder: Path, *canaries: str) -> None:
    texts = []
    for path in sorted(folder.glob("*.jsonl")):
        texts.append(path.read_text(encoding="utf-8"))
    assert texts, f"no trace files in {folder}"
    assert_no_canary(texts, canaries, "the traces")


# The scanners above, for tests: leaks.strings_in, leaks.assert_no_canary and
# leaks.assert_traces_clean (test files can't import conftest.py itself).
@pytest.fixture
def leaks():
    return SimpleNamespace(
        strings_in=strings_in,
        assert_no_canary=assert_no_canary,
        assert_traces_clean=assert_traces_clean,
    )
