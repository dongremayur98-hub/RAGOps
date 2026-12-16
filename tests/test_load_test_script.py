"""Tests for scripts/load_test.py: how it counts outcomes and refuses to spend by accident."""

import importlib.util
import subprocess
import sys
from pathlib import Path

from ragops.api_client import ApiError

SCRIPT_PATH = Path(__file__).parent.parent / "scripts" / "load_test.py"


# Loads the script as a module, since scripts/ is not a package. Its main() does not run.
def load_script():
    spec = importlib.util.spec_from_file_location("load_test", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeClient:
    def __init__(self, error=None):
        self.error = error

    def chat(self, question):
        if self.error is not None:
            raise self.error


def test_rate_limited_requests_are_counted_apart_from_real_errors():
    script = load_script()
    limited = ApiError(429, "rate_limited", "slow down", None)
    broken = ApiError(500, "internal_error", "boom", None)

    results = [
        script.one_request(FakeClient(), "q"),
        script.one_request(FakeClient(limited), "q"),
        script.one_request(FakeClient(broken), "q"),
        script.one_request(FakeClient(ConnectionError("down")), "q"),
    ]

    outcomes = [outcome for _seconds, outcome in results]
    assert outcomes == ["ok", "rate_limited", "error: internal_error", "error: ConnectionError"]


def test_summary_reports_percentiles_of_successful_requests_only():
    script = load_script()
    results = [(1.0, "ok"), (2.0, "ok"), (3.0, "ok"), (9.0, "rate_limited")]

    summary = script.summarize(results)

    assert summary["outcomes"] == {"ok": 3, "rate_limited": 1}
    assert (summary["p50"], summary["max"]) == (2.0, 3.0)


# Without --yes-spend nothing is sent, so a stray run cannot spend quota.
def test_the_script_refuses_to_run_without_yes_spend():
    command = [sys.executable, str(SCRIPT_PATH), "--email", "a@b.c", "--question", "q"]
    environment = {"RAGOPS_LOAD_TEST_PASSWORD": "x", "PATH": ""}

    result = subprocess.run(command, env=environment, capture_output=True, text=True)

    assert result.returncode == 2 and "--yes-spend" in result.stderr
