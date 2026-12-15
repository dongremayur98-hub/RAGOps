"""Tests for the usage ledger: the persistent record of API calls, tokens and estimated cost."""

from datetime import UTC, datetime

import pytest

from ragops.storage.usage_ledger import UsageLedger


# Builds a ledger whose clock the test controls through the returned one-item list.
def make_ledger(database_path, start_time):
    current_time = [start_time]
    ledger = UsageLedger(database_path, now=lambda: current_time[0])
    return ledger, current_time


# The daily budget resets at midnight UTC, so spend from yesterday must not count today.
def test_spent_today_counts_only_the_current_utc_day(tmp_path):
    ledger, current_time = make_ledger(
        tmp_path / "usage.sqlite3", datetime(2026, 12, 14, 23, 59, tzinfo=UTC)
    )
    assert ledger.spent_today_usd() == 0.0

    ledger.record("embedding", "gemini-embedding-2", 1000, 0, 0.50)
    current_time[0] = datetime(2026, 12, 15, 0, 1, tzinfo=UTC)
    ledger.record("embedding", "gemini-embedding-2", 500, 0, 0.25)

    assert ledger.spent_today_usd() == pytest.approx(0.25)


# Call counts are kept per kind, because each kind has its own daily cap.
def test_calls_today_counts_each_kind_separately(tmp_path):
    ledger, _ = make_ledger(tmp_path / "usage.sqlite3", datetime(2026, 12, 15, 9, 0, tzinfo=UTC))

    ledger.record("embedding", "gemini-embedding-2", 10, 0, 0.0)
    ledger.record("embedding", "gemini-embedding-2", 10, 0, 0.0)
    ledger.record("generation", "gemini-3.5-flash-lite", 10, 5, 0.0)

    assert ledger.calls_today("embedding") == 2
    assert ledger.calls_today("generation") == 1
    assert ledger.calls_today("judge") == 0


# A restarted script or app must see what was already spent today.
def test_records_survive_reopening(tmp_path):
    database_path = tmp_path / "nested" / "usage.sqlite3"
    start_time = datetime(2026, 12, 15, 9, 0, tzinfo=UTC)
    ledger, _ = make_ledger(database_path, start_time)
    ledger.record("embedding", "gemini-embedding-2", 100, 0, 0.10)

    reopened, _ = make_ledger(database_path, start_time)

    assert reopened.spent_today_usd() == pytest.approx(0.10)
