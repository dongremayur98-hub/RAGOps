"""Tests for the usage ledger: the persistent record of API calls, tokens and estimated cost."""

from datetime import UTC, datetime

import pytest

from ragops.storage.usage_ledger import LimitReached, UsageLedger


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


# M8.3: spend is kept per tenant, so one tenant's usage cannot use up another's budget.
def test_spent_today_can_be_asked_for_one_tenant(tmp_path):
    ledger, _ = make_ledger(tmp_path / "usage.sqlite3", datetime(2026, 12, 15, 9, 0, tzinfo=UTC))

    ledger.record("generation", "m", 10, 5, 0.30, tenant_id="tenant-a")
    ledger.record("generation", "m", 10, 5, 0.20, tenant_id="tenant-b")
    ledger.record("embedding", "m", 10, 0, 0.10)  # no tenant: an old row or a script

    assert ledger.spent_today_usd() == pytest.approx(0.60)  # the global budget counts all
    assert ledger.spent_today_usd("tenant-a") == pytest.approx(0.30)
    assert ledger.spent_today_usd("tenant-b") == pytest.approx(0.20)


# A ledger file written before M8.3 has no tenant column; opening it adds the column.
def test_an_old_ledger_file_gains_the_tenant_column(tmp_path):
    import sqlite3

    path = tmp_path / "usage.sqlite3"
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE api_calls (id INTEGER PRIMARY KEY, called_at TEXT NOT NULL,"
        " day TEXT NOT NULL, kind TEXT NOT NULL, model TEXT NOT NULL,"
        " input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL, cost_usd REAL NOT NULL)"
    )
    connection.execute(
        "INSERT INTO api_calls (called_at, day, kind, model, input_tokens, output_tokens, cost_usd)"
        " VALUES ('2026-12-15T08:00:00+00:00', '2026-12-15', 'embedding', 'm', 1, 0, 0.40)"
    )
    connection.commit()
    connection.close()

    ledger, _ = make_ledger(path, datetime(2026, 12, 15, 9, 0, tzinfo=UTC))
    ledger.record("generation", "m", 1, 1, 0.10, tenant_id="tenant-a")

    assert ledger.spent_today_usd() == pytest.approx(0.50)  # the old row still counts
    assert ledger.spent_today_usd("tenant-a") == pytest.approx(0.10)


# A call that has been reserved but not finished must count against the cap, so two requests
# arriving together cannot both pass the same check (finding 3 of the repo audit).
def test_a_reserved_call_counts_against_the_call_cap(tmp_path):
    ledger, _ = make_ledger(tmp_path / "usage.sqlite3", datetime(2026, 12, 15, 9, 0, tzinfo=UTC))

    ledger.reserve("generation", 0.01, max_calls=1)
    with pytest.raises(LimitReached) as refused:
        ledger.reserve("generation", 0.01, max_calls=1)

    assert refused.value.limit == "calls"
    assert refused.value.allowed == 1


def test_a_reserved_estimate_counts_against_the_daily_and_tenant_budgets(tmp_path):
    ledger, _ = make_ledger(tmp_path / "usage.sqlite3", datetime(2026, 12, 15, 9, 0, tzinfo=UTC))

    ledger.reserve("generation", 0.6, tenant_id="a", daily_budget=1.0, tenant_budget=0.5)
    with pytest.raises(LimitReached) as tenant_refused:
        ledger.reserve("generation", 0.1, tenant_id="a", daily_budget=1.0, tenant_budget=0.5)
    ledger.reserve("generation", 0.6, tenant_id="b", daily_budget=1.0, tenant_budget=0.5)
    with pytest.raises(LimitReached) as daily_refused:
        ledger.reserve("generation", 0.1, tenant_id="c", daily_budget=1.0, tenant_budget=0.5)

    assert tenant_refused.value.limit == "tenant_budget"
    assert daily_refused.value.limit == "daily_budget"


# Settling swaps the estimate for the real numbers; releasing gives the place back.
def test_settle_replaces_the_estimate_and_release_removes_it(tmp_path):
    ledger, _ = make_ledger(tmp_path / "usage.sqlite3", datetime(2026, 12, 15, 9, 0, tzinfo=UTC))

    settled = ledger.reserve("generation", 0.5)
    released = ledger.reserve("generation", 0.4)
    assert ledger.spent_today_usd() == pytest.approx(0.9)

    ledger.settle(settled, "m", 10, 5, 0.02)
    ledger.release(released)

    assert ledger.spent_today_usd() == pytest.approx(0.02)
    assert ledger.calls_today("generation") == 1


# A process that died between reserve and settle must not hold its place for the whole day.
def test_an_old_reservation_stops_counting(tmp_path):
    ledger, current_time = make_ledger(
        tmp_path / "usage.sqlite3", datetime(2026, 12, 15, 9, 0, tzinfo=UTC)
    )
    ledger.reserve("generation", 0.5)

    current_time[0] = datetime(2026, 12, 15, 10, 1, tzinfo=UTC)

    assert ledger.spent_today_usd() == 0.0
    assert ledger.calls_today("generation") == 0


# Many threads reserving at once: exactly the allowed number get in.
def test_parallel_reservations_never_pass_the_cap(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    ledger, _ = make_ledger(tmp_path / "usage.sqlite3", datetime(2026, 12, 15, 9, 0, tzinfo=UTC))

    def try_reserve(_):
        try:
            ledger.reserve("generation", 0.0, max_calls=5)
            return True
        except LimitReached:
            return False

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(try_reserve, range(40)))

    assert results.count(True) == 5
