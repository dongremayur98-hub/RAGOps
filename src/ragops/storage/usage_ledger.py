"""The usage ledger: every paid API call, its tokens and its estimated cost, in one SQLite file.

The daily budget and the daily call caps are checked against this ledger. It lives on disk,
not in memory, so a restarted script or app still knows what was already spent today.
"Today" is the current UTC date.
"""

import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS api_calls (
    id INTEGER PRIMARY KEY,
    called_at TEXT NOT NULL,
    day TEXT NOT NULL,
    kind TEXT NOT NULL,
    model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS api_calls_by_day ON api_calls (day);
"""


# A reservation older than this is treated as abandoned (its process died before settling),
# so it stops counting. Longer than any call's timeout.
RESERVATION_LIFETIME = timedelta(hours=1)


class LimitReached(Exception):
    """A reservation was refused because a daily limit is already used up.

    limit is "tenant_budget", "daily_budget" or "calls"; used and allowed are in dollars or
    in calls.
    """

    def __init__(self, limit: str, used: float, allowed: float):
        super().__init__(f"{limit}: {used} of {allowed} used")
        self.limit = limit
        self.used = used
        self.allowed = allowed


# The current time in UTC; tests pass their own clock instead.
def _utc_now() -> datetime:
    return datetime.now(UTC)


class UsageLedger:
    """Records API calls and answers "how much was spent today?" and "how many calls today?"."""

    # Creates the database file, its folder and the table if they don't exist yet.
    def __init__(self, database_path: Path, now: Callable[[], datetime] = _utc_now):
        self.database_path = database_path
        self.now = now
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.executescript(_CREATE_TABLE_SQL)
            # A file written before M8.3 has no tenant column; its old rows count for nobody.
            columns = [row[1] for row in connection.execute("PRAGMA table_info(api_calls)")]
            if "tenant_id" not in columns:
                connection.execute("ALTER TABLE api_calls ADD COLUMN tenant_id TEXT")
            # A reservation (pending = 1) is a call that has been allowed but not finished.
            if "pending" not in columns:
                connection.execute("ALTER TABLE api_calls ADD COLUMN pending INTEGER DEFAULT 0")

    # Opens a short-lived connection for one operation, so no connection is shared between
    # threads (Streamlit runs each user session in its own thread).
    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database_path)

    # Today's date in UTC as text, for example "2026-12-15".
    def _today(self) -> str:
        return self.now().astimezone(UTC).date().isoformat()

    # Adds one API call. kind says what the call was for: "embedding", "generation", ...
    def record(
        self,
        kind: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        tenant_id: str | None = None,
    ) -> None:
        called_at = self.now().astimezone(UTC)
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "INSERT INTO api_calls"
                " (called_at, day, kind, model, input_tokens, output_tokens, cost_usd, tenant_id)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    called_at.isoformat(),
                    called_at.date().isoformat(),
                    kind,
                    model,
                    input_tokens,
                    output_tokens,
                    cost_usd,
                    tenant_id,
                ],
            )

    # The WHERE part that keeps today's finished calls and the reservations still alive, and the
    # values it needs.
    def _live_today(self) -> tuple[str, list]:
        oldest_live = (self.now().astimezone(UTC) - RESERVATION_LIFETIME).isoformat()
        return "day = ? AND (pending = 0 OR called_at > ?)", [self._today(), oldest_live]

    # The estimated cost of every call made today (UTC), in US dollars, reservations included;
    # of one tenant's calls only, when tenant_id is given.
    def spent_today_usd(self, tenant_id: str | None = None) -> float:
        with closing(self._connect()) as connection:
            return self._spent(connection, tenant_id)

    def _spent(self, connection: sqlite3.Connection, tenant_id: str | None) -> float:
        condition, arguments = self._live_today()
        sql = f"SELECT COALESCE(SUM(cost_usd), 0) FROM api_calls WHERE {condition}"
        if tenant_id is not None:
            sql += " AND tenant_id = ?"
            arguments.append(tenant_id)
        return float(connection.execute(sql, arguments).fetchone()[0])

    # How many calls of one kind were made today (UTC), reservations included.
    def calls_today(self, kind: str) -> int:
        with closing(self._connect()) as connection:
            return self._calls(connection, kind)

    def _calls(self, connection: sqlite3.Connection, kind: str) -> int:
        condition, arguments = self._live_today()
        sql = f"SELECT COUNT(*) FROM api_calls WHERE {condition} AND kind = ?"
        return int(connection.execute(sql, [*arguments, kind]).fetchone()[0])

    # Checks the limits and, in the same locked step, writes a placeholder row that holds the
    # call's estimated cost. Without this, requests arriving together all pass the same check
    # before any of them is recorded, and the cap is overshot by as many calls as run in
    # parallel. A limit counts as reached when today's total (reservations included) is at or
    # above it, so the last call may still cross it, as before. Returns the reservation's id:
    # call settle() with the real numbers, or release() if the call failed. A limit left as
    # None is not checked.
    def reserve(
        self,
        kind: str,
        estimated_cost_usd: float,
        tenant_id: str | None = None,
        *,
        daily_budget: float | None = None,
        tenant_budget: float | None = None,
        max_calls: int | None = None,
    ) -> int:
        called_at = self.now().astimezone(UTC)
        with closing(self._connect()) as connection:
            # BEGIN IMMEDIATE takes the write lock now, so a second process waits here.
            connection.isolation_level = None
            connection.execute("BEGIN IMMEDIATE")
            try:
                if tenant_id is not None and tenant_budget is not None:
                    tenant_spent = self._spent(connection, tenant_id)
                    if tenant_spent >= tenant_budget:
                        raise LimitReached("tenant_budget", tenant_spent, tenant_budget)
                if daily_budget is not None:
                    spent = self._spent(connection, None)
                    if spent >= daily_budget:
                        raise LimitReached("daily_budget", spent, daily_budget)
                if max_calls is not None:
                    calls = self._calls(connection, kind)
                    if calls >= max_calls:
                        raise LimitReached("calls", calls, max_calls)
                cursor = connection.execute(
                    "INSERT INTO api_calls (called_at, day, kind, model, input_tokens,"
                    " output_tokens, cost_usd, tenant_id, pending)"
                    " VALUES (?, ?, ?, '', 0, 0, ?, ?, 1)",
                    [
                        called_at.isoformat(),
                        called_at.date().isoformat(),
                        kind,
                        estimated_cost_usd,
                        tenant_id,
                    ],
                )
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise
            return int(cursor.lastrowid)

    # Turns a reservation into the finished call, with the real model, tokens and cost.
    def settle(
        self, reservation_id: int, model: str, input_tokens: int, output_tokens: int, cost: float
    ) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "UPDATE api_calls SET model = ?, input_tokens = ?, output_tokens = ?,"
                " cost_usd = ?, pending = 0 WHERE id = ?",
                [model, input_tokens, output_tokens, cost, reservation_id],
            )

    # Drops a reservation whose call failed before it was billed. A call already settled stays.
    def release(self, reservation_id: int) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "DELETE FROM api_calls WHERE id = ? AND pending = 1", [reservation_id]
            )
