"""The usage ledger: every paid API call, its tokens and its estimated cost, in one SQLite file.

The daily budget and the daily call caps are checked against this ledger. It lives on disk,
not in memory, so a restarted script or app still knows what was already spent today.
"Today" is the current UTC date.
"""

import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime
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

    # The estimated cost of every call made today (UTC), in US dollars; of one tenant's calls
    # only, when tenant_id is given.
    def spent_today_usd(self, tenant_id: str | None = None) -> float:
        sql = "SELECT COALESCE(SUM(cost_usd), 0) FROM api_calls WHERE day = ?"
        arguments = [self._today()]
        if tenant_id is not None:
            sql += " AND tenant_id = ?"
            arguments.append(tenant_id)
        with closing(self._connect()) as connection:
            row = connection.execute(sql, arguments).fetchone()
        return float(row[0])

    # How many calls of one kind were made today (UTC).
    def calls_today(self, kind: str) -> int:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM api_calls WHERE day = ? AND kind = ?", [self._today(), kind]
            ).fetchone()
        return int(row[0])
