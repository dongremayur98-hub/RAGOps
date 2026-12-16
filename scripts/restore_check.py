"""Proves a PostgreSQL backup restores: dumps the database, restores the dump into a throwaway
database on the same server, and compares rows, schema, pgvector and row-level security.

    uv run python scripts/restore_check.py                 # RAGOPS_DATABASE_URL from .env
    uv run python scripts/restore_check.py --keep-dump backup.dump

Needs pg_dump and pg_restore (version 17 or newer for a 17 server) on PATH, and the right to
CREATE DATABASE. Makes no API calls. Exit status 0 = the restore is complete, 1 = it is not,
2 = it could not be tried. Run it after every migration and before each release; see
docs/runbook.md. --keep-dump keeps the dump file: it holds ALL document text, so guard it.
"""

import argparse
import sys
from pathlib import Path

from ragops.db.engine import DatabaseSettings
from ragops.db.restore_check import RestoreCheckError, check_restore


def main() -> int:
    parser = argparse.ArgumentParser(description="Check that a database backup restores.")
    parser.add_argument("--keep-dump", type=Path, help="also keep the dump at this path")
    arguments = parser.parse_args()

    url = DatabaseSettings().database_url
    if url is None or not url.get_secret_value().startswith("postgresql"):
        print("RAGOPS_DATABASE_URL must be a PostgreSQL URL.", file=sys.stderr)
        return 2
    try:
        problems, counts = check_restore(url.get_secret_value(), keep_dump=arguments.keep_dump)
    except (RestoreCheckError, OSError) as error:
        print(f"Could not check the restore: {error}", file=sys.stderr)
        return 2

    for table, count in sorted(counts.items()):
        print(f"  {table}: {count} rows")
    if problems:
        print("\nRESTORE CHECK: FAILED")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("\nRESTORE CHECK: PASSED (every table, the schema, pgvector and row-level security)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
