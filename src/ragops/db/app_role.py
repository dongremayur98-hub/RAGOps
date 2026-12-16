"""The PostgreSQL role the app connects as (M5.3), so Row-Level Security applies to it.

Row-Level Security never filters a superuser or a role with BYPASSRLS, and binds the
tables' owner only because migration 0005 forces it. So the app connects as a role of its
own: it owns no table, is not a superuser and has no BYPASSRLS. It may read and change rows,
never the schema; migrations run as the owner.

Once, as the database owner (an administrator's job):

    CREATE ROLE ragops_app LOGIN PASSWORD '...';
    uv run python -m ragops.db.app_role ragops_app | psql "<owner's database URL>"

then point RAGOPS_DATABASE_URL at ragops_app. The default privileges cover tables that
later migrations (run by the same owner) create. Run the statements again after migrating
to a newer schema: they are safe to repeat, and they take UPDATE and DELETE on the audit log
(migration 0006) back from the role, which the default privileges would have given it.
"""

import argparse
import re

# A plain lowercase identifier, so the name can be put into SQL safely.
_ROLE_NAME = re.compile(r"[a-z_][a-z0-9_]{0,62}")


# The statements that let the role read and change rows of every table, but only read the
# schema version and only add to the audit log. Raises ValueError for a name that isn't a
# plain identifier.
def grant_statements(role: str) -> list[str]:
    if not _ROLE_NAME.fullmatch(role):
        raise ValueError(f"{role!r} is not a plain lowercase role name")
    return [
        f"GRANT USAGE ON SCHEMA public TO {role}",
        f"GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {role}",
        f"REVOKE INSERT, UPDATE, DELETE ON alembic_version FROM {role}",
        f"REVOKE UPDATE, DELETE, TRUNCATE ON audit_events FROM {role}",
        f"GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {role}",
        "ALTER DEFAULT PRIVILEGES IN SCHEMA public"
        f" GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO {role}",
        f"ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT USAGE, SELECT ON SEQUENCES TO {role}",
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print the grants for the app's role.")
    parser.add_argument("role", help="the role the app connects as, e.g. ragops_app")
    arguments = parser.parse_args(argv)
    for statement in grant_statements(arguments.role):
        print(f"{statement};")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
