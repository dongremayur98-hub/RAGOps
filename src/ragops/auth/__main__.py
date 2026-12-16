"""Creates a user from the command line, such as the first admin (M5.2):

    uv run python -m ragops.auth create-user --email you@example.com --role admin

The password is asked for twice and never echoed or passed as an argument, so it stays out
of the shell history. Only the database settings are read, so no Gemini key is needed.
"""

import argparse
import getpass
import sys

from ragops.auth.passwords import WeakPasswordError
from ragops.db.engine import (
    DatabaseSettings,
    create_db_engine,
    prepare_database,
    resolve_database_url,
)
from ragops.db.tables import ROLES
from ragops.db.users import DuplicateNameError, UserRepository


# Asks for the password twice; returns None when the two don't match.
def ask_password() -> str | None:
    password = getpass.getpass("Password (at least 12 characters): ")
    if getpass.getpass("The same password again: ") != password:
        return None
    return password


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ragops.auth")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create-user", help="create a user who can log in")
    create.add_argument("--email", required=True)
    create.add_argument("--role", choices=ROLES, required=True)
    create.add_argument("--name", default="", help="display name (default: the email)")
    create.add_argument("--tenant", default="default", help="tenant slug (default: default)")
    arguments = parser.parse_args(argv)

    settings = DatabaseSettings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    engine = create_db_engine(resolve_database_url(settings.database_url, settings.data_dir))
    prepare_database(engine)
    users = UserRepository(engine)
    tenant_id = users.tenant_id_for_slug(arguments.tenant)
    if tenant_id is None:
        print(f"No tenant with the slug {arguments.tenant!r}.")
        return 1
    password = ask_password()
    if password is None:
        print("The passwords did not match; nothing was created.")
        return 1
    try:
        user = users.create_user(
            tenant_id, arguments.email, arguments.name, arguments.role, password
        )
    except (WeakPasswordError, DuplicateNameError) as error:
        print(f"Not created: {error}.")
        return 1
    print(f"Created {user.email} ({user.role}), id {user.id}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
