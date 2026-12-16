"""Tests for "python -m ragops.auth create-user": the first admin is made on the server."""

from ragops.auth import __main__ as auth_cli
from ragops.db.engine import create_db_engine
from ragops.db.tables import DEFAULT_TENANT_ID
from ragops.db.users import UserRepository


def test_create_user_asks_for_the_password_twice(tmp_path, monkeypatch):
    monkeypatch.setenv("RAGOPS_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("RAGOPS_DATABASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here
    answers = iter(["correct horse battery", "correct horse battery"])
    monkeypatch.setattr(auth_cli.getpass, "getpass", lambda _prompt: next(answers))

    exit_code = auth_cli.main(["create-user", "--email", "Admin@Example.com", "--role", "admin"])

    assert exit_code == 0
    users = UserRepository(create_db_engine(f"sqlite:///{tmp_path / 'ragops.sqlite3'}"))
    admin = users.authenticate(DEFAULT_TENANT_ID, "admin@example.com", "correct horse battery")
    assert admin.role == "admin"


def test_mismatched_passwords_create_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RAGOPS_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("RAGOPS_DATABASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)
    answers = iter(["correct horse battery", "another horse battery"])
    monkeypatch.setattr(auth_cli.getpass, "getpass", lambda _prompt: next(answers))

    assert auth_cli.main(["create-user", "--email", "a@example.com", "--role", "admin"]) == 1
    assert "did not match" in capsys.readouterr().out


def test_create_tenant(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RAGOPS_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("RAGOPS_DATABASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)

    assert auth_cli.main(["create-tenant", "--slug", "acme", "--name", "Acme Inc."]) == 0
    assert auth_cli.main(["create-tenant", "--slug", "acme"]) == 1
    assert auth_cli.main(["create-tenant", "--slug", "Not A Slug"]) == 1

    users = UserRepository(create_db_engine(f"sqlite:///{tmp_path / 'ragops.sqlite3'}"))
    assert users.tenant_id_for_slug("acme") is not None
    output = capsys.readouterr().out
    assert "taken" in output and "lowercase" in output
