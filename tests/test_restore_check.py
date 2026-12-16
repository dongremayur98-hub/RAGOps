"""Tests for the restore check (M8.4): the parts that need no database server."""

import pytest

from ragops.db.restore_check import (
    Snapshot,
    connection_arguments,
    find_problems,
)


def snapshot(**overrides):
    values = {
        "counts": {"documents": 3, "chunks": 40, "tenants": 1},
        "revision": "0008",
        "has_vector_extension": True,
        "row_security": {"documents": (True, True), "chunks": (True, True)},
        "indexes": {"chunks_embedding_hnsw"},
    }
    values.update(overrides)
    return Snapshot(**values)


def test_an_identical_restore_has_no_problems():
    assert find_problems(snapshot(), snapshot()) == []


def test_a_missing_row_is_reported_with_the_table_and_both_counts():
    restored = snapshot(counts={"documents": 3, "chunks": 39, "tenants": 1})

    problems = find_problems(snapshot(), restored)

    assert problems == ["chunks: 40 rows in the source, 39 after the restore"]


def test_a_missing_table_or_a_wrong_schema_revision_is_reported():
    restored = snapshot(counts={"documents": 3, "tenants": 1}, revision="0007")

    problems = find_problems(snapshot(), restored)

    assert "chunks: missing after the restore" in problems
    assert any("revision" in problem for problem in problems)


# A restore that quietly drops Row-Level Security would show every tenant's rows to the app.
def test_lost_row_level_security_is_reported():
    restored = snapshot(row_security={"documents": (True, False), "chunks": (True, True)})

    problems = find_problems(snapshot(), restored)

    assert problems == [
        "documents: row-level security (enabled, forced) is (True, False)"
        " after the restore, (True, True) in the source"
    ]


def test_a_lost_vector_extension_or_index_is_reported():
    restored = snapshot(has_vector_extension=False, indexes=set())

    problems = find_problems(snapshot(), restored)

    assert any("vector extension" in problem for problem in problems)
    assert any("chunks_embedding_hnsw" in problem for problem in problems)


# The password goes to pg_dump through the environment, never on the command line, where
# every local user could read it in the process list.
def test_connection_arguments_keep_the_password_out_of_the_command_line():
    url = "postgresql+psycopg://owner:s3cret@db.example.com:5433/ragops"

    arguments, environment = connection_arguments(url)

    assert arguments == ["--host", "db.example.com", "--port", "5433", "--username", "owner"]
    assert "s3cret" not in " ".join(arguments)
    assert environment["PGPASSWORD"] == "s3cret"


@pytest.mark.parametrize("url", ["sqlite:///x.db", "mysql://a@b/c"])
def test_only_postgresql_urls_are_accepted(url):
    with pytest.raises(ValueError, match="PostgreSQL"):
        connection_arguments(url)
