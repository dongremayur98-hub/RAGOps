"""Which tenant the database work of this moment belongs to, for Row-Level Security (M5.3).

On PostgreSQL every tenant-scoped table has a policy that shows and accepts only rows whose
tenant_id equals the transaction's app.tenant_id setting (migration 0005). This module sets
that setting at the start of every ORM transaction, from a context variable:

    with tenant_scope(access.tenant_id):
        ...  # every Session transaction in here sees only this tenant's rows

RagService enters the scope from the caller's AccessContext; the worker enters it from the
job it claimed. Outside any scope the setting is empty, so a forgotten scope finds no rows
instead of every tenant's. worker_scope() lets the job queue see the jobs of every tenant,
which a worker needs to claim the next one; no other table allows it.

SQLite has no Row-Level Security: there the scope changes nothing, and the SQL filters in
the repositories are the only check (the local mode is single-machine).
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from sqlalchemy import event, text
from sqlalchemy.orm import Session

_current_tenant_id: ContextVar[str | None] = ContextVar("ragops_tenant_id", default=None)
_worker: ContextVar[bool] = ContextVar("ragops_worker", default=False)

# set_config(..., true) is SET LOCAL: it ends with the transaction, so a pooled connection
# never carries one request's tenant into the next.
_SET_SCOPE = text(
    "SELECT set_config('app.tenant_id', :tenant_id, true), set_config('app.worker', :worker, true)"
)


# Database work inside this block belongs to this tenant.
@contextmanager
def tenant_scope(tenant_id: str) -> Iterator[None]:
    token = _current_tenant_id.set(tenant_id)
    try:
        yield
    finally:
        _current_tenant_id.reset(token)


# Inside this block the job queue shows every tenant's jobs (only to claim the next one).
@contextmanager
def worker_scope() -> Iterator[None]:
    token = _worker.set(True)
    try:
        yield
    finally:
        _worker.reset(token)


def current_tenant_id() -> str | None:
    return _current_tenant_id.get()


# Runs at the start of every ORM transaction, on each connection it uses.
@event.listens_for(Session, "after_begin")
def _set_scope_on_postgres(_session, _transaction, connection) -> None:
    if connection.dialect.name != "postgresql":
        return
    connection.execute(
        _SET_SCOPE,
        {"tenant_id": _current_tenant_id.get() or "", "worker": "on" if _worker.get() else "off"},
    )
