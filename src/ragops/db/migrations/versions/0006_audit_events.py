"""Audit events, insert-only (M5.4).

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-16

Triggers refuse every UPDATE and DELETE of audit_events (and TRUNCATE on PostgreSQL), so an
event, once written, stays as written; only dropping the table (a migration, run by the
owner) removes events. On PostgreSQL the table also gets Row-Level Security like every other
tenant table (migration 0005).
"""

import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None

THIS_TENANT = "tenant_id = current_setting('app.tenant_id', true)"
REFUSAL = "audit events are insert-only"


def upgrade() -> None:
    op.create_table(
        "audit_events",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("tenant_id", sa.String(36), sa.ForeignKey("tenants.id"), nullable=False),
        sa.Column("actor_user_id", sa.String(36)),
        sa.Column("action", sa.String(50), nullable=False),
        sa.Column("resource_type", sa.String(20)),
        sa.Column("resource_id", sa.String(120)),
        sa.Column("outcome", sa.String(10), nullable=False),
        sa.Column("request_id", sa.String(64)),
        sa.Column("details", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "outcome IN ('success', 'denied', 'failure')", name="audit_outcome_known"
        ),
    )
    op.create_index("audit_by_tenant", "audit_events", ["tenant_id", "created_at"])
    if op.get_bind().dialect.name != "postgresql":
        for command in ("UPDATE", "DELETE"):
            op.execute(
                f"CREATE TRIGGER audit_events_no_{command.lower()} BEFORE {command}"
                f" ON audit_events BEGIN SELECT RAISE(ABORT, '{REFUSAL}'); END"
            )
        return
    op.execute(
        "CREATE FUNCTION audit_events_insert_only() RETURNS trigger LANGUAGE plpgsql AS"
        f" $$ BEGIN RAISE EXCEPTION '{REFUSAL}'; END $$"
    )
    # FOR EACH STATEMENT: refused even when no row matches, and TRUNCATE needs it.
    op.execute(
        "CREATE TRIGGER audit_events_insert_only BEFORE UPDATE OR DELETE OR TRUNCATE"
        " ON audit_events FOR EACH STATEMENT EXECUTE FUNCTION audit_events_insert_only()"
    )
    op.execute("ALTER TABLE audit_events ENABLE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE audit_events FORCE ROW LEVEL SECURITY")
    op.execute(
        f"CREATE POLICY tenant_isolation ON audit_events USING ({THIS_TENANT})"
        f" WITH CHECK ({THIS_TENANT})"
    )


def downgrade() -> None:
    op.drop_index("audit_by_tenant", table_name="audit_events")
    op.drop_table("audit_events")  # its triggers and policy go with it
    if op.get_bind().dialect.name == "postgresql":
        op.execute("DROP FUNCTION IF EXISTS audit_events_insert_only()")
