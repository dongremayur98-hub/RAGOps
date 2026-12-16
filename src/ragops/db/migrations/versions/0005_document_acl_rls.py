"""Document owners and grants, and Row-Level Security on PostgreSQL (M5.3).

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-16

On PostgreSQL every table with a tenant_id gets Row-Level Security, enabled and forced (so
it binds the tables' owner too, though not a superuser). A row is visible, and may be
written, only when its tenant_id equals the transaction's app.tenant_id setting, which
db/tenancy.py sets. Without the setting nothing is visible. The job queue also opens to a
worker (app.worker = 'on'), which must see every tenant's jobs to claim the next one.
"""

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None

TENANT_TABLES = (
    "users",
    "groups",
    "user_groups",
    "documents",
    "document_versions",
    "document_acl",
    "conversations",
    "messages",
    "message_citations",
    "chunks",
)
THIS_TENANT = "tenant_id = current_setting('app.tenant_id', true)"
THIS_TENANT_OR_WORKER = f"{THIS_TENANT} OR current_setting('app.worker', true) = 'on'"


def upgrade() -> None:
    op.add_column("documents", sa.Column("owner_user_id", sa.String(36)))
    op.create_table(
        "document_acl",
        sa.Column(
            "document_id",
            sa.String(36),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("principal_type", sa.String(10), primary_key=True),
        sa.Column("principal_id", sa.String(36), primary_key=True),
        sa.Column("permission", sa.String(10), primary_key=True),
        sa.Column("tenant_id", sa.String(36), sa.ForeignKey("tenants.id"), nullable=False),
        sa.CheckConstraint(
            "principal_type IN ('user', 'group', 'tenant')", name="acl_principal_known"
        ),
        sa.CheckConstraint("permission IN ('read', 'write')", name="acl_permission_known"),
    )
    op.create_index(
        "acl_by_principal", "document_acl", ["tenant_id", "principal_type", "principal_id"]
    )
    if op.get_bind().dialect.name != "postgresql":
        return
    for table in TENANT_TABLES:
        _enable_row_level_security(table, THIS_TENANT)
    _enable_row_level_security("ingestion_jobs", THIS_TENANT_OR_WORKER)


# One policy for every command: rows are visible (USING) and writable (WITH CHECK) only
# within the condition.
def _enable_row_level_security(table: str, condition: str) -> None:
    op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
    op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
    op.execute(
        f"CREATE POLICY tenant_isolation ON {table} USING ({condition}) WITH CHECK ({condition})"
    )


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        for table in (*TENANT_TABLES, "ingestion_jobs"):
            if table == "document_acl":
                continue  # dropped below, with its policy
            op.execute(f"DROP POLICY IF EXISTS tenant_isolation ON {table}")
            op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
            op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
    op.drop_index("acl_by_principal", table_name="document_acl")
    op.drop_table("document_acl")
    op.drop_column("documents", "owner_user_id")
