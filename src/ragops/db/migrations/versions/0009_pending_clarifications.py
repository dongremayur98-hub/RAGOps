"""Paused agent runs waiting for the user's reply (M7.3 part 2).

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-16

pending_clarifications maps a random clarification id to the checkpoint thread of a paused
run and to the user it belongs to. No text. On PostgreSQL the table gets Row-Level Security
like every tenant table (migration 0005). The checkpoint tables themselves are made by
`python -m ragops.agents.checkpoint setup`, not here.
"""

import sqlalchemy as sa
from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None

THIS_TENANT = "tenant_id = current_setting('app.tenant_id', true)"


def upgrade() -> None:
    op.create_table(
        "pending_clarifications",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("tenant_id", sa.String(36), sa.ForeignKey("tenants.id"), nullable=False),
        sa.Column("user_id", sa.String(36), nullable=False),
        sa.Column("conversation_id", sa.String(36), nullable=True),
        sa.Column("document_ids", sa.JSON(), nullable=True),
        sa.Column("thread_id", sa.String(36), nullable=False, unique=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    )
    if op.get_bind().dialect.name != "postgresql":
        return
    op.execute("ALTER TABLE pending_clarifications ENABLE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE pending_clarifications FORCE ROW LEVEL SECURITY")
    op.execute(
        f"CREATE POLICY tenant_isolation ON pending_clarifications USING ({THIS_TENANT})"
        f" WITH CHECK ({THIS_TENANT})"
    )


def downgrade() -> None:
    op.drop_table("pending_clarifications")
