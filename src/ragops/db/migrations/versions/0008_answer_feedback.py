"""Thumbs up or down on an answer (M8.2 part 2).

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-16

answer_feedback holds one rating per answer (message): 1 or -1, the user and the times. No
text. On PostgreSQL the table gets Row-Level Security like every tenant table (migration 0005).
"""

import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None

THIS_TENANT = "tenant_id = current_setting('app.tenant_id', true)"


def upgrade() -> None:
    op.create_table(
        "answer_feedback",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("tenant_id", sa.String(36), sa.ForeignKey("tenants.id"), nullable=False),
        sa.Column("message_id", sa.String(36), sa.ForeignKey("messages.id"), nullable=False),
        sa.Column("user_id", sa.String(36), nullable=False),
        sa.Column("rating", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("message_id"),
        sa.CheckConstraint("rating IN (-1, 1)", name="feedback_rating_known"),
    )
    if op.get_bind().dialect.name != "postgresql":
        return
    op.execute("ALTER TABLE answer_feedback ENABLE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE answer_feedback FORCE ROW LEVEL SECURITY")
    op.execute(
        f"CREATE POLICY tenant_isolation ON answer_feedback USING ({THIS_TENANT})"
        f" WITH CHECK ({THIS_TENANT})"
    )


def downgrade() -> None:
    op.drop_table("answer_feedback")
