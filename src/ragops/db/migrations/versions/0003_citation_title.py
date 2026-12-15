"""Citations keep the document title, so a stored answer shows its sources like a new one.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-16
"""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("message_citations", sa.Column("title", sa.String(500), nullable=True))


def downgrade() -> None:
    # SQLite can't drop a column in place; batch mode copies the table without it.
    with op.batch_alter_table("message_citations") as batch:
        batch.drop_column("title")
