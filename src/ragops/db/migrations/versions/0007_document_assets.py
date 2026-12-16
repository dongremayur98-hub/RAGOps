"""Document assets, and chunks and citations that point at them (P6, M6.1).

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-16

document_assets holds what is extracted from a version besides its text: a scanned page's
image and transcription, a table, a figure and its description. Rows go with their version.
Chunks (PostgreSQL only) gain kind and asset_id; citations gain asset_id, so a cited table or
figure resolves to its page and asset. On PostgreSQL the new table gets Row-Level Security
like every tenant table (migration 0005).
"""

import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None

THIS_TENANT = "tenant_id = current_setting('app.tenant_id', true)"


def upgrade() -> None:
    op.create_table(
        "document_assets",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("tenant_id", sa.String(36), sa.ForeignKey("tenants.id"), nullable=False),
        sa.Column("document_id", sa.String(36), nullable=False),
        sa.Column(
            "document_version_id",
            sa.String(36),
            sa.ForeignKey("document_versions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("kind", sa.String(20), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=False),
        sa.Column("bbox", sa.JSON()),
        sa.Column("has_image", sa.Boolean(), nullable=False),
        sa.Column("extracted_markdown", sa.Text()),
        sa.Column("description", sa.Text()),
        sa.Column("sha256", sa.String(64)),
        sa.Column("produced_by", sa.String(100), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("kind IN ('page_image', 'table', 'figure')", name="asset_kind_known"),
    )
    op.create_index("assets_by_version", "document_assets", ["document_version_id", "kind"])
    op.add_column("message_citations", sa.Column("asset_id", sa.String(36)))
    if op.get_bind().dialect.name != "postgresql":
        return
    op.add_column("chunks", sa.Column("kind", sa.String(10), nullable=False, server_default="text"))
    op.add_column("chunks", sa.Column("asset_id", sa.String(36)))
    op.execute("ALTER TABLE document_assets ENABLE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE document_assets FORCE ROW LEVEL SECURITY")
    op.execute(
        f"CREATE POLICY tenant_isolation ON document_assets USING ({THIS_TENANT})"
        f" WITH CHECK ({THIS_TENANT})"
    )


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.drop_column("chunks", "asset_id")
        op.drop_column("chunks", "kind")
    with op.batch_alter_table("message_citations") as batch:
        batch.drop_column("asset_id")
    op.drop_index("assets_by_version", table_name="document_assets")
    op.drop_table("document_assets")
