"""SportAPI7: statistiche di squadra delle partite finite (feature dei modelli).

Revision ID: 9c1d4e7f2a35
Revises: 7e4b2c9a6d13
"""

from alembic import op
import sqlalchemy as sa

revision = "9c1d4e7f2a35"
down_revision = "7e4b2c9a6d13"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "sportapi7_match_stats",
        sa.Column("event_id", sa.Integer(), primary_key=True),
        sa.Column("fixture_id", sa.Integer(), nullable=False),
        sa.Column("home", sa.JSON(), nullable=False),
        sa.Column("away", sa.JSON(), nullable=False),
        sa.Column("fetched_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_sportapi7_match_stats_fixture_id", "sportapi7_match_stats", ["fixture_id"], unique=True)


def downgrade() -> None:
    op.drop_index("ix_sportapi7_match_stats_fixture_id", table_name="sportapi7_match_stats")
    op.drop_table("sportapi7_match_stats")
