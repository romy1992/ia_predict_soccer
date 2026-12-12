"""Quote risultato esatto e gol per squadra, una riga per esito e partita.

Revision ID: c4e8a2f1b9d3
Revises: b7e2d4a9c1f6
"""

import sqlalchemy as sa

from alembic import op

revision = "c4e8a2f1b9d3"
down_revision = "b7e2d4a9c1f6"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "odds_score_market",
        sa.Column("fixture_id", sa.Integer(), primary_key=True),
        sa.Column("market", sa.String(), primary_key=True),
        sa.Column("line", sa.String(), primary_key=True, server_default=""),
        sa.Column("outcome", sa.String(), primary_key=True),
        sa.Column("id_match", sa.String(36), nullable=True),
        sa.Column("bookmakers", sa.Integer(), nullable=False),
        sa.Column("odd_median", sa.Float(), nullable=False),
        sa.Column("odd_max", sa.Float(), nullable=False),
        sa.Column("implied_mean", sa.Float(), nullable=False),
        sa.Column("captured_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("open_bookmakers", sa.Integer(), nullable=False),
        sa.Column("open_odd_median", sa.Float(), nullable=False),
        sa.Column("open_implied_mean", sa.Float(), nullable=False),
        sa.Column("open_captured_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("odds_score_market")
