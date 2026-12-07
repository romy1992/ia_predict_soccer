"""sportapi7 lineups

Revision ID: 5a7e3c9d1b42
Revises: b9c8d7e6f5a4
Create Date: 2026-12-07 00:00:00.000000

Formazioni probabili da SportAPI7: stagioni, squadre e partite abbinate; colonna `provider` sugli snapshot
delle formazioni (le righe esistenti restano `fotmob`). Solo aggiunte.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "5a7e3c9d1b42"
down_revision: Union[str, Sequence[str], None] = "b9c8d7e6f5a4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "sportapi7_season",
        sa.Column("unique_tournament_id", sa.Integer(), nullable=False),
        sa.Column("season_id", sa.Integer(), nullable=False),
        sa.Column("season_name", sa.String(), nullable=True),
        sa.Column("checked_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("unique_tournament_id"),
    )
    op.create_table(
        "sportapi7_team_map",
        sa.Column("sportapi7_team_id", sa.Integer(), nullable=False),
        sa.Column("team_id", sa.Integer(), nullable=False),
        sa.Column("sportapi7_name", sa.String(), nullable=True),
        sa.Column("method", sa.String(), nullable=False),
        sa.Column("mapped_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("sportapi7_team_id"),
    )
    op.create_index("ix_sportapi7_team_map_team_id", "sportapi7_team_map", ["team_id"])
    op.create_table(
        "sportapi7_match_map",
        sa.Column("fixture_id", sa.Integer(), nullable=False),
        sa.Column("event_id", sa.Integer(), nullable=False),
        sa.Column("method", sa.String(), nullable=False),
        sa.Column("mapped_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.PrimaryKeyConstraint("fixture_id"),
    )
    op.create_index("ix_sportapi7_match_map_event_id", "sportapi7_match_map", ["event_id"])
    op.add_column(
        "fotmob_lineup_snapshot",
        sa.Column("provider", sa.String(), nullable=False, server_default="fotmob"),
    )
    op.create_index("ix_fotmob_lineup_snapshot_provider", "fotmob_lineup_snapshot", ["provider"])


def downgrade() -> None:
    op.drop_index("ix_fotmob_lineup_snapshot_provider", table_name="fotmob_lineup_snapshot")
    op.drop_column("fotmob_lineup_snapshot", "provider")
    op.drop_index("ix_sportapi7_match_map_event_id", table_name="sportapi7_match_map")
    op.drop_table("sportapi7_match_map")
    op.drop_index("ix_sportapi7_team_map_team_id", table_name="sportapi7_team_map")
    op.drop_table("sportapi7_team_map")
    op.drop_table("sportapi7_season")
