"""Via FotMob: tabelle snapshot con nomi neutri, colonne ID del provider, niente piu' fotmob_match_map.

I dati restano: gli snapshot FotMob gia' salvati hanno `provider = "fotmob"`.

Revision ID: 7e4b2c9a6d13
Revises: 5a7e3c9d1b42
"""

from alembic import op
import sqlalchemy as sa

revision = "7e4b2c9a6d13"
down_revision = "5a7e3c9d1b42"
branch_labels = None
depends_on = None

_INDEXES = [
    ("ix_fotmob_lineup_snapshot_fixture_id", "ix_lineup_snapshot_fixture_id"),
    ("ix_fotmob_lineup_snapshot_fotmob_match_id", "ix_lineup_snapshot_provider_match_id"),
    ("ix_fotmob_lineup_snapshot_fetched_at", "ix_lineup_snapshot_fetched_at"),
    ("ix_fotmob_lineup_snapshot_reliability", "ix_lineup_snapshot_reliability"),
    ("ix_fotmob_lineup_snapshot_provider", "ix_lineup_snapshot_provider"),
    ("ix_fotmob_lineup_player_snapshot_id", "ix_lineup_player_snapshot_id"),
    ("fotmob_lineup_snapshot_pkey", "lineup_snapshot_pkey"),
    ("fotmob_lineup_player_pkey", "lineup_player_pkey"),
]
_SEQUENCES = [
    ("fotmob_lineup_snapshot_id_seq", "lineup_snapshot_id_seq"),
    ("fotmob_lineup_player_id_seq", "lineup_player_id_seq"),
]
_COLUMNS = [
    ("lineup_snapshot", "fotmob_match_id", "provider_match_id"),
    ("lineup_snapshot", "home_team_fotmob_id", "home_team_provider_id"),
    ("lineup_snapshot", "away_team_fotmob_id", "away_team_provider_id"),
    ("lineup_player", "fotmob_player_id", "provider_player_id"),
]


def upgrade() -> None:
    op.drop_index("ix_fotmob_match_map_fotmob_match_id", table_name="fotmob_match_map")
    op.drop_table("fotmob_match_map")
    op.rename_table("fotmob_lineup_snapshot", "lineup_snapshot")
    op.rename_table("fotmob_lineup_player", "lineup_player")
    for table, old, new in _COLUMNS:
        op.alter_column(table, old, new_column_name=new)
    op.alter_column("lineup_snapshot", "provider", server_default="sportapi7")
    for old, new in _INDEXES:
        op.execute(f"ALTER INDEX IF EXISTS {old} RENAME TO {new}")
    for old, new in _SEQUENCES:
        op.execute(f"ALTER SEQUENCE IF EXISTS {old} RENAME TO {new}")


def downgrade() -> None:
    for old, new in _SEQUENCES:
        op.execute(f"ALTER SEQUENCE IF EXISTS {new} RENAME TO {old}")
    for old, new in _INDEXES:
        op.execute(f"ALTER INDEX IF EXISTS {new} RENAME TO {old}")
    op.alter_column("lineup_snapshot", "provider", server_default="fotmob")
    for table, old, new in _COLUMNS:
        op.alter_column(table, new, new_column_name=old)
    op.rename_table("lineup_player", "fotmob_lineup_player")
    op.rename_table("lineup_snapshot", "fotmob_lineup_snapshot")
    op.create_table(
        "fotmob_match_map",
        sa.Column("fixture_id", sa.Integer(), primary_key=True),
        sa.Column("fotmob_match_id", sa.Integer(), nullable=False),
        sa.Column("method", sa.String(), nullable=False),
        sa.Column("mapped_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_fotmob_match_map_fotmob_match_id", "fotmob_match_map", ["fotmob_match_id"])
