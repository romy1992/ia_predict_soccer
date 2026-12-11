"""Storico addestramenti: un record per ogni modello addestrato (locale o produzione).

Revision ID: b7e2d4a9c1f6
Revises: 9c1d4e7f2a35
"""

import sqlalchemy as sa

from alembic import op

revision = "b7e2d4a9c1f6"
down_revision = "9c1d4e7f2a35"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "model_training_run",
        sa.Column("run_id", sa.String(), primary_key=True),
        sa.Column("market", sa.String(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=True),
        sa.Column("in_production", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("promoted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("log_loss", sa.Float(), nullable=True),
        sa.Column("brier", sa.Float(), nullable=True),
        sa.Column("ece", sa.Float(), nullable=True),
        sa.Column("auc", sa.Float(), nullable=True),
        sa.Column("selection_score", sa.Float(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("source", sa.String(), nullable=False),
        sa.Column("model_name", sa.String(), nullable=True),
        sa.Column("feature_set", sa.String(), nullable=True),
        sa.Column("recipe", sa.JSON(), nullable=True),
        sa.Column("seasons", sa.JSON(), nullable=True),
        sa.Column("rows", sa.Integer(), nullable=True),
        sa.Column("rows_by_season", sa.JSON(), nullable=True),
        sa.Column("leagues", sa.JSON(), nullable=True),
        sa.Column("date_from", sa.DateTime(timezone=True), nullable=True),
        sa.Column("date_to", sa.DateTime(timezone=True), nullable=True),
        sa.Column("n_features", sa.Integer(), nullable=True),
        sa.Column("feature_names", sa.JSON(), nullable=True),
        sa.Column("params", sa.JSON(), nullable=True),
        sa.Column("metrics", sa.JSON(), nullable=True),
        sa.Column("gate", sa.JSON(), nullable=True),
        sa.Column("stage", sa.String(), nullable=True),
        sa.Column("promotions", sa.JSON(), nullable=True),
        sa.Column("model_path", sa.String(), nullable=True),
        sa.Column("model_sha256", sa.String(), nullable=True),
        sa.Column("git_sha", sa.String(), nullable=True),
        sa.Column("job_id", sa.String(), nullable=True),
        sa.Column("data_note", sa.String(), nullable=True),
        sa.Column("synced_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_model_training_run_market", "model_training_run", ["market"])
    op.create_index("ix_model_training_run_created_at", "model_training_run", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_model_training_run_created_at", table_name="model_training_run")
    op.drop_index("ix_model_training_run_market", table_name="model_training_run")
    op.drop_table("model_training_run")
