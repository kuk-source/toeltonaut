"""Huf-Validierung: gewählter Prüfabschnitt je Video (R5.3).

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-09
"""
from alembic import op
from sqlalchemy import text

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.get_bind().execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS validation_segment JSONB"))


def downgrade() -> None:
    op.get_bind().execute(text("ALTER TABLE videos DROP COLUMN IF EXISTS validation_segment"))
