"""Wettkampf-Kontext: Disziplin und Runde je Video (R4.4).

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-09
"""
from alembic import op
from sqlalchemy import text

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    bind.execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS discipline VARCHAR"))
    bind.execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS competition_round VARCHAR"))


def downgrade() -> None:
    bind = op.get_bind()
    bind.execute(text("ALTER TABLE videos DROP COLUMN IF EXISTS competition_round"))
    bind.execute(text("ALTER TABLE videos DROP COLUMN IF EXISTS discipline"))
