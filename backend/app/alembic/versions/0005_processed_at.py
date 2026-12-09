"""Zeitpunkt der letzten Verarbeitung je Video (Ausgabe-TTL nach Neuanalyse).

Die Ausgabe-TTL zählte ab ``created_at`` (Upload). Nach einer vollen Neuanalyse eines
älteren Videos wäre die neue Ausgabe sofort beim nächsten Cleanup gelöscht worden.
Seit 0005 zählt ``COALESCE(processed_at, created_at)``.

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-09
"""
from alembic import op
from sqlalchemy import text

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.get_bind().execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS processed_at TIMESTAMP"))


def downgrade() -> None:
    op.get_bind().execute(text("ALTER TABLE videos DROP COLUMN IF EXISTS processed_at"))
