"""Herkunft je Analyse + Original behalten (Review 09.12.2026, W3/W5).

- ``pose_model`` / ``pose_model_sha256``: welches Pose-Modell die gespeicherten Keypoints
  erzeugt hat (Ergebnisse über Code-/Modellwechsel vergleichbar).
- ``keep_original``: Originalvideo nicht nach der Verarbeitung löschen (Testvideos für
  Huf-Validierung in voller Analyse-Rate und Regression gegen neue Pose-Versionen).

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-09
"""
from alembic import op
from sqlalchemy import text

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    bind.execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS pose_model VARCHAR(100)"))
    bind.execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS pose_model_sha256 VARCHAR(64)"))
    bind.execute(text(
        "ALTER TABLE videos ADD COLUMN IF NOT EXISTS keep_original BOOLEAN NOT NULL DEFAULT FALSE"))


def downgrade() -> None:
    bind = op.get_bind()
    for col in ("keep_original", "pose_model_sha256", "pose_model"):
        bind.execute(text(f"ALTER TABLE videos DROP COLUMN IF EXISTS {col}"))
