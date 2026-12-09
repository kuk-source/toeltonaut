"""Baseline: Schema-Stand vor Alembic (Sprint 3, R3.4).

Bildet ab, was bis dahin init_db() und die _migrate_*-Funktionen beim Start
erledigt haben. Alles ist idempotent, damit sowohl leere als auch bestehende
Datenbanken (ohne alembic_version-Tabelle) sauber auf diesen Stand kommen.

Revision ID: 0001
Revises:
Create Date: 2026-12-09
"""
import logging

from alembic import op
from sqlalchemy import text

from app.db_models import Base

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

logger = logging.getLogger("alembic.runtime.migration")

_ADD_COLUMNS = [
    ("frames", "gait", "VARCHAR"),
    ("videos", "stockmass_cm", "INTEGER"),
    ("frames", "speed_ms", "FLOAT"),
    ("frames", "bbox_y1", "FLOAT"),
    ("frames", "bbox_y2", "FLOAT"),
    ("videos", "frame_aspect", "FLOAT"),
    ("videos", "source_fps", "FLOAT"),
    ("videos", "analysis_stride", "INTEGER"),
    ("videos", "output_stride", "INTEGER"),
    ("videos", "is_training_contribution", "BOOLEAN NOT NULL DEFAULT FALSE"),
    ("videos", "training_consent", "BOOLEAN NOT NULL DEFAULT FALSE"),
    ("frames", "is_side_view", "BOOLEAN"),
]


def upgrade() -> None:
    bind = op.get_bind()
    Base.metadata.create_all(bind)
    for table, col, typ in _ADD_COLUMNS:
        bind.execute(text(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {col} {typ}"))

    # Alte Datenbanken können doppelte (video_id, frame_nr) enthalten – dann den
    # Constraint auslassen statt den ganzen Start abzubrechen (wie bisher).
    try:
        with bind.begin_nested():
            bind.execute(text("""
                DO $$
                BEGIN
                    IF NOT EXISTS (
                        SELECT 1 FROM pg_constraint WHERE conname = 'uq_frames_video_frame'
                    ) THEN
                        ALTER TABLE frames
                        ADD CONSTRAINT uq_frames_video_frame UNIQUE (video_id, frame_nr);
                    END IF;
                END $$;
            """))
    except Exception:
        logger.exception("Unique-Constraint (video_id, frame_nr) nicht angelegt – doppelte Frames?")


def downgrade() -> None:
    raise NotImplementedError("Baseline lässt sich nicht zurückrollen.")
