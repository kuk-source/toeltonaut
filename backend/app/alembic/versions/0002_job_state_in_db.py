"""Job-Zustand vollständig in der DB (R3.4).

- videos.input_path, videos.speed_ms, videos.output_fps: bisher nur im
  In-Memory-Dict, jetzt persistent (überleben Neustarts)
- ix_frames_video_frame entfernt: doppelt zum Unique-Constraint
  uq_frames_video_frame, der denselben Index anlegt (und in Bestands-DBs nie
  angelegt worden war)
- Fertige Jobs ohne Ausgabedatei bekommen den Status 'expired' (das macht ab
  jetzt die TTL-Bereinigung direkt in der DB)

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-09
"""
from pathlib import Path

from alembic import op
from sqlalchemy import text

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    bind.execute(text(
        "ALTER TABLE videos ADD COLUMN IF NOT EXISTS input_path VARCHAR NOT NULL DEFAULT ''"
    ))
    bind.execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS speed_ms FLOAT"))
    bind.execute(text("ALTER TABLE videos ADD COLUMN IF NOT EXISTS output_fps FLOAT"))
    bind.execute(text("DROP INDEX IF EXISTS ix_frames_video_frame"))

    rows = bind.execute(text("SELECT job_id, output_path FROM videos WHERE status = 'done'")).all()
    for job_id, output_path in rows:
        if not output_path or not Path(output_path).exists():
            bind.execute(
                text("UPDATE videos SET status = 'expired', "
                     "message = 'Ausgabedatei nicht mehr vorhanden.' WHERE job_id = :j"),
                {"j": job_id},
            )


def downgrade() -> None:
    bind = op.get_bind()
    bind.execute(text("UPDATE videos SET status = 'done' WHERE status = 'expired'"))
    bind.execute(text(
        "CREATE INDEX IF NOT EXISTS ix_frames_video_frame ON frames (video_id, frame_nr)"
    ))
    for col in ("output_fps", "speed_ms", "input_path"):
        bind.execute(text(f"ALTER TABLE videos DROP COLUMN IF EXISTS {col}"))
