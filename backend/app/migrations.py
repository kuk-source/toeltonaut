

from .core import _DB_URL_SYNC, logger


def _migrate_add_training_columns() -> None:
    """Fügt is_training_contribution und training_consent zur videos-Tabelle hinzu,
    falls sie noch nicht existieren (kein Alembic, ALTER TABLE IF NOT EXISTS)."""
    try:
        import psycopg  # type: ignore
        with psycopg.connect(_DB_URL_SYNC) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS "
                    "is_training_contribution BOOLEAN NOT NULL DEFAULT FALSE"
                )
                cur.execute(
                    "ALTER TABLE videos ADD COLUMN IF NOT EXISTS "
                    "training_consent BOOLEAN NOT NULL DEFAULT FALSE"
                )
            conn.commit()
    except Exception:
        logger.exception("Migration für Training-Spalten fehlgeschlagen")


def _migrate_add_side_view_column() -> None:
    """Fügt is_side_view zur frames-Tabelle hinzu (idempotent)."""
    try:
        import psycopg  # type: ignore
        with psycopg.connect(_DB_URL_SYNC) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "ALTER TABLE frames ADD COLUMN IF NOT EXISTS "
                    "is_side_view BOOLEAN"
                )
            conn.commit()
    except Exception:
        logger.exception("Migration für is_side_view fehlgeschlagen")


def _migrate_add_frame_unique_constraint() -> None:
    """Fügt Unique-Constraint (video_id, frame_nr) zur frames-Tabelle hinzu (idempotent)."""
    try:
        import psycopg  # type: ignore
        with psycopg.connect(_DB_URL_SYNC) as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    DO $$
                    BEGIN
                        IF NOT EXISTS (
                            SELECT 1 FROM pg_constraint
                            WHERE conname = 'uq_frames_video_frame'
                        ) THEN
                            ALTER TABLE frames
                            ADD CONSTRAINT uq_frames_video_frame UNIQUE (video_id, frame_nr);
                        END IF;
                    END $$;
                """)
            conn.commit()
    except Exception:
        logger.exception("Migration für frames-Unique-Constraint fehlgeschlagen")
