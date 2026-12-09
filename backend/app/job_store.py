"""Job-Zustand in der Datenbank (Sprint 3, R3.4).

Die Tabelle ``videos`` ist die einzige Quelle für den Zustand eines Jobs
(Warteschlange, Fortschritt, Ergebnis). Vorher lag er zusätzlich in einem
In-Memory-Dict, das nach einem Neustart nur teilweise wiederhergestellt wurde.

- Async-Lesezugriffe aus den Routen: ``get_job(db, job_id)`` / ``list_jobs(db)``
- Sync-Zugriffe aus Worker-Threads (Verarbeitung, Bereinigung): ``*_sync``
  mit kurzlebigen psycopg-Verbindungen
"""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .config import DATABASE_URL
from .db_models import Video
from .models import JobState

logger = logging.getLogger(__name__)

DB_URL_SYNC = DATABASE_URL.replace("postgresql+psycopg://", "postgresql://", 1)

# Spalten, die JobState abbildet (Reihenfolge = SELECT-Reihenfolge)
_FIELDS = (
    "job_id", "filename", "horse_name", "gait_label", "camera_angle", "status", "progress",
    "message", "gait_detected", "output_path", "input_path", "created_at", "user_id",
    "is_training_contribution", "training_consent", "stockmass_cm", "speed_ms", "output_fps",
    "discipline", "competition_round", "keep_original", "pose_model", "pose_model_sha256",
)
# Felder, die update_sync ändern darf
_UPDATABLE = frozenset(_FIELDS) - {"job_id", "created_at"}


def job_from_video(v: Video) -> JobState:
    return JobState(**{f: getattr(v, f) for f in _FIELDS if getattr(v, f) is not None})


def _from_row(row: tuple) -> JobState:
    return JobState(**{f: val for f, val in zip(_FIELDS, row) if val is not None})


# ── Async (Routen) ───────────────────────────────────────────────────────────

async def get_job(db: AsyncSession, job_id: str) -> Optional[JobState]:
    video = (await db.execute(select(Video).where(Video.job_id == job_id))).scalar_one_or_none()
    return job_from_video(video) if isinstance(video, Video) else None


async def list_jobs(db: AsyncSession) -> list[JobState]:
    videos = (await db.execute(select(Video).order_by(Video.created_at.desc()))).scalars().all()
    return [job_from_video(v) for v in videos if isinstance(v, Video)]


# ── Sync (Threads) ───────────────────────────────────────────────────────────

def _connect(lock_timeout_ms: int | None = None):
    import psycopg  # type: ignore
    if lock_timeout_ms:
        return psycopg.connect(DB_URL_SYNC, options=f"-c lock_timeout={int(lock_timeout_ms)}")
    return psycopg.connect(DB_URL_SYNC)


def create_sync(job: JobState) -> None:
    """Neuen Job anlegen (created_at setzt die DB)."""
    cols = [f for f in _FIELDS if f != "created_at"]
    with _connect() as conn, conn.cursor() as cur:
        cur.execute(
            f"INSERT INTO videos ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))})",
            [getattr(job, f) for f in cols],
        )
        conn.commit()


def get_sync(job_id: str) -> Optional[JobState]:
    with _connect() as conn, conn.cursor() as cur:
        cur.execute(f"SELECT {', '.join(_FIELDS)} FROM videos WHERE job_id = %s", (job_id,))
        row = cur.fetchone()
    return _from_row(row) if row else None


def update_sync(job_id: str, *, _lock_timeout_ms: int | None = None, **values: Any) -> bool:
    """Felder eines Jobs ändern. False, wenn der Job (inzwischen) gelöscht ist."""
    bad = set(values) - _UPDATABLE
    if bad:
        raise ValueError(f"Nicht änderbare Felder: {sorted(bad)}")
    if not values:
        return True
    assignments = ", ".join(f"{k} = %s" for k in values)
    with _connect(_lock_timeout_ms) as conn, conn.cursor() as cur:
        cur.execute(f"UPDATE videos SET {assignments} WHERE job_id = %s",
                    [*values.values(), job_id])
        found = cur.rowcount > 0
        conn.commit()
    return found


def prepare_rerun_sync(job_id: str) -> int:
    """Frame-Daten eines früheren Laufs vor einem neuen Lauf aufräumen (Neuanalyse, Wiederaufnahme).

    - Keypoints aller Frames werden gelöscht (der neue Lauf schreibt sie neu).
    - Frames **ohne** Annotation werden gelöscht.
    - Frames **mit** Annotation bleiben stehen, sonst würde ``ON DELETE CASCADE`` die
      manuellen Korrekturen mitlöschen. Ihre Analysewerte werden zurückgesetzt
      (``is_side_view = FALSE`` → gelten bis zum Überschreiben als nicht auswertbar).
      Der neue Lauf überschreibt sie per ``ON CONFLICT (video_id, frame_nr)``.

    ``frame_nr`` ist die Bildnummer im Quellvideo (unabhängig vom Stride) – eine
    Annotation zeigt also auch nach der Neuanalyse auf dasselbe Quellbild.

    Rückgabe: Anzahl erhaltener (annotierter) Frames.
    """
    with _connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM keypoints WHERE frame_id IN "
                    "(SELECT id FROM frames WHERE video_id = %s)", (job_id,))
        cur.execute("DELETE FROM frames f WHERE f.video_id = %s AND NOT EXISTS "
                    "(SELECT 1 FROM annotations a WHERE a.frame_id = f.id)", (job_id,))
        cur.execute("UPDATE frames SET gait = NULL, is_side_view = FALSE, speed_ms = NULL, "
                    "bbox_y1 = NULL, bbox_y2 = NULL WHERE video_id = %s", (job_id,))
        kept = cur.rowcount if isinstance(cur.rowcount, int) and cur.rowcount > 0 else 0
        conn.commit()
    return kept


def finish_rerun_sync(job_id: str) -> int:
    """Nach dem Lauf: Zeitpunkt der Verarbeitung setzen (Basis für die Ausgabe-TTL) und
    annotierte Frames zählen, die der neue Lauf nicht wieder erkannt hat (keine Keypoints,
    z. B. weil ``frame_nr`` nicht mehr im Analyse-Raster liegt). Diese Annotationen
    bleiben erhalten, das Frame gilt aber als nicht auswertbar."""
    with _connect() as conn, conn.cursor() as cur:
        cur.execute("UPDATE videos SET processed_at = now() WHERE job_id = %s", (job_id,))
        cur.execute(
            "SELECT count(*) FROM frames f WHERE f.video_id = %s "
            "AND EXISTS (SELECT 1 FROM annotations a WHERE a.frame_id = f.id) "
            "AND NOT EXISTS (SELECT 1 FROM keypoints k WHERE k.frame_id = f.id) "
            "AND f.bbox_y1 IS NULL",
            (job_id,),
        )
        row = cur.fetchone()
        conn.commit()
    return int(row[0]) if row else 0


class ProgressWriter:
    """Fortschritt gedrosselt in die DB schreiben (höchstens alle ``interval`` s)."""

    def __init__(self, job_id: str, interval: float = 1.0):
        self.job_id = job_id
        self.interval = interval
        self._last = 0.0
        self._last_pct = -1

    def __call__(self, pct: int, msg: str) -> None:
        now = time.monotonic()
        if now - self._last < self.interval and abs(pct - self._last_pct) < 5:
            return
        self._last, self._last_pct = now, pct
        try:
            # Fortschritt darf die Verarbeitung nie blockieren: Sperre höchstens 2 s abwarten
            update_sync(self.job_id, progress=pct, message=msg, _lock_timeout_ms=2000)
        except Exception:
            logger.warning("Fortschritt für Job %s nicht gespeichert", self.job_id, exc_info=True)
