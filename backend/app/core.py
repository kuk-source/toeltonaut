import logging
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .auth import (is_admin)
from .config import DATABASE_URL, OUTPUT_TTL_HOURS, UPLOAD_TTL_HOURS, OUTPUTS_DIR, UPLOADS_DIR, LEGACY_VID_STRIDE
from .db_models import User, Video
from .models import (
    JobState,
)
from .job_queue import JobQueue
from .video_processor import get_processor


logger = logging.getLogger(__name__)


_DB_URL_SYNC = DATABASE_URL.replace("postgresql+psycopg://", "postgresql://", 1)


jobs: dict[str, JobState] = {}


_lock = threading.Lock()


_UUID_RE = re.compile(
    r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', re.I
)


def _require_job_id(job_id: str) -> None:
    if not _UUID_RE.match(job_id):
        raise HTTPException(400, "Ungültige Job-ID.")


ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


ALLOWED_GAITS = {"Tölt", "Trab", "Schritt", "Galopp", "Rennpass", "Gemischt"}


ALLOWED_ANGLES = {
    "Seitenansicht links", "Seitenansicht rechts",
    "Schräg von vorne", "Schräg von hinten", "Frontalansicht",
}


# Normalisierungstabellen – akzeptieren Lowercase/ASCII-Varianten aus dem Frontend
_GAIT_NORMALIZE: dict[str, str] = {
    "toelt": "Tölt", "tölt": "Tölt", "tolt": "Tölt",
    "trab": "Trab",
    "schritt": "Schritt",
    "galopp": "Galopp",
    "rennpass": "Rennpass",
}


_ANGLE_NORMALIZE: dict[str, str] = {
    "schraeg_vorn":    "schräg_vorn",
    "schraeg_hinten":  "schräg_hinten",
    "schräg_vorn":     "schräg_vorn",
    "schräg_hinten":   "schräg_hinten",
    "seitlich_links":  "seitlich_links",
    "seitlich_rechts": "seitlich_rechts",
}


def _normalize_gait(value: str | None) -> str | None:
    if not value:
        return None
    return _GAIT_NORMALIZE.get(value.lower(), value)


def _normalize_angle(value: str | None) -> str | None:
    if not value:
        return None
    return _ANGLE_NORMALIZE.get(value.lower(), value)


def _recover_completed_jobs() -> None:
    """Stellt Jobs aus DB (primär) + Dateisystem (Fallback) wieder her.

    DB ist die einzige persistente Quelle. Wird im startup-Event nach den Alembic-Migrationen
    aufgerufen – dort existieren die Tabellen bereits garantiert.
    Für Videos, die nur auf dem Dateisystem liegen (alt, vor DB-Einführung),
    wird nachträglich ein DB-Eintrag angelegt, damit Annotationen funktionieren.
    """
    try:
        import psycopg  # type: ignore
    except ModuleNotFoundError:
        logger.warning("psycopg nicht installiert – überspringe Job-Recovery aus der Datenbank")
        psycopg = None  # type: ignore[assignment]

    db_job_ids: set[str] = set()

    # ── 1. Primär: aus DB laden ──────────────────────────────────────────────
    try:
        if psycopg is None:
            raise RuntimeError("psycopg nicht verfügbar")
        with psycopg.connect(_DB_URL_SYNC) as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT job_id, filename, horse_name, gait_label, camera_angle,
                           gait_detected, output_path, created_at,
                           COALESCE(is_training_contribution, FALSE),
                           COALESCE(training_consent, FALSE),
                           stockmass_cm
                    FROM videos
                    WHERE status = 'done'
                """)
                for row in cur.fetchall():
                    (job_id, filename, horse_name, gait_label, camera_angle,
                     gait_detected, output_path, created_at, is_tc, tc, stockmass_cm) = row
                    db_job_ids.add(job_id)
                    if job_id in jobs:
                        continue
                    if not output_path or not Path(output_path).exists():
                        continue
                    jobs[job_id] = JobState(
                        job_id=job_id,
                        filename=filename or "",
                        horse_name=horse_name,
                        gait_label=gait_label,
                        camera_angle=camera_angle,
                        gait_detected=gait_detected,
                        input_path="",
                        output_path=output_path,
                        status="done",
                        progress=100,
                        message="Analyse abgeschlossen!",
                        created_at=created_at or datetime.now(timezone.utc).replace(tzinfo=None),
                        is_training_contribution=bool(is_tc),
                        training_consent=bool(tc),
                        stockmass_cm=stockmass_cm,
                    )
    except Exception:
        logger.exception("DB-Recovery fehlgeschlagen – Fallback auf Dateisystem")

    # ── 2. Fallback: Dateisystem für Videos ohne DB-Eintrag (Backward-Compat) ─
    for mp4 in OUTPUTS_DIR.glob("*.mp4"):
        # Nur echte finale MP4s (nicht *.mp4.tmp.mp4 o.ä.) – UUID ist der erste Namensteil
        job_id = mp4.name.split('.')[0]
        if not _UUID_RE.match(job_id):
            continue
        # Exakt {job_id}.mp4 – sonst wurde die Zwischendatei {job_id}.mp4.tmp.mp4 eines
        # abgebrochenen Jobs als „done“ wiederhergestellt (kaputte Ausgabe, ohne Metadaten).
        if mp4.name != f"{job_id}.mp4":
            continue
        if job_id in jobs or job_id in db_job_ids:
            continue
        mtime = datetime.fromtimestamp(mp4.stat().st_mtime, tz=timezone.utc).replace(tzinfo=None)
        job = JobState(
            job_id=job_id,
            input_path="",
            output_path=str(mp4),
            status="done",
            progress=100,
            message="Analyse abgeschlossen!",
            created_at=mtime,
        )
        jobs[job_id] = job
        # DB-Eintrag anlegen, damit Annotationen und korrektes Löschen funktionieren
        try:
            _upsert_video_sync(job, "done")
        except Exception:
            logger.exception("DB-Upsert für Recovery-Job %s fehlgeschlagen", mp4.stem)


def _upsert_video_sync(
    job: "JobState",
    db_status: str,
    gait_detected: str | None = None,
    camera_angle_detected: str | None = None,
) -> None:
    """Legt Video-Zeile an oder aktualisiert sie – sync psycopg3 für Thread-Kontext.
    camera_angle_detected wird nur gesetzt wenn der Nutzer keinen Winkel angegeben hat."""
    import psycopg  # type: ignore
    import psycopg.types.json  # type: ignore  # noqa: F401

    # Auto-erkannten Winkel nur verwenden wenn Nutzer keinen angegeben hat
    effective_angle = job.camera_angle or camera_angle_detected

    with psycopg.connect(_DB_URL_SYNC) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO videos (job_id, filename, horse_name, gait_label, camera_angle,
                                    status, gait_detected, progress, message, output_path, user_id,
                                    is_training_contribution, training_consent, stockmass_cm)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (job_id) DO UPDATE SET
                    status = EXCLUDED.status,
                    gait_detected = EXCLUDED.gait_detected,
                    camera_angle = COALESCE(videos.camera_angle, EXCLUDED.camera_angle),
                    progress = EXCLUDED.progress,
                    message = EXCLUDED.message
                """,
                (
                    job.job_id,
                    job.filename,
                    job.horse_name,
                    job.gait_label,
                    effective_angle,
                    db_status,
                    gait_detected,
                    job.progress,
                    job.message,
                    job.output_path,
                    job.user_id,
                    job.is_training_contribution,
                    job.training_consent,
                    job.stockmass_cm,
                ),
            )
        conn.commit()


def _run_processing(job_id: str) -> None:
    with _lock:
        if job_id not in jobs:  # gelöscht, während er in der Warteschlange stand
            logger.info("Job %s vor der Verarbeitung gelöscht – übersprungen", job_id)
            return
        jobs[job_id].status = "processing"
        input_path = jobs[job_id].input_path
        output_path = jobs[job_id].output_path
        job_snapshot = jobs[job_id].model_copy()

    try:
        _upsert_video_sync(job_snapshot, "processing")
    except Exception:
        logger.exception("Video-DB-Insert fehlgeschlagen für job %s", job_id)

    def cb(pct: int, msg: str) -> None:
        with _lock:
            jobs[job_id].progress = pct
            jobs[job_id].message = msg

    try:
        with _lock:
            stockmass_cm = jobs[job_id].stockmass_cm
        detected_gait, detected_angle, speed_ms, output_fps = get_processor().process(
            input_path, output_path, cb, video_db_id=job_id, stockmass_cm=stockmass_cm
        )
        if UPLOAD_TTL_HOURS == 0:
            Path(input_path).unlink(missing_ok=True)
        with _lock:
            jobs[job_id].status = "done"
            jobs[job_id].progress = 100
            jobs[job_id].gait_detected = detected_gait
            jobs[job_id].speed_ms = speed_ms
            jobs[job_id].output_fps = output_fps
            if not jobs[job_id].camera_angle and detected_angle:
                jobs[job_id].camera_angle = detected_angle
            final_snapshot = jobs[job_id].model_copy()
        try:
            _upsert_video_sync(
                final_snapshot, "done",
                gait_detected=detected_gait,
                camera_angle_detected=detected_angle,
            )
        except Exception:
            logger.exception("Video-DB-Update (done) fehlgeschlagen für job %s", job_id)
    except Exception as exc:
        logger.exception("Verarbeitung fehlgeschlagen für job %s", job_id)
        err_snapshot = None
        with _lock:
            if job_id in jobs:
                jobs[job_id].status = "error"
                jobs[job_id].message = f"Fehler: {exc}"
                err_snapshot = jobs[job_id].model_copy()
        if err_snapshot:
            try:
                _upsert_video_sync(err_snapshot, "error")
            except Exception:
                logger.exception("Video-DB-Update (error) fehlgeschlagen für job %s", job_id)


# Eine Warteschlange, ein Worker: immer nur ein Video gleichzeitig (Sprint 3, R3.3)
_queue = JobQueue(_run_processing)


def _queue_message(ahead: int) -> str:
    if ahead <= 0:
        return "Warte auf Verarbeitung..."
    return f"In der Warteschlange – {ahead} Video{'s' if ahead != 1 else ''} davor"


def _enqueue(job_id: str) -> None:
    """Job in die DB schreiben (überlebt Neustarts) und in die Warteschlange stellen."""
    with _lock:
        job = jobs[job_id]
        job.status = "queued"
        job.progress = 0
        snapshot = job.model_copy()
    try:
        _upsert_video_sync(snapshot, "queued")
    except Exception:
        logger.exception("Video-DB-Insert (queued) fehlgeschlagen für job %s", job_id)
    ahead = _queue.submit(job_id)
    with _lock:
        jobs[job_id].message = _queue_message(ahead)


def _recover_unfinished_jobs() -> None:
    """Beim Start: Jobs, die beim Herunterfahren warteten oder liefen, neu einreihen –
    sofern die Upload-Datei noch existiert. Sonst als Fehler markieren (vorher
    verschwanden sie stillschweigend)."""
    try:
        import psycopg  # type: ignore
        with psycopg.connect(_DB_URL_SYNC) as conn, conn.cursor() as cur:
            cur.execute("""
                SELECT job_id, filename, horse_name, gait_label, camera_angle, output_path,
                       created_at, user_id, COALESCE(is_training_contribution, FALSE),
                       COALESCE(training_consent, FALSE), stockmass_cm
                FROM videos WHERE status IN ('queued', 'processing') ORDER BY created_at
            """)
            rows = cur.fetchall()
            for (job_id, filename, horse, gait, angle, out, created, uid, is_tc, tc, stock) in rows:
                uploads = sorted(p for p in UPLOADS_DIR.glob(f"{job_id}*") if ".tmp." not in p.name)
                if not uploads:
                    cur.execute(
                        "UPDATE videos SET status = 'error', message = %s WHERE job_id = %s",
                        ("Verarbeitung durch Neustart abgebrochen – bitte erneut hochladen.", job_id),
                    )
                    logger.warning("Job %s: Upload fehlt nach Neustart – als Fehler markiert", job_id)
                    continue
                for tmp in OUTPUTS_DIR.glob(f"{job_id}*.tmp.*"):
                    tmp.unlink(missing_ok=True)
                # Teilweise geschriebene Frames verwerfen, der Lauf beginnt von vorn
                cur.execute("DELETE FROM keypoints WHERE frame_id IN "
                            "(SELECT id FROM frames WHERE video_id = %s)", (job_id,))
                cur.execute("DELETE FROM frames WHERE video_id = %s", (job_id,))
                with _lock:
                    jobs[job_id] = JobState(
                        job_id=job_id, input_path=str(uploads[0]),
                        output_path=out or str(OUTPUTS_DIR / f"{job_id}.mp4"),
                        filename=filename or "", horse_name=horse, gait_label=gait,
                        camera_angle=angle, user_id=uid, is_training_contribution=bool(is_tc),
                        training_consent=bool(tc), stockmass_cm=stock,
                        created_at=created or datetime.now(timezone.utc).replace(tzinfo=None),
                    )
                logger.info("Job %s nach Neustart neu eingereiht", job_id)
            conn.commit()
        for row in rows:
            if row[0] in jobs and jobs[row[0]].status == "queued":
                _enqueue(row[0])
    except Exception:
        logger.exception("Wiederaufnahme unterbrochener Jobs fehlgeschlagen")


def _cleanup_expired_outputs() -> None:
    """Löscht Output-Dateien, die älter als OUTPUT_TTL_HOURS sind; setzt Status auf 'expired'."""
    while True:
        time.sleep(3600)
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        # K4: Unter Lock nur IDs + Pfade sammeln und Status setzen; Dateien außerhalb löschen
        paths_to_delete: list[Path] = []
        with _lock:
            for job in jobs.values():
                if job.status not in ("done", "expired"):
                    continue
                age_hours = (now - job.created_at).total_seconds() / 3600
                if age_hours >= OUTPUT_TTL_HOURS:
                    output = Path(job.output_path)
                    if output.exists():
                        paths_to_delete.append(output)
                    job.status = "expired"
                    job.message = f"Ausgabedatei nach {OUTPUT_TTL_HOURS}h automatisch gelöscht."
        # Dateisystem-Operationen außerhalb des Locks ausführen
        for output in paths_to_delete:
            output.unlink(missing_ok=True)

        # Upload-Dateien bereinigen, wenn UPLOAD_TTL_HOURS > 0
        if UPLOAD_TTL_HOURS > 0:
            upload_paths: list[Path] = []
            with _lock:
                for job in jobs.values():
                    age_hours = (now - job.created_at).total_seconds() / 3600
                    if age_hours >= UPLOAD_TTL_HOURS and job.input_path:
                        p = Path(job.input_path)
                        if p.exists():
                            upload_paths.append(p)
                            job.input_path = ""
            for p in upload_paths:
                p.unlink(missing_ok=True)


threading.Thread(target=_cleanup_expired_outputs, daemon=True, name="ttl-cleanup").start()


async def _require_owner(job_id: str, user: Optional[User], db: AsyncSession) -> None:
    """Videos mit Besitzer dürfen nur Besitzer oder Admin ändern (Sprint 3, R3.1).
    Ohne Besitzer (anonymer Upload) bleibt das Video für alle änderbar – die App ist
    ohne Login nutzbar."""
    owner = (await db.execute(
        select(Video.user_id).where(Video.job_id == job_id)
    )).scalar_one_or_none()
    if owner is None:
        with _lock:
            job = jobs.get(job_id)
        owner = job.user_id if job else None
    if owner is None:
        return
    if user is None:
        raise HTTPException(401, "Anmeldung erforderlich – das Video gehört einem Konto.")
    if user.id != owner and not await is_admin(user, db):
        raise HTTPException(403, "Nur der Besitzer darf dieses Video ändern.")


async def _output_stride(db: AsyncSession, job_id: str) -> int:
    """Jedes wievielte Quellbild im Ausgabevideo steht (Altjobs ohne Angabe: fest 2)."""
    stride = (await db.execute(
        select(Video.output_stride).where(Video.job_id == job_id)
    )).scalar_one_or_none()
    return int(stride) if stride and stride > 0 else LEGACY_VID_STRIDE
