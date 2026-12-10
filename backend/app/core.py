import logging
import re
import threading
import time
from pathlib import Path
from typing import Optional

from fastapi import Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .auth import get_optional_user_or_local, is_admin
from .database import get_db
from .config import OUTPUT_TTL_HOURS, UPLOAD_TTL_HOURS, OUTPUTS_DIR, UPLOADS_DIR, LEGACY_VID_STRIDE
from .db_models import User, Video
from .models import (
    JobState,
)
from . import job_store
from .job_queue import JobQueue
from .video_processor import get_processor


logger = logging.getLogger(__name__)


_DB_URL_SYNC = job_store.DB_URL_SYNC


_UUID_RE = re.compile(
    r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', re.I
)


def _require_job_id(job_id: str) -> None:
    if not _UUID_RE.match(job_id):
        raise HTTPException(400, "Ungültige Job-ID.")


ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


ALLOWED_GAITS = {"Tölt", "Trab", "Schritt", "Galopp", "Rennpass", "Gemischt"}


# Kanonische Codes – so liefert sie auch die automatische Erkennung (video_processor)
# und so heißen die Schlüssel in den Locales (upload.angles.*).
ALLOWED_ANGLES = {"seitlich_links", "seitlich_rechts", "schraeg_vorn", "schraeg_hinten", "frontal"}


# Normalisierungstabellen – akzeptieren Lowercase/ASCII-Varianten aus dem Frontend
_GAIT_NORMALIZE: dict[str, str] = {
    "toelt": "Tölt", "tölt": "Tölt", "tolt": "Tölt",
    "trab": "Trab",
    "schritt": "Schritt",
    "galopp": "Galopp",
    "rennpass": "Rennpass",
}


_ANGLE_NORMALIZE: dict[str, str] = {
    "schräg_vorn":          "schraeg_vorn",
    "schräg_hinten":        "schraeg_hinten",
    # frühere Anzeigenamen, die die API bis R3.4 als einzige akzeptierte
    "seitenansicht links":  "seitlich_links",
    "seitenansicht rechts": "seitlich_rechts",
    "schräg von vorne":     "schraeg_vorn",
    "schräg von hinten":    "schraeg_hinten",
    "frontalansicht":       "frontal",
}


def _normalize_gait(value: str | None) -> str | None:
    if not value:
        return None
    return _GAIT_NORMALIZE.get(value.lower(), value)


def _normalize_angle(value: str | None) -> str | None:
    if not value:
        return None
    key = value.strip().lower()
    return _ANGLE_NORMALIZE.get(key, key)


def _recover_completed_jobs() -> None:
    """Beim Start: Ausgabe-MP4s ohne DB-Eintrag nachtragen (Altbestand vor der DB).

    Der Job-Zustand liegt seit R3.4 nur noch in der DB – hier geht es nur um
    Dateien, für die es (noch) keine Zeile in ``videos`` gibt.
    """
    try:
        with job_store._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT job_id FROM videos")
            known = {row[0] for row in cur.fetchall()}
    except Exception:
        logger.exception("Dateisystem-Recovery übersprungen – DB nicht erreichbar")
        return

    for mp4 in OUTPUTS_DIR.glob("*.mp4"):
        # Exakt {job_id}.mp4 – sonst würde die Zwischendatei {job_id}.mp4.tmp.mp4 eines
        # abgebrochenen Jobs als „done“ wiederhergestellt (kaputte Ausgabe, ohne Metadaten).
        job_id = mp4.name.split('.')[0]
        if not _UUID_RE.match(job_id) or mp4.name != f"{job_id}.mp4" or job_id in known:
            continue
        try:
            job_store.create_sync(JobState(
                job_id=job_id, input_path="", output_path=str(mp4), status="done",
                progress=100, message="Analyse abgeschlossen!",
            ))
            logger.info("Ausgabe %s ohne DB-Eintrag gefunden – nachgetragen", mp4.name)
        except Exception:
            logger.exception("DB-Eintrag für Recovery-Job %s fehlgeschlagen", job_id)


def _process_job(job_id: str) -> None:
    job = job_store.get_sync(job_id)
    if job is None:  # gelöscht, während er in der Warteschlange stand
        logger.info("Job %s vor der Verarbeitung gelöscht – übersprungen", job_id)
        return
    job_store.update_sync(job_id, status="processing", progress=0,
                          message="Verarbeitung gestartet...")

    try:
        # Reste eines früheren Laufs (volle Neuanalyse / Neustart) entfernen –
        # annotierte Frames bleiben erhalten (siehe job_store.prepare_rerun_sync)
        kept = job_store.prepare_rerun_sync(job_id)
        if kept:
            logger.info("Job %s: %d annotierte Frames bleiben bei der Neuanalyse erhalten", job_id, kept)
        detected_gait, detected_angle, speed_ms, output_fps = get_processor().process(
            job.input_path, job.output_path, job_store.ProgressWriter(job_id),
            video_db_id=job_id, stockmass_cm=job.stockmass_cm,
        )
        # keep_original (Huf-Validierung, Testvideos): Original nie automatisch löschen
        if UPLOAD_TTL_HOURS == 0 and not job.keep_original:
            Path(job.input_path).unlink(missing_ok=True)
        message = "Analyse abgeschlossen!"
        try:
            stale = job_store.finish_rerun_sync(job_id)
        except Exception:
            logger.exception("Nachbereitung für Job %s fehlgeschlagen", job_id)
            stale = 0
        if stale:
            message += (f" {stale} annotierte Frame{'s' if stale != 1 else ''} ohne neue Erkennung"
                        " (Annotation bleibt erhalten).")
        done = dict(status="done", progress=100, message=message,
                    gait_detected=detected_gait, speed_ms=speed_ms, output_fps=output_fps)
        if UPLOAD_TTL_HOURS == 0 and not job.keep_original:
            done["input_path"] = ""
        # Erkannten Winkel nur verwenden, wenn der Nutzer keinen angegeben hat
        if not job.camera_angle and detected_angle:
            done["camera_angle"] = detected_angle
        if not job_store.update_sync(job_id, **done):
            logger.info("Job %s während der Verarbeitung gelöscht", job_id)
    except Exception as exc:
        logger.exception("Verarbeitung fehlgeschlagen für job %s", job_id)
        try:
            job_store.update_sync(job_id, status="error", message=f"Fehler: {exc}")
        except Exception:
            logger.exception("Fehlerstatus für job %s nicht gespeichert", job_id)


# Eine Warteschlange, ein Worker: immer nur ein Video gleichzeitig (Sprint 3, R3.3)
_queue = JobQueue(_process_job)


def _probe_video(path: str) -> tuple[float, int]:
    """(fps, Bildanzahl) einer Videodatei; (0, 0), wenn sie sich nicht öffnen lässt."""
    import cv2  # type: ignore
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return 0.0, 0
        return float(cap.get(cv2.CAP_PROP_FPS) or 0.0), int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()


def _queue_message(ahead: int) -> str:
    if ahead <= 0:
        return "Warte auf Verarbeitung..."
    return f"In der Warteschlange – {ahead} Video{'s' if ahead != 1 else ''} davor"


def _queued_status_message(job_id: str) -> str | None:
    """Live-Meldung für einen wartenden Job (None = nicht in der Warteschlange)."""
    ahead = _queue.position(job_id)
    if ahead is None:
        return None
    return _queue_message(ahead)


def _enqueue(job_id: str) -> None:
    """Job als wartend markieren und in die Warteschlange stellen (Zeile existiert schon)."""
    job_store.update_sync(job_id, status="queued", progress=0, message=_queue_message(0))
    _queue.submit(job_id)


def _recover_unfinished_jobs() -> None:
    """Beim Start: Jobs, die beim Herunterfahren warteten oder liefen, neu einreihen –
    sofern die Upload-Datei noch existiert. Sonst als Fehler markieren."""
    try:
        requeue: list[str] = []
        with job_store._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT job_id, input_path, output_path FROM videos "
                        "WHERE status IN ('queued', 'processing') ORDER BY created_at")
            for job_id, input_path, output_path in cur.fetchall():
                if input_path and Path(input_path).is_file():
                    upload = input_path
                else:
                    found = sorted(p for p in UPLOADS_DIR.glob(f"{job_id}*") if ".tmp." not in p.name)
                    upload = str(found[0]) if found else ""
                if not upload:
                    cur.execute(
                        "UPDATE videos SET status = 'error', message = %s WHERE job_id = %s",
                        ("Verarbeitung durch Neustart abgebrochen – bitte erneut hochladen.", job_id),
                    )
                    logger.warning("Job %s: Upload fehlt nach Neustart – als Fehler markiert", job_id)
                    continue
                for tmp in OUTPUTS_DIR.glob(f"{job_id}*.tmp.*"):
                    tmp.unlink(missing_ok=True)
                # Teilweise geschriebene Frames verwirft der Worker vor dem neuen Lauf
                # (job_store.prepare_rerun_sync) – annotierte Frames bleiben dabei erhalten.
                cur.execute("UPDATE videos SET input_path = %s, output_path = %s WHERE job_id = %s",
                            (upload, output_path or str(OUTPUTS_DIR / f"{job_id}.mp4"), job_id))
                requeue.append(job_id)
                logger.info("Job %s nach Neustart neu eingereiht", job_id)
            conn.commit()
        for job_id in requeue:
            _enqueue(job_id)
    except Exception:
        logger.exception("Wiederaufnahme unterbrochener Jobs fehlgeschlagen")


def _cleanup_expired_files() -> None:
    """Ausgaben nach OUTPUT_TTL_HOURS löschen (Status 'expired'), Uploads nach
    UPLOAD_TTL_HOURS (falls > 0). Alter = seit der letzten Verarbeitung
    (processed_at, seit 0005 – sonst würde die Ausgabe einer vollen Neuanalyse eines alten
    Videos sofort gelöscht), für Altjobs ohne processed_at seit dem Upload (created_at)."""
    with job_store._connect() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE videos SET status = 'expired', message = %s "
            "WHERE status = 'done' "
            "AND COALESCE(processed_at, created_at) < now() - make_interval(hours => %s) "
            "RETURNING output_path",
            (f"Ausgabedatei nach {OUTPUT_TTL_HOURS}h automatisch gelöscht.", OUTPUT_TTL_HOURS),
        )
        outputs = [r[0] for r in cur.fetchall()]
        uploads: list[str] = []
        if UPLOAD_TTL_HOURS > 0:
            cur.execute(
                "UPDATE videos v SET input_path = '' FROM "
                "(SELECT job_id, input_path FROM videos WHERE input_path <> '' "
                " AND NOT keep_original "
                " AND status NOT IN ('queued', 'processing') "
                " AND COALESCE(processed_at, created_at) < now() - make_interval(hours => %s)"
                " FOR UPDATE) old "
                "WHERE v.job_id = old.job_id RETURNING old.input_path",
                (UPLOAD_TTL_HOURS,),
            )
            uploads = [r[0] for r in cur.fetchall()]
        conn.commit()
    # Dateien erst nach dem Commit löschen
    for p in (*outputs, *uploads):
        if p:
            Path(p).unlink(missing_ok=True)


def _cleanup_loop() -> None:
    while True:
        time.sleep(3600)
        try:
            _cleanup_expired_files()
        except Exception:
            logger.exception("TTL-Bereinigung fehlgeschlagen")


threading.Thread(target=_cleanup_loop, daemon=True, name="ttl-cleanup").start()


def can_see(user, admin: bool, owner_id: Optional[int]) -> bool:
    """Sichtbarkeit eines Videos (Rollenmodell):
    Admin (Konto oder LOCAL_ADMIN) → alles; angemeldeter Standardbenutzer → nur eigene;
    anonym (nur möglich bei AUTH_REQUIRED=false) → nur Videos ohne Besitzer."""
    if admin:
        return True
    if user is None:
        return owner_id is None
    return owner_id is not None and owner_id == user.id


def video_scope(user, admin: bool):
    """SQL-Bedingung auf Video für can_see (None = keine Einschränkung)."""
    if admin:
        return None
    if user is None:
        return Video.user_id.is_(None)
    return Video.user_id == user.id


async def _require_owner(job_id: str, user: Optional[User], db: AsyncSession) -> None:
    """Zugriff auf ein Video (lesen und ändern) nur für Besitzer oder Admin.
    Videos ohne Besitzer: nur Admin – und anonyme Anfragen im offenen Betrieb
    (AUTH_REQUIRED=false, wie vor dem Rollenmodell). Der lokale Admin (LOCAL_ADMIN)
    gilt als Admin. Nicht vorhandene Videos lässt die Prüfung durch (Route → 404)."""
    if await is_admin(user, db):
        return
    owner = (await db.execute(
        select(Video.user_id).where(Video.job_id == job_id)
    )).scalar_one_or_none()
    if owner is None:
        if user is None:
            return
        # ohne Besitzer oder nicht vorhanden – für Standardbenutzer gleich behandelt
        raise HTTPException(404, "Video nicht gefunden.")
    if user is None:
        raise HTTPException(401, "Anmeldung erforderlich – das Video gehört einem Konto.")
    if user.id != owner:
        raise HTTPException(403, "Kein Zugriff – das Video gehört einem anderen Benutzer.")


async def require_job_access(
    job_id: str,
    db: AsyncSession = Depends(get_db),
    user=Depends(get_optional_user_or_local),
) -> None:
    """Route-Dependency für alle {job_id}-Endpunkte: gültige ID + Besitzer/Admin."""
    _require_job_id(job_id)
    await _require_owner(job_id, user, db)


async def _output_stride(db: AsyncSession, job_id: str) -> int:
    """Jedes wievielte Quellbild im Ausgabevideo steht (Altjobs ohne Angabe: fest 2)."""
    stride = (await db.execute(
        select(Video.output_stride).where(Video.job_id == job_id)
    )).scalar_one_or_none()
    return int(stride) if stride and stride > 0 else LEGACY_VID_STRIDE
