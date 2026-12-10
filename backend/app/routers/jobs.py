import asyncio
import uuid
from pathlib import Path
from typing import List, Optional

import aiofiles
from fastapi import BackgroundTasks, Body, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..auth import get_optional_user, get_optional_user_or_local, is_admin
from ..config import MAX_UPLOAD_MB, OUTPUTS_DIR, UPLOADS_DIR
from ..database import get_db
from ..db_models import Annotation, Frame, Keypoint, User, Video
from ..models import (
    AppStats, FrameKeypoints, JobState, JobStatus,
    KeypointEntry, UploadResponse, VideoListItem, VideoMetadataUpdate,
)
from fastapi import APIRouter
from ..coco_export import _COCO_KEYPOINT_NAMES
from ..gait_detector import SPEED_NOTE
from ..disciplines import DISCIPLINES, ROUNDS, normalize_discipline, normalize_round
from ..job_store import get_job, list_jobs
from ..original_video import frame_jpeg, image_stride, original_path
from .. import job_store
from ..core import ALLOWED_ANGLES, ALLOWED_EXTENSIONS, ALLOWED_GAITS, _enqueue, _normalize_angle, _normalize_gait, _output_stride, _queued_status_message, _probe_video, _require_job_id, _require_owner, can_see, logger, require_job_access

router = APIRouter()


def _check_suffix(file: UploadFile) -> str:
    """Dateiendung prüfen (gleiche Formate für Upload und volle Neuanalyse)."""
    suffix = Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Format nicht unterstützt: {suffix}")
    return suffix


async def _save_upload(file: UploadFile, dest: str) -> None:
    """Upload gestreamt speichern; Grenze beim Kopieren prüfen statt danach (Sprint 3, R3.1).
    Anfragen mit zu großem Content-Length weist schon die Middleware _limit_upload_size ab."""
    limit = MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    async with aiofiles.open(dest, "wb") as fp:
        while chunk := await file.read(1024 * 1024):
            written += len(chunk)
            if written > limit:
                break
            await fp.write(chunk)
    if written > limit:
        Path(dest).unlink(missing_ok=True)
        raise HTTPException(413, f"Datei zu groß. Maximum: {MAX_UPLOAD_MB} MB")


def _check_competition(discipline: Optional[str], competition_round: Optional[str]):
    """Disziplin/Runde normalisieren und prüfen (R4.4). Leere Werte → None."""
    d, r = normalize_discipline(discipline), normalize_round(competition_round)
    if d is not None and d not in DISCIPLINES:
        raise HTTPException(400, f"Unbekannte Disziplin: {d}. Erlaubt: {', '.join(DISCIPLINES)}")
    if r is not None and r not in ROUNDS:
        raise HTTPException(400, f"Unbekannte Runde: {r}. Erlaubt: {', '.join(ROUNDS)}")
    return d, r


@router.post("/api/upload", response_model=UploadResponse)
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    horse_name: Optional[str] = Form(None),
    gait_label: Optional[str] = Form(None),
    camera_angle: Optional[str] = Form(None),
    is_training_contribution: bool = Form(False),
    training_consent: bool = Form(False),
    stockmass_cm: Optional[int] = Form(None),
    discipline: Optional[str] = Form(None),
    competition_round: Optional[str] = Form(None),
    current_user: Optional[User] = Depends(get_optional_user),
) -> UploadResponse:
    suffix = _check_suffix(file)

    gait_label = _normalize_gait(gait_label)
    camera_angle = _normalize_angle(camera_angle)

    if gait_label and gait_label not in ALLOWED_GAITS:
        raise HTTPException(400, f"Unbekannte Gangart: {gait_label}. Erlaubt: {', '.join(sorted(ALLOWED_GAITS))}")
    if camera_angle and camera_angle not in ALLOWED_ANGLES:
        raise HTTPException(400, f"Unbekannter Kamerawinkel: {camera_angle}. Erlaubt: {', '.join(sorted(ALLOWED_ANGLES))}")
    if is_training_contribution and not training_consent:
        raise HTTPException(422, "Lernfreigabe erfordert explizite Zustimmung.")
    if training_consent:
        is_training_contribution = True
    if stockmass_cm is not None and not (80 <= stockmass_cm <= 200):
        raise HTTPException(422, "Stockmaß muss zwischen 80 und 200 cm liegen.")
    discipline, competition_round = _check_competition(discipline, competition_round)

    job_id = str(uuid.uuid4())
    input_path = str(UPLOADS_DIR / f"{job_id}{suffix}")
    output_path = str(OUTPUTS_DIR / f"{job_id}.mp4")

    await _save_upload(file, input_path)

    job = JobState(
            job_id=job_id,
            input_path=input_path,
            output_path=output_path,
            filename=file.filename or "video",
            horse_name=horse_name,
            gait_label=gait_label,
            camera_angle=camera_angle,
            user_id=current_user.id if current_user else None,
            is_training_contribution=is_training_contribution,
            training_consent=training_consent,
            stockmass_cm=stockmass_cm,
            discipline=discipline,
            competition_round=competition_round,
        )
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, job_store.create_sync, job)
    await loop.run_in_executor(None, _enqueue, job_id)
    return UploadResponse(job_id=job_id, filename=file.filename or "video")


@router.get("/api/status/{job_id}", response_model=JobStatus, dependencies=[Depends(require_job_access)])
async def get_status(job_id: str, db: AsyncSession = Depends(get_db)) -> JobStatus:
    _require_job_id(job_id)
    job = await get_job(db, job_id)
    if not job:
        raise HTTPException(404, "Job nicht gefunden.")
    message = job.message
    if job.status == "queued":
        message = _queued_status_message(job_id) or message
    return JobStatus(
        job_id=job.job_id,
        status=job.status,
        progress=job.progress,
        message=message,
        gait_detected=job.gait_detected,
        horse_name=job.horse_name,
        gait_label=job.gait_label,
        camera_angle=job.camera_angle,
        stockmass_cm=job.stockmass_cm,
        speed_ms=job.speed_ms,
        output_fps=job.output_fps,
        discipline=job.discipline,
        competition_round=job.competition_round,
        pose_model=job.pose_model,
        pose_model_sha256=job.pose_model_sha256,
        speed_note=SPEED_NOTE if job.speed_ms is not None else None,
    )


@router.get("/api/videos", response_model=List[VideoListItem])
async def list_videos(
    db: AsyncSession = Depends(get_db),
    user=Depends(get_optional_user_or_local),
) -> List[VideoListItem]:
    admin = await is_admin(user, db)
    snapshot = [j for j in await list_jobs(db) if can_see(user, admin, j.user_id)]

    # Annotierte Job-IDs in einer Batch-Abfrage ermitteln
    job_ids = [j.job_id for j in snapshot]
    annotated_ids: set[str] = set()
    if job_ids:
        try:
            ann_result = await db.execute(
                select(Frame.video_id).distinct()
                .join(Annotation, Annotation.frame_id == Frame.id)
                .where(Frame.video_id.in_(job_ids))
            )
            annotated_ids = {row[0] for row in ann_result}
        except Exception:
            logger.exception("Annotation-Count-Abfrage fehlgeschlagen")

    return [
        VideoListItem(
            job_id=j.job_id,
            filename=j.filename,
            horse_name=j.horse_name,
            gait_label=j.gait_label,
            camera_angle=j.camera_angle,
            status=j.status,
            gait_detected=j.gait_detected,
            progress=j.progress,
            message=j.message,
            created_at=j.created_at.isoformat(),
            is_training_contribution=j.is_training_contribution,
            training_consent=j.training_consent,
            is_annotated=j.job_id in annotated_ids,
            stockmass_cm=j.stockmass_cm,
            speed_ms=j.speed_ms,
            output_fps=j.output_fps,
            discipline=j.discipline,
            competition_round=j.competition_round,
            pose_model=j.pose_model,
            pose_model_sha256=j.pose_model_sha256,
            speed_note=SPEED_NOTE if j.speed_ms is not None else None,
        )
        for j in snapshot
    ]


@router.get("/api/download/{job_id}", dependencies=[Depends(require_job_access)])
async def download_result(job_id: str, db: AsyncSession = Depends(get_db)) -> FileResponse:
    _require_job_id(job_id)
    job = await get_job(db, job_id)
    if not job or job.status != "done":
        raise HTTPException(404, "Ergebnis nicht verfügbar.")
    if not Path(job.output_path).exists():
        raise HTTPException(404, "Ausgabedatei nicht gefunden.")
    return FileResponse(
        job.output_path,
        media_type="video/mp4",
        filename=f"toeltonaut_{job_id[:8]}.mp4",
    )


@router.delete("/api/job/{job_id}")
async def delete_job(
    job_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_user_or_local),
) -> dict:
    _require_job_id(job_id)
    await _require_owner(job_id, current_user, db)
    job = await get_job(db, job_id)

    # Alle Dateien des Jobs löschen: Upload, Ausgabe, Zwischendateien (*.tmp.*) und
    # Neuanalyse-Kopie ({job_id}_reanalyse.mp4). job_id ist als UUID geprüft → glob sicher.
    paths = [*UPLOADS_DIR.glob(f"{job_id}*"), *OUTPUTS_DIR.glob(f"{job_id}*")]
    if job:
        paths += [Path(p) for p in (job.input_path, job.output_path) if p]
    for p in paths:
        if p.is_file():
            p.unlink(missing_ok=True)

    # DB-Eintrag prüfen und löschen – CASCADE entfernt frames/keypoints/annotations
    result = await db.execute(delete(Video).where(Video.job_id == job_id))
    await db.commit()

    deleted_rows = result.rowcount if isinstance(result.rowcount, int) else 0
    if not job and deleted_rows == 0:
        raise HTTPException(404, "Job nicht gefunden.")

    return {"deleted": job_id}


@router.patch("/api/job/{job_id}/metadata", response_model=dict)
async def update_job_metadata(
    job_id: str,
    body: VideoMetadataUpdate,
    db: AsyncSession = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_user_or_local),
) -> dict:
    _require_job_id(job_id)
    await _require_owner(job_id, current_user, db)
    job = await get_job(db, job_id)
    if not job:
        raise HTTPException(404, "Job nicht gefunden.")

    # Validate
    if body.gait_label is not None and body.gait_label != "" and body.gait_label not in ALLOWED_GAITS:
        raise HTTPException(400, f"Unbekannte Gangart: {body.gait_label}")
    if body.camera_angle:
        body.camera_angle = _normalize_angle(body.camera_angle)
        if body.camera_angle not in ALLOWED_ANGLES:
            raise HTTPException(400, f"Unbekannte Kameraposition: {body.camera_angle}. "
                                     f"Erlaubt: {', '.join(sorted(ALLOWED_ANGLES))}")

    # Build update dict – only fields that are explicitly set (not None)
    values = {k: v for k, v in body.model_dump().items() if v is not None}
    # Wettkampf-Kontext: leerer String = Angabe entfernen
    if body.discipline is not None or body.competition_round is not None:
        d, r = _check_competition(body.discipline, body.competition_round)
        if body.discipline is not None:
            values["discipline"] = d
        if body.competition_round is not None:
            values["competition_round"] = r
    if values:
        await db.execute(
            update(Video)
            .where(Video.job_id == job_id)
            .values(**values)
        )
        await db.commit()

    return {"updated": job_id}


@router.get("/api/stats", response_model=AppStats)
async def get_stats(
    db: AsyncSession = Depends(get_db),
    user=Depends(get_optional_user_or_local),
) -> AppStats:
    admin = await is_admin(user, db)
    snapshot = [j for j in await list_jobs(db) if can_see(user, admin, j.user_id)]

    total_videos = len(snapshot)
    done_videos = sum(1 for j in snapshot if j.status == "done")
    training_contributions = sum(1 for j in snapshot if j.is_training_contribution and j.training_consent)

    gait_distribution: dict[str, int] = {}
    for j in snapshot:
        gait = j.gait_detected or j.gait_label
        if gait:
            gait_distribution[gait] = gait_distribution.get(gait, 0) + 1

    return AppStats(
        total_videos=total_videos,
        done_videos=done_videos,
        training_contributions=training_contributions,
        gait_distribution=gait_distribution,
        avg_toelt_score=None,
    )


@router.post("/api/job/{job_id}/reanalyse")
async def reanalyse_job(
    job_id: str,
    body: dict = Body({}),
    background_tasks: BackgroundTasks = ...,
    db: AsyncSession = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_user_or_local),
) -> dict:
    """Schnelle Neuanalyse (mode='gait-only', Standard): Gangart-Erkennung auf den
    gespeicherten Keypoints, ~2 Sek.
    mode='full' → 422: die volle Neuanalyse läuft über POST /api/job/{id}/reanalyse-full
    mit erneut hochgeladenem Originalvideo."""
    import cv2 as _cv2  # type: ignore
    from collections import Counter as _Counter
    from ..horse10_schema import FETLOCK_INDICES
    from ..gait_detector import GaitDetector

    mode = body.get("mode", "gait-only")
    _require_job_id(job_id)
    await _require_owner(job_id, current_user, db)
    job = await get_job(db, job_id)
    if not job or job.status not in ("done", "expired"):
        raise HTTPException(404, "Job nicht gefunden oder noch nicht abgeschlossen.")

    # ── Vollständige Neuanalyse ─────────────────────────────────────────────
    # Braucht das Originalvideo (das Ausgabevideo hat 30 fps und das eingezeichnete
    # Skelett – beides verfälscht die Pose-Schätzung). Das Original wird nach der
    # Verarbeitung gelöscht → erneut hochladen über /reanalyse-full.
    if mode == "full":
        raise HTTPException(
            422,
            "Volle Neuanalyse braucht das Originalvideo – bitte die Datei erneut hochladen "
            f"(POST /api/job/{job_id}/reanalyse-full, Feld 'file').",
        )

    # ── Schnelle Neuanalyse (nur Gangart auf gespeicherten Keypoints) ───────
    if job.status != "done":
        raise HTTPException(404, "Job nicht gefunden oder noch nicht abgeschlossen.")

    frames_result = await db.execute(
        select(Frame).where(Frame.video_id == job_id).order_by(Frame.frame_nr)
    )
    frames = frames_result.scalars().all()
    if not frames:
        raise HTTPException(404, "Keine Frame-Daten in der Datenbank.")

    frame_ids = [f.id for f in frames]
    kp_result = await db.execute(
        select(Keypoint).where(Keypoint.frame_id.in_(frame_ids))
    )
    kp_by_frame_id: dict[int, list] = {}
    for kp in kp_result.scalars().all():
        kp_by_frame_id.setdefault(kp.frame_id, []).extend(
            kp.data if isinstance(kp.data, list) else []
        )

    # Video-Dimensionen (für normiert→Pixel)
    vid_w, vid_h = 1920, 1080
    if job.output_path and Path(job.output_path).exists():
        _cap = _cv2.VideoCapture(job.output_path)
        if _cap.isOpened():
            vid_w = int(_cap.get(_cv2.CAP_PROP_FRAME_WIDTH)) or 1920
            vid_h = int(_cap.get(_cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
        _cap.release()

    kp_name_to_idx = {name: i for i, name in enumerate(_COCO_KEYPOINT_NAMES)}

    if len(frames) >= 2:
        span_ms = (frames[-1].timestamp_ms or 0) - (frames[0].timestamp_ms or 0)
        fps = (len(frames) - 1) * 1000.0 / span_ms if span_ms > 0 else 25.0
    else:
        fps = 25.0

    # Alle Frames sind bereits stride-gefiltert → vid_stride=1 für GaitDetector
    detector = GaitDetector(fps=fps, vid_stride=1, fetlock_indices=FETLOCK_INDICES)

    _DEBOUNCE = 10
    current_gait: str | None = None
    pending_gait: str | None = None
    pending_count = 0
    frame_gaits: dict[int, str | None] = {}

    for frame in frames:
        kp_list = kp_by_frame_id.get(frame.id, [])
        is_sv = frame.is_side_view if frame.is_side_view is not None else True

        # Normierte Named-KPs → indizierte Pixel-Tupel (bbox = ganzer Frame)
        kp_name_map = {e["name"]: e for e in kp_list if isinstance(e, dict) and "name" in e}
        indexed: list[tuple[int, int]] = [(0, 0)] * len(_COCO_KEYPOINT_NAMES)
        for name, idx in kp_name_to_idx.items():
            e = kp_name_map.get(name)
            if e:
                indexed[idx] = (int(float(e.get("x", 0)) * vid_w), int(float(e.get("y", 0)) * vid_h))

        detector.update(indexed, (0, 0, vid_w, vid_h), is_side_view=is_sv)
        result = detector.detect()

        if result.name != "---":
            if result.name == pending_gait:
                pending_count += 1
            else:
                pending_gait = result.name
                pending_count = 1
            if pending_count >= _DEBOUNCE and pending_gait != current_gait:
                current_gait = pending_gait

        frame_gaits[frame.id] = current_gait

    # Frames in DB aktualisieren
    updated = 0
    for frame in frames:
        new_gait = frame_gaits.get(frame.id)
        if new_gait != frame.gait:
            frame.gait = new_gait
            updated += 1
    if updated:
        await db.commit()

    # Dominant-Gangart auf Video aktualisieren
    gait_counts = _Counter(g for g in frame_gaits.values() if g)
    dominant = gait_counts.most_common(1)[0][0] if gait_counts else None
    if dominant != job.gait_detected:
        await db.execute(update(Video).where(Video.job_id == job_id).values(gait_detected=dominant))
        await db.commit()

    return {
        "job_id": job_id,
        "updated_frames": updated,
        "total_frames": len(frames),
        "dominant_gait": dominant,
    }


@router.get("/api/frame/{job_id}/{frame_nr}", dependencies=[Depends(require_job_access)])
async def get_frame(job_id: str, frame_nr: int, db: AsyncSession = Depends(get_db)) -> Response:
    """Extrahiert einen Frame aus dem Output-Video und gibt ihn als JPEG zurück."""
    _require_job_id(job_id)
    import cv2  # type: ignore

    job = await get_job(db, job_id)
    if not job or job.status != "done":
        raise HTTPException(404, "Job nicht gefunden oder noch nicht abgeschlossen.")

    # Aufbewahrtes Original (Huf-Validierung): jedes analysierte Bild, nicht nur das Ausgabe-Raster
    original = await original_path(db, job_id)
    if original:
        jpeg = await asyncio.get_running_loop().run_in_executor(None, frame_jpeg, original, frame_nr)
        if jpeg is None:
            raise HTTPException(416, f"Frame {frame_nr} außerhalb des gültigen Bereichs.")
        return Response(content=jpeg, media_type="image/jpeg")

    output_path = job.output_path
    if not Path(output_path).exists():
        raise HTTPException(404, "Ausgabedatei nicht gefunden.")

    cap = cv2.VideoCapture(output_path)
    if not cap.isOpened():
        raise HTTPException(500, "Video konnte nicht geöffnet werden.")
    total_output_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # frame_nr ist die Original-Framenummer (wie in der DB gespeichert).
    # Das Output-Video hat nur jedes output_stride-te Quellbild → umrechnen.
    output_pos = round(frame_nr / await _output_stride(db, job_id))
    if frame_nr < 0 or output_pos >= total_output_frames:
        cap.release()
        raise HTTPException(416, f"Frame {frame_nr} außerhalb des gültigen Bereichs.")

    cap.set(cv2.CAP_PROP_POS_FRAMES, output_pos)
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        raise HTTPException(500, "Frame konnte nicht gelesen werden.")

    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise HTTPException(500, "JPEG-Encoding fehlgeschlagen.")

    return Response(content=buf.tobytes(), media_type="image/jpeg")


@router.get("/api/keypoints/{job_id}/{frame_nr}", response_model=FrameKeypoints, dependencies=[Depends(require_job_access)])
async def get_frame_keypoints(
    job_id: str,
    frame_nr: int,
    ms: Optional[float] = None,
    direction: int = 0,
    db: AsyncSession = Depends(get_db),
) -> FrameKeypoints:
    """Sucht den nächstgelegenen Frame (timestamp_ms oder frame_nr). Annotations haben Vorrang.

    direction > 0 / < 0: nächster gespeicherter Frame ab / bis frame_nr (Navigation
    bei vid_stride > 1, sonst springt „+1“ auf einen Gleichstand zurück).
    """
    _require_job_id(job_id)
    frame_row = None
    if ms is not None:
        frame_result = await db.execute(
            select(Frame)
            .where(Frame.video_id == job_id, Frame.timestamp_ms.is_not(None))
            .order_by(func.abs(Frame.timestamp_ms - ms))
            .limit(1)
        )
        frame_row = frame_result.scalar_one_or_none()
    else:
        # Nur Bilder, die auch im Ausgabevideo stehen – sonst zeigt das Annotations-Tool
        # Keypoints eines analysierten Zwischenbilds über dem Nachbarbild.
        # Mit aufbewahrtem Original gibt es zu jedem analysierten Frame ein Bild.
        ostride = await image_stride(db, job_id)
        in_output = (Frame.frame_nr % ostride) == 0
        if direction != 0:
            stmt = select(Frame).where(Frame.video_id == job_id, in_output)
            if direction > 0:
                stmt = stmt.where(Frame.frame_nr >= frame_nr).order_by(Frame.frame_nr.asc())
            else:
                stmt = stmt.where(Frame.frame_nr <= frame_nr).order_by(Frame.frame_nr.desc())
            frame_row = (await db.execute(stmt.limit(1))).scalar_one_or_none()
        if frame_row is None:
            frame_result = await db.execute(
                select(Frame)
                .where(Frame.video_id == job_id, in_output)
                .order_by(func.abs(Frame.frame_nr - frame_nr), Frame.frame_nr)
                .limit(1)
            )
            frame_row = frame_result.scalar_one_or_none()
    if frame_row is None:
        return FrameKeypoints(keypoints=[])

    frame_gait = frame_row.gait
    frame_speed_ms: Optional[float] = frame_row.speed_ms
    resolved_frame_nr = frame_row.frame_nr
    resolved_timestamp_ms = frame_row.timestamp_ms

    # Nicht-auswertbare Frames (Pferd zu weit weg / verdeckt / kein Seitenprofil):
    # Gangart-Label zurückgeben (für Timeline), aber keine Keypoints anzeigen.
    if frame_row.is_side_view is False:
        return FrameKeypoints(
            keypoints=[],
            frame_nr=resolved_frame_nr,
            timestamp_ms=resolved_timestamp_ms,
            gait=frame_gait,
            speed_ms=frame_speed_ms,
        )

    # Annotations (manuell korrigiert) haben Vorrang
    ann_result = await db.execute(
        select(Annotation).where(Annotation.frame_id == frame_row.id)
    )
    ann_row = ann_result.scalar_one_or_none()
    if ann_row:
        data = ann_row.keypoints if isinstance(ann_row.keypoints, list) else []
        return FrameKeypoints(keypoints=[
            KeypointEntry(name=e["name"], x=float(e.get("x", 0)),
                          y=float(e.get("y", 0)), confidence=float(e.get("confidence", 2.0)))
            for e in data if isinstance(e, dict) and "name" in e
        ], frame_nr=resolved_frame_nr, timestamp_ms=resolved_timestamp_ms,
           gait=frame_gait, speed_ms=frame_speed_ms)

    # Fallback: ML-Keypoints
    kp_result = await db.execute(
        select(Keypoint).where(Keypoint.frame_id == frame_row.id)
    )
    keypoints: list[KeypointEntry] = []
    for kp in kp_result.scalars().all():
        data = kp.data if isinstance(kp.data, list) else []
        for entry in data:
            if isinstance(entry, dict) and "name" in entry:
                keypoints.append(KeypointEntry(
                    name=entry["name"], x=float(entry.get("x", 0)),
                    y=float(entry.get("y", 0)), confidence=float(entry.get("confidence", 0)),
                ))
    return FrameKeypoints(
        keypoints=keypoints,
        frame_nr=resolved_frame_nr,
        timestamp_ms=resolved_timestamp_ms,
        gait=frame_gait,
        speed_ms=frame_speed_ms,
    )


# Abweichung der Bildrate, ab der ein erneut hochgeladenes Video als „anderes Video“ gilt
_FPS_TOLERANCE = 0.02


@router.post("/api/job/{job_id}/reanalyse-full")
async def reanalyse_full(
    job_id: str,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_user_or_local),
) -> dict:
    """Volle Neuanalyse mit erneut hochgeladenem Originalvideo.

    Metadaten, Wettkampf-Kontext, Validierungsabschnitt und Annotationen bleiben erhalten.
    Frames/Keypoints ersetzt der Worker (annotierte Frames werden per frame_nr
    überschrieben, nicht gelöscht – siehe job_store.prepare_rerun_sync). Damit die
    Annotationen auf dasselbe Bild zeigen, muss das Video zum ursprünglichen passen
    (gleiche Bildrate, mindestens so lang wie das letzte annotierte Bild)."""
    _require_job_id(job_id)
    await _require_owner(job_id, current_user, db)
    job = await get_job(db, job_id)
    if not job:
        raise HTTPException(404, "Job nicht gefunden.")
    if job.status in ("queued", "processing"):
        raise HTTPException(409, "Das Video wird gerade verarbeitet oder wartet darauf – "
                                 "Neuanalyse erst danach möglich.")
    suffix = _check_suffix(file)

    # Eigener Dateiname für den Upload; ein evtl. noch vorhandenes altes Original ersetzen.
    # {job_id}{suffix} hält das Muster ein, das die Wiederaufnahme nach Neustart sucht.
    input_path = str(UPLOADS_DIR / f"{job_id}{suffix}")
    tmp_path = str(UPLOADS_DIR / f"{job_id}.{uuid.uuid4().hex[:8]}.tmp.upload")
    await _save_upload(file, tmp_path)

    loop = asyncio.get_running_loop()
    try:
        source_fps = (await db.execute(
            select(Video.source_fps).where(Video.job_id == job_id)
        )).scalar_one_or_none()
        max_annotated = (await db.execute(
            select(func.max(Frame.frame_nr))
            .join(Annotation, Annotation.frame_id == Frame.id)
            .where(Frame.video_id == job_id)
        )).scalar_one_or_none()
    except Exception:
        logger.exception("Plausibilitätsdaten für Job %s nicht lesbar", job_id)
        source_fps, max_annotated = None, None

    fps, frame_count = await loop.run_in_executor(None, _probe_video, tmp_path)
    problem: str | None = None
    if fps <= 0 or frame_count <= 0:
        problem = "Die Datei lässt sich nicht als Video lesen."
    elif isinstance(source_fps, (int, float)) and source_fps > 0 \
            and abs(fps - source_fps) / source_fps > _FPS_TOLERANCE:
        problem = (f"Das Video passt nicht zum ursprünglichen Upload: {fps:.2f} fps statt "
                   f"{source_fps:.2f} fps. Bitte das Originalvideo hochladen.")
    elif isinstance(max_annotated, int) and frame_count <= max_annotated:
        problem = (f"Das Video ist kürzer als das ursprüngliche ({frame_count} Bilder, annotiert ist "
                   f"Bild {max_annotated}). Bitte das Originalvideo hochladen.")
    if problem:
        Path(tmp_path).unlink(missing_ok=True)
        raise HTTPException(409 if fps > 0 and frame_count > 0 else 422, problem)

    # Altes Original/alte Kopien ({job_id}_reanalyse.mp4 bis R3.x) entfernen, dann einsetzen
    for old in UPLOADS_DIR.glob(f"{job_id}*"):
        if old.is_file() and ".tmp." not in old.name:
            old.unlink(missing_ok=True)
    Path(tmp_path).replace(input_path)

    output_path = job.output_path or str(OUTPUTS_DIR / f"{job_id}.mp4")
    await db.execute(update(Video).where(Video.job_id == job_id)
                     .values(input_path=input_path, output_path=output_path))
    await db.commit()
    await loop.run_in_executor(None, _enqueue, job_id)
    return {"job_id": job_id, "mode": "full", "status": "queued"}
