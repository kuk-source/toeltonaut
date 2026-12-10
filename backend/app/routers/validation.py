"""Huf-Validierung (Sprint 5, R5.3; Review W3): Prüfabschnitte, Fortschritt, Vergleich,
Original anhängen (Analyse-Raster)."""
import asyncio
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Body, Depends, File, HTTPException, UploadFile
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..auth import get_optional_user_or_local
from ..config import UPLOADS_DIR
from ..core import _output_stride, _probe_video, _require_job_id, _require_owner, logger, require_job_access
from ..database import get_db
from ..db_models import Annotation, Frame, User, Video
from ..hoof_validation import (
    KIND_MANUAL, MATCH_MS, MIN_DONE_RATIO, choose_segments, compare_series, hybrid_tracks,
    normalize_segments,
)
from ..job_store import get_job
from ..original_video import check_alignment, original_path
from ..timeseries import LEGS, build_hoof_series
from ..tolt_scorer import ToltScorer
from .analysis import _HOOF_MAP, _gait_scope, _hoof_y, _load_hoof_data
from .jobs import _check_suffix, _save_upload

router = APIRouter()

# Abweichung der Bildrate, ab der ein angehängtes Video als „anderes Video“ gilt
_FPS_TOLERANCE = 0.02


async def _raster(db: AsyncSession, job_id: str) -> dict:
    """Prüf-Raster: Analyse-Raster mit Original, sonst Ausgabe-Raster."""
    video = (await db.execute(select(Video).where(Video.job_id == job_id))).scalar_one_or_none()
    fps = getattr(video, "source_fps", None) if isinstance(video, Video) else None
    a_stride = getattr(video, "analysis_stride", None) if isinstance(video, Video) else None
    o_stride = await _output_stride(db, job_id)
    has_original = bool(await original_path(db, job_id))

    def hz(stride):
        if not isinstance(fps, (int, float)) or fps <= 0 or not stride:
            return None
        return round(fps / stride, 2)

    analysis_hz, output_hz = hz(a_stride), hz(o_stride)
    return {
        "source": "original" if has_original else "output",
        "hz": analysis_hz if has_original else output_hz,
        "analysis_hz": analysis_hz,
        "output_hz": output_hz,
        "output_stride": o_stride,
        "original_attached": has_original,
    }


def task_frames(frames: list, raster: dict) -> list:
    """Zu korrigierende Frames: mit Original alle analysierten, sonst nur das Ausgabe-Raster
    (nur dafür gibt es ein Bild)."""
    if raster["source"] == "original":
        return frames
    stride = raster["output_stride"]
    return [f for f in frames if f.frame_nr % stride == 0]


async def _auto_segments(db: AsyncSession, job_id: str) -> list[dict]:
    data = await _load_hoof_data(job_id, db)
    exclude, _ = _gait_scope(data, "Tölt")
    result = ToltScorer().score(data.tracks, fps=data.fps, frame_times=data.frame_times,
                                exclude_frames=exclude)
    irregular = [tuple(e.frame_range) for e in result.errors if e.type == "unregelmaessiger_takt"]
    analysed = {f.frame_nr for f in data.frames} - exclude
    return choose_segments(irregular, data.frame_times, analysed)


@router.post("/api/validation/hooves/{job_id}")
async def create_hoof_validation(
    job_id: str,
    body: dict = Body({}),
    db: AsyncSession = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_user_or_local),
) -> dict:
    """Legt die Prüfabschnitte fest: ``start_frame``/``end_frame`` (ein Abschnitt) oder
    automatisch drei Abschnitte à 2 s (meiste Taktfehler, ohne Fehler, anderer Durchgang).
    Ersetzt vorhandene Abschnitte; Annotationen bleiben erhalten."""
    _require_job_id(job_id)
    await _require_owner(job_id, current_user, db)
    job = await get_job(db, job_id)
    if not job or job.status != "done":
        raise HTTPException(404, "Job nicht gefunden oder noch nicht abgeschlossen.")

    if body.get("start_frame") is not None and body.get("end_frame") is not None:
        a, b = int(body["start_frame"]), int(body["end_frame"])
        if b <= a:
            raise HTTPException(422, "end_frame muss größer als start_frame sein.")
        segs = [{"start_frame": a, "end_frame": b, "kind": KIND_MANUAL}]
    else:
        segs = await _auto_segments(db, job_id)
        if not segs:
            raise HTTPException(409, "Kein durchgehend auswertbarer Abschnitt von 2 s gefunden.")

    await db.execute(update(Video).where(Video.job_id == job_id).values(
        validation_segment={"segments": segs}))
    await db.commit()
    return await get_hoof_validation(job_id, db)


@router.delete("/api/validation/hooves/{job_id}")
async def delete_hoof_validation(
    job_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_user_or_local),
) -> dict:
    """Entfernt nur die Abschnittsangabe – Annotationen bleiben erhalten."""
    _require_job_id(job_id)
    await _require_owner(job_id, current_user, db)
    await db.execute(update(Video).where(Video.job_id == job_id).values(validation_segment=None))
    await db.commit()
    return {"deleted": job_id}


def _human_y(frames: list, ann_by_frame: dict, use_box: bool) -> dict[str, dict[int, float]]:
    human_y: dict[str, dict[int, float]] = {leg: {} for leg in LEGS}
    for f in frames:
        kps = ann_by_frame.get(f.id)
        if not isinstance(kps, list):
            continue
        for e in kps:
            leg = _HOOF_MAP.get(e.get("name", "")) if isinstance(e, dict) else None
            # Konfidenz 0 = im Annotationstool als verdeckt markiert → nicht verwertbar
            if leg is None or float(e.get("confidence", 1.0)) <= 0.0 or e.get("y") is None:
                continue
            human_y[leg][f.frame_nr] = _hoof_y(float(e["y"]), f, use_box)
    return human_y


@router.get("/api/validation/hooves/{job_id}", dependencies=[Depends(require_job_access)])
async def get_hoof_validation(job_id: str, db: AsyncSession = Depends(get_db)) -> dict:
    """Prüfabschnitte, Fortschritt je Abschnitt und – ab 80 % je Abschnitt – der Vergleich
    (je Abschnitt; gesamt, sobald alle Abschnitte so weit sind)."""
    _require_job_id(job_id)
    raw = (await db.execute(
        select(Video.validation_segment).where(Video.job_id == job_id)
    )).scalar_one_or_none()
    segs = normalize_segments(raw)
    raster = await _raster(db, job_id)
    base = {"raster": raster, "min_done_ratio": MIN_DONE_RATIO, "match_ms": MATCH_MS}
    if not segs:
        return {"segment": None, "segments": [], **base}

    seg_out: list[dict] = []
    seg_frames: list[list] = []
    ann_by_frame: dict[int, list] = {}
    for i, s in enumerate(segs):
        a, b = s["start_frame"], s["end_frame"]
        frames = task_frames(list((await db.execute(
            select(Frame).where(Frame.video_id == job_id, Frame.frame_nr >= a, Frame.frame_nr <= b)
            .order_by(Frame.frame_nr)
        )).scalars().all()), raster)
        if frames:
            rows = (await db.execute(
                select(Annotation.frame_id, Annotation.keypoints)
                .where(Annotation.frame_id.in_([f.id for f in frames]))
            )).all()
            ann_by_frame.update({fid: kps for fid, kps in rows})
        task = [f.frame_nr for f in frames]
        done = [f.frame_nr for f in frames if f.id in ann_by_frame]
        done_set = set(done)
        open_frames = [f for f in task if f not in done_set]
        seg_frames.append(frames)
        seg_out.append({
            "index": i, "kind": s["kind"], "start_frame": a, "end_frame": b,
            "frames": task, "done": done,
            "next_open": open_frames[0] if open_frames else None,
            "complete": bool(task) and len(done) >= MIN_DONE_RATIO * len(task),
            "result": None,
        })

    all_task = [f for s in seg_out for f in s["frames"]]
    all_done = [f for s in seg_out for f in s["done"]]
    out = {
        # Rückwärtskompatibel: erster Abschnitt + Gesamtlisten
        "segment": {"start_frame": segs[0]["start_frame"], "end_frame": segs[0]["end_frame"]},
        "segments": seg_out,
        "frames": all_task,
        "done": all_done,
        "next_open": next((s["next_open"] for s in seg_out if s["next_open"] is not None), None),
        "result": None,
        **base,
    }
    complete = [i for i, s in enumerate(seg_out) if s["complete"]]
    if not complete:
        return out

    # Produktions-Zeitreihe (ganzes Video, wie ToltScorer) und dieselbe Zeitreihe mit den
    # Korrekturen der fertigen Abschnitte – gleiche Parameter, gleiche Kontakt-Heuristik.
    data = await _load_hoof_data(job_id, db)
    exclude, _ = _gait_scope(data, "Tölt")
    ranges = [(seg_out[i]["start_frame"], seg_out[i]["end_frame"]) for i in complete]
    checked = {f for i in complete for f in seg_out[i]["frames"]}
    model_y: dict[str, dict[int, float]] = {leg: {} for leg in LEGS}
    for leg, pts in data.tracks.items():
        for p in pts:
            if p.frame in checked:
                model_y[leg][p.frame] = p.y_norm
    human_y: dict[str, dict[int, float]] = {leg: {} for leg in LEGS}
    for i in complete:
        for leg, ys in _human_y(seg_frames[i], ann_by_frame, data.use_box).items():
            human_y[leg].update(ys)

    sm = build_hoof_series(data.tracks, frame_times=data.frame_times, fps=data.fps,
                           exclude_frames=exclude)
    sh = build_hoof_series(hybrid_tracks(data.tracks, human_y, ranges), frame_times=data.frame_times,
                           fps=data.fps, exclude_frames=exclude)
    for i in complete:
        s = seg_out[i]
        s["result"] = compare_series(sm, sh, [(s["start_frame"], s["end_frame"])],
                                     model_y, human_y, data.frame_times)
    if len(complete) == len(seg_out):
        out["result"] = compare_series(sm, sh, ranges, model_y, human_y, data.frame_times)
    return out


async def _analysis_facts(db: AsyncSession, job_id: str) -> tuple[Optional[float], Optional[int]]:
    """(Quell-fps der Analyse, höchste gespeicherte frame_nr)."""
    source_fps = (await db.execute(
        select(Video.source_fps).where(Video.job_id == job_id))).scalar_one_or_none()
    max_frame = (await db.execute(
        select(func.max(Frame.frame_nr)).where(Frame.video_id == job_id))).scalar_one_or_none()
    return source_fps, max_frame


@router.post("/api/validation/original/{job_id}")
async def attach_original(
    job_id: str,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_user_or_local),
) -> dict:
    """Hängt das Originalvideo an einen fertigen Job an – ohne Neuverarbeitung.

    Danach bleibt es dauerhaft erhalten (``keep_original``), und Frame-Bilder kommen für
    jede analysierte frame_nr aus dem Original (Validierung auf dem Analyse-Raster).
    Prüft Format/Größe wie beim Upload, Bildrate (±2 % zur gespeicherten Quell-fps) und
    Länge (mindestens bis zur höchsten gespeicherten frame_nr)."""
    _require_job_id(job_id)
    await _require_owner(job_id, current_user, db)
    job = await get_job(db, job_id)
    if not job or job.status != "done":
        raise HTTPException(404, "Job nicht gefunden oder noch nicht abgeschlossen.")
    suffix = _check_suffix(file)

    tmp_path = str(UPLOADS_DIR / f"{job_id}.{uuid.uuid4().hex[:8]}.tmp.upload")
    await _save_upload(file, tmp_path)

    loop = asyncio.get_running_loop()
    try:
        source_fps, max_frame = await _analysis_facts(db, job_id)
        fps, frame_count = await loop.run_in_executor(None, _probe_video, tmp_path)
    except Exception:
        Path(tmp_path).unlink(missing_ok=True)
        raise

    problem: Optional[tuple[int, str]] = None
    if fps <= 0 or frame_count <= 0:
        problem = (422, "Die Datei lässt sich nicht als Video lesen.")
    elif not isinstance(source_fps, (int, float)) or source_fps <= 0:
        problem = (409, "Die Bildrate der ursprünglichen Analyse ist unbekannt – "
                        "bitte das Video neu hochladen.")
    elif abs(fps - source_fps) / source_fps > _FPS_TOLERANCE:
        problem = (409, f"Das Video passt nicht zur Analyse: {fps:.2f} fps statt "
                        f"{source_fps:.2f} fps. Bitte das Originalvideo hochladen.")
    elif not isinstance(max_frame, int):
        problem = (409, "Für dieses Video sind keine analysierten Frames gespeichert.")
    elif frame_count <= max_frame:
        problem = (409, f"Das Video ist kürzer als das analysierte ({frame_count} Bilder, "
                        f"analysiert bis Bild {max_frame}). Bitte das Originalvideo hochladen.")
    if problem:
        Path(tmp_path).unlink(missing_ok=True)
        raise HTTPException(*problem)

    # Altes Original (falls noch vorhanden) ersetzen; Muster {job_id}{suffix} wie beim Upload
    input_path = str(UPLOADS_DIR / f"{job_id}{suffix}")
    for old in UPLOADS_DIR.glob(f"{job_id}*"):
        if old.is_file() and ".tmp." not in old.name:
            old.unlink(missing_ok=True)
    Path(tmp_path).replace(input_path)
    await db.execute(update(Video).where(Video.job_id == job_id)
                     .values(input_path=input_path, keep_original=True))
    await db.commit()

    # Plausibilität: Bild aus dem Original (Sprung per frame_nr) = Bild im Ausgabevideo?
    o_stride = await _output_stride(db, job_id)
    samples = [f - f % o_stride for f in (max_frame // 4, max_frame // 2, 3 * max_frame // 4)]
    try:
        shifts = await loop.run_in_executor(None, check_alignment, input_path, job.output_path,
                                            o_stride, samples)
    except Exception:
        logger.exception("Bildabgleich Original/Ausgabe für Job %s fehlgeschlagen", job_id)
        shifts = []
    state = await get_hoof_validation(job_id, db)
    state["original"] = {
        "fps": round(fps, 3), "frame_count": frame_count,
        "alignment_shifts": shifts,
        "aligned": None if not shifts else all(s == 0 for s in shifts),
    }
    return state
