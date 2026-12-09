"""Huf-Validierung (Sprint 5, R5.3): Prüfabschnitt anlegen, Fortschritt, Vergleich."""
from typing import Optional

from fastapi import APIRouter, Body, Depends, HTTPException
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..auth import get_optional_user
from ..core import _output_stride, _require_job_id, _require_owner
from ..database import get_db
from ..db_models import Annotation, Frame, User, Video
from ..hoof_validation import MIN_DONE_RATIO, choose_segment, compare
from ..job_store import get_job
from ..timeseries import LEGS
from ..tolt_scorer import ToltScorer
from .analysis import _HOOF_MAP, _gait_scope, _hoof_y, _load_hoof_data

router = APIRouter()


async def _segment(db: AsyncSession, job_id: str) -> Optional[dict]:
    return (await db.execute(
        select(Video.validation_segment).where(Video.job_id == job_id)
    )).scalar_one_or_none()


@router.post("/api/validation/hooves/{job_id}")
async def create_hoof_validation(
    job_id: str,
    body: dict = Body({}),
    db: AsyncSession = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_user),
) -> dict:
    """Legt den Prüfabschnitt fest: ``start_frame``/``end_frame`` oder automatisch
    (2 s mit den meisten als unregelmäßig gemeldeten Tölt-Zyklen)."""
    _require_job_id(job_id)
    await _require_owner(job_id, current_user, db)
    job = await get_job(db, job_id)
    if not job or job.status != "done":
        raise HTTPException(404, "Job nicht gefunden oder noch nicht abgeschlossen.")

    if body.get("start_frame") is not None and body.get("end_frame") is not None:
        seg = (int(body["start_frame"]), int(body["end_frame"]))
        if seg[1] <= seg[0]:
            raise HTTPException(422, "end_frame muss größer als start_frame sein.")
    else:
        data = await _load_hoof_data(job_id, db)
        exclude, _ = _gait_scope(data, "Tölt")
        result = ToltScorer().score(data.tracks, fps=data.fps, frame_times=data.frame_times,
                                    exclude_frames=exclude)
        irregular = [tuple(e.frame_range) for e in result.errors if e.type == "unregelmaessiger_takt"]
        analysed = {f.frame_nr for f in data.frames} - exclude
        first = min(analysed) if analysed else None
        seg = choose_segment(irregular, data.frame_times, analysed, first)
        if seg is None:
            raise HTTPException(409, "Kein durchgehend auswertbarer Abschnitt von 2 s gefunden.")

    await db.execute(update(Video).where(Video.job_id == job_id).values(
        validation_segment={"start_frame": seg[0], "end_frame": seg[1]}))
    await db.commit()
    return await get_hoof_validation(job_id, db)


@router.delete("/api/validation/hooves/{job_id}")
async def delete_hoof_validation(
    job_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_user),
) -> dict:
    """Entfernt nur die Abschnittsangabe – Annotationen bleiben erhalten."""
    _require_job_id(job_id)
    await _require_owner(job_id, current_user, db)
    await db.execute(update(Video).where(Video.job_id == job_id).values(validation_segment=None))
    await db.commit()
    return {"deleted": job_id}


@router.get("/api/validation/hooves/{job_id}")
async def get_hoof_validation(job_id: str, db: AsyncSession = Depends(get_db)) -> dict:
    """Prüfabschnitt, Fortschritt (annotierte Frames) und – ab 80 % – der Vergleich."""
    _require_job_id(job_id)
    seg = await _segment(db, job_id)
    if not seg:
        return {"segment": None}
    a, b = int(seg["start_frame"]), int(seg["end_frame"])
    ostride = await _output_stride(db, job_id)

    frames = list((await db.execute(
        select(Frame).where(Frame.video_id == job_id, Frame.frame_nr >= a, Frame.frame_nr <= b,
                            Frame.frame_nr % ostride == 0).order_by(Frame.frame_nr)
    )).scalars().all())
    task = [f.frame_nr for f in frames]
    ann_rows = (await db.execute(
        select(Annotation.frame_id, Annotation.keypoints)
        .where(Annotation.frame_id.in_([f.id for f in frames]))
    )).all() if frames else []
    ann_by_frame = {fid: kps for fid, kps in ann_rows}
    done = [f.frame_nr for f in frames if f.id in ann_by_frame]
    open_frames = [f for f in task if f not in set(done)]

    out = {
        "segment": {"start_frame": a, "end_frame": b},
        "frames": task,
        "done": done,
        "next_open": open_frames[0] if open_frames else None,
        "min_done_ratio": MIN_DONE_RATIO,
        "result": None,
    }
    if not task or len(done) < MIN_DONE_RATIO * len(task):
        return out

    data = await _load_hoof_data(job_id, db)
    in_task = set(task)
    frame_times = {f.frame_nr: float(f.timestamp_ms) for f in frames if f.timestamp_ms is not None}
    model_y: dict[str, dict[int, float]] = {leg: {} for leg in LEGS}
    for leg, pts in data.tracks.items():
        for p in pts:
            if p.frame in in_task:
                model_y[leg][p.frame] = p.y_norm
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
            human_y[leg][f.frame_nr] = _hoof_y(float(e["y"]), f, data.use_box)
    out["result"] = compare(frame_times, model_y, human_y)
    return out
