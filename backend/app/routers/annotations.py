from typing import Optional

from fastapi import Depends, HTTPException
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..auth import get_optional_user_or_local
from ..database import get_db
from ..db_models import Annotation, Frame, User, Video
from ..models import (
    FrameKeypoints,
)
from fastapi import APIRouter
from ..job_store import get_job
from ..core import _require_job_id, _require_owner

router = APIRouter()


@router.delete("/api/annotations/{job_id}")
async def reset_annotations(
    job_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_user_or_local),
) -> dict:
    """Löscht alle manuellen Annotationen für ein Video (Keypoints aus ML-Analyse bleiben)."""
    _require_job_id(job_id)
    await _require_owner(job_id, current_user, db)
    frame_ids_result = await db.execute(
        select(Frame.id).where(Frame.video_id == job_id)
    )
    frame_ids = [r[0] for r in frame_ids_result.all()]
    if not frame_ids:
        return {"deleted": 0}
    result = await db.execute(
        delete(Annotation).where(Annotation.frame_id.in_(frame_ids))
    )
    await db.commit()
    return {"deleted": result.rowcount}


@router.post("/api/annotations/{job_id}/{frame_nr}")
async def save_annotation(
    job_id: str,
    frame_nr: int,
    body: FrameKeypoints,
    db: AsyncSession = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_user_or_local),
) -> dict:
    """Speichert manuell korrigierte Keypoints in der annotations-Tabelle."""
    _require_job_id(job_id)
    await _require_owner(job_id, current_user, db)
    # Frame anlegen falls noch nicht vorhanden (z.B. bei Videos ohne DB-Frames)
    frame_result = await db.execute(
        select(Frame)
        .where(Frame.video_id == job_id, Frame.frame_nr == frame_nr)
    )
    frame_row = frame_result.scalar_one_or_none()

    if frame_row is None:
        job = await get_job(db, job_id)
        if not job:
            raise HTTPException(404, "Job nicht gefunden.")
        # Video-Eintrag sicherstellen (fehlt bei rein per-Dateisystem wiederhergestellten Jobs)
        video_result = await db.execute(select(Video).where(Video.job_id == job_id))
        if video_result.scalar_one_or_none() is None:
            db.add(Video(
                job_id=job_id,
                filename=job.filename or "",
                output_path=job.output_path,
                status="done",
                progress=100,
                message="Analyse abgeschlossen!",
            ))
            await db.flush()
        frame_row = Frame(video_id=job_id, frame_nr=frame_nr)
        db.add(frame_row)
        await db.flush()

    # Bestehende Annotation für diesen Frame überschreiben (upsert via delete+insert)
    existing = await db.execute(
        select(Annotation).where(Annotation.frame_id == frame_row.id)
    )
    for ann in existing.scalars().all():
        await db.delete(ann)

    kp_data = [kp.model_dump() for kp in body.keypoints]
    annotation = Annotation(
        frame_id=frame_row.id,
        keypoints=kp_data,
        quality_flag=1,
        annotator="user",
    )
    db.add(annotation)
    await db.commit()

    return {"saved": frame_nr}
