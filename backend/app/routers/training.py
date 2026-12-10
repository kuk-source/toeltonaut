"""Lern-Datenbasis: Status-Übersicht und Bulk-COCO-Export.

Das Fine-Tuning (Horse-10/MMPose, MLflow) wurde entfernt (Review W6/W7, Dez 2026): Es war
mit SuperAnimal nicht lauffähig. Annotationen und COCO-Exporte bleiben als Datenbasis für
ein späteres SuperAnimal-Fine-Tuning; die Tabelle training_jobs bleibt (ungenutzt) bestehen.
"""
import asyncio
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..auth import get_optional_user_or_local, is_admin, require_admin
from ..core import video_scope
from ..database import get_db
from ..db_models import Annotation, Frame, Keypoint, User, Video
from ..models import LearningStatus
from ..coco_export import _build_bulk_coco_zip
from ..pose_factory import configured_pose_model_name

router = APIRouter()


@router.get("/api/learning-status", response_model=LearningStatus)
async def get_learning_status(
    db: AsyncSession = Depends(get_db),
    user=Depends(get_optional_user_or_local),
) -> LearningStatus:
    """Übersicht über den Lern-Loop: Frames, Annotationen, Pose-Modell.
    Standardbenutzer sehen nur die Zahlen ihrer eigenen Videos."""
    scope = video_scope(user, await is_admin(user, db))

    def scoped(stmt, *, via_frame: bool = False, via_video: bool = False):
        if scope is None:
            return stmt
        if via_frame:
            stmt = stmt.join(Frame, Annotation.frame_id == Frame.id)
        if via_frame or via_video:
            stmt = stmt.join(Video, Frame.video_id == Video.job_id)
        return stmt.where(scope)

    total_videos = (await db.execute(
        scoped(select(func.count()).select_from(Video)))).scalar_one()
    training_videos = (await db.execute(
        scoped(select(func.count()).select_from(Video).where(Video.training_consent == True))
    )).scalar_one()
    total_frames = (await db.execute(
        scoped(select(func.count()).select_from(Frame), via_video=True))).scalar_one()
    annotated_frames = (await db.execute(
        scoped(select(func.count()).select_from(Annotation), via_frame=True))).scalar_one()

    gait_rows = (await db.execute(
        scoped(select(Video.gait_detected, func.count(Video.job_id))
               .where(Video.gait_detected.isnot(None)))
        .group_by(Video.gait_detected)
    )).all()
    gait_distribution = {row[0]: row[1] for row in gait_rows}

    return LearningStatus(
        model_version=configured_pose_model_name() or "unbekannt",
        total_videos=total_videos,
        training_videos=training_videos,
        total_frames=total_frames,
        annotated_frames=annotated_frames,
        gait_distribution=gait_distribution,
    )


@router.get("/api/training/export-bulk")
async def export_bulk_coco(
    db: AsyncSession = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> Response:
    """Bulk COCO ZIP export: alle Videos mit training_consent=True und status='done'
    werden zu einem einzigen COCO-Datensatz zusammengeführt."""
    v_result = await db.execute(
        select(Video)
        .where(Video.training_consent == True)  # noqa: E712
        .where(Video.status == "done")
    )
    videos = v_result.scalars().all()
    if not videos:
        raise HTTPException(404, "Keine Trainingsvideos mit Freigabe vorhanden.")

    # Only include videos whose output file actually exists
    valid_videos = [v for v in videos if v.output_path and Path(v.output_path).exists()]
    if not valid_videos:
        raise HTTPException(404, "Keine Trainingsvideos mit Freigabe vorhanden.")

    video_ids = [v.job_id for v in valid_videos]

    f_result = await db.execute(
        select(Frame)
        .where(Frame.video_id.in_(video_ids))
        .order_by(Frame.video_id, Frame.frame_nr)
    )
    frames_orm = f_result.scalars().all()
    frame_ids = [f.id for f in frames_orm]

    ann_result = await db.execute(select(Annotation).where(Annotation.frame_id.in_(frame_ids)))
    ann_by_frame_id: dict[int, list] = {
        ann.frame_id: (ann.keypoints if isinstance(ann.keypoints, list) else [])
        for ann in ann_result.scalars().all()
    }

    kp_result = await db.execute(select(Keypoint).where(Keypoint.frame_id.in_(frame_ids)))
    kp_by_frame_id: dict[int, list] = {}
    for kp in kp_result.scalars().all():
        kp_by_frame_id.setdefault(kp.frame_id, [])
        if isinstance(kp.data, list):
            kp_by_frame_id[kp.frame_id].extend(kp.data)

    # Group frames by video_id; convert frame_id-keyed dicts to frame_nr-keyed
    frames_by_video: dict[str, list[dict]] = {}
    ann_by_frame_nr: dict[str, dict[int, list]] = {}
    kp_by_frame_nr: dict[str, dict[int, list]] = {}

    for f in frames_orm:
        frames_by_video.setdefault(f.video_id, []).append({
            "frame_nr": f.frame_nr,
            "timestamp_ms": f.timestamp_ms,
        })
        if f.id in ann_by_frame_id:
            ann_by_frame_nr.setdefault(f.video_id, {})[f.frame_nr] = ann_by_frame_id[f.id]
        if f.id in kp_by_frame_id:
            kp_by_frame_nr.setdefault(f.video_id, {})[f.frame_nr] = kp_by_frame_id[f.id]

    jobs_data = [
        {
            "job_id": v.job_id,
            "output_path": v.output_path,
            "frames": frames_by_video.get(v.job_id, []),
            "ann_by_frame": ann_by_frame_nr.get(v.job_id, {}),
            "kp_by_frame": kp_by_frame_nr.get(v.job_id, {}),
        }
        for v in valid_videos
    ]

    loop = asyncio.get_running_loop()
    zip_bytes = await loop.run_in_executor(None, _build_bulk_coco_zip, jobs_data)

    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="toeltonaut_training_bulk.zip"'},
    )
