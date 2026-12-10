import asyncio
import json
from pathlib import Path

import cv2
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..coco_export import _COCO_KEYPOINT_NAMES, _build_coco_zip
from ..job_store import get_job
from ..core import _require_job_id, require_job_access
from ..database import get_db
from ..db_models import Annotation, Frame, Keypoint

router = APIRouter()


@router.get("/api/training/export/{job_id}", dependencies=[Depends(require_job_access)])
async def export_coco(
    job_id: str,
    db: AsyncSession = Depends(get_db),
) -> FileResponse:
    """Exportiert Keypoints als COCO-JSON (Datenbasis für späteres Fine-Tuning).
    Nur für Videos mit is_training_contribution=True und training_consent=True."""
    _require_job_id(job_id)
    job = await get_job(db, job_id)

    if not job:
        raise HTTPException(404, "Job nicht gefunden.")
    if not job.is_training_contribution or not job.training_consent:
        raise HTTPException(403, "Export nur für Videos mit Lernfreigabe erlaubt.")
    if job.status not in ("done",):
        raise HTTPException(409, "Keypoints noch nicht verfügbar – bitte warten, bis die Verarbeitung abgeschlossen ist.")

    frames_result = await db.execute(
        select(Frame).where(Frame.video_id == job_id).order_by(Frame.frame_nr)
    )
    frames = frames_result.scalars().all()

    if not frames:
        raise HTTPException(404, "Keine Frame-Daten in der Datenbank.")

    # Echte Video-Dimensionen ermitteln
    _vid_w, _vid_h = 1920, 1080
    if job.output_path and Path(job.output_path).exists():
        _cap = cv2.VideoCapture(job.output_path)
        if _cap.isOpened():
            _vid_w = int(_cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
            _vid_h = int(_cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
        _cap.release()

    frame_ids = [f.id for f in frames]
    kp_result = await db.execute(
        select(Keypoint).where(Keypoint.frame_id.in_(frame_ids))
    )
    kp_rows = kp_result.scalars().all()

    kp_by_frame: dict[int, list] = {}
    for kp in kp_rows:
        kp_by_frame.setdefault(kp.frame_id, []).extend(
            kp.data if isinstance(kp.data, list) else []
        )

    frame_by_id = {f.id: f for f in frames}

    coco_images = []
    coco_annotations = []
    ann_id = 1

    for f in frames:
        coco_images.append({
            "id": f.frame_nr,
            "file_name": f"frame_{f.frame_nr:06d}.jpg",
            "width": _vid_w,
            "height": _vid_h,
        })

        kp_list = kp_by_frame.get(f.id, [])
        if not kp_list:
            continue

        kp_name_map = {entry["name"]: entry for entry in kp_list if "name" in entry}

        flat_kps: list[float] = []
        num_kps = 0
        for kp_name in _COCO_KEYPOINT_NAMES:
            entry = kp_name_map.get(kp_name)
            if entry:
                x = float(entry.get("x", 0)) * _vid_w
                y = float(entry.get("y", 0)) * _vid_h
                v = 2  # sichtbar
                num_kps += 1
            else:
                x, y, v = 0.0, 0.0, 0  # nicht annotiert
            flat_kps.extend([x, y, v])

        if num_kps == 0:
            continue

        coco_annotations.append({
            "id": ann_id,
            "image_id": f.frame_nr,
            "category_id": 1,
            "keypoints": flat_kps,
            "num_keypoints": num_kps,
        })
        ann_id += 1

    coco_doc = {
        "info": {
            "version": "1.0",
            "description": "Töltonaut Training Export",
            "gait_label": job.gait_label,
            "job_id": job_id,
        },
        "categories": [
            {
                "id": 1,
                "name": "horse",
                "supercategory": "animal",
                "keypoints": _COCO_KEYPOINT_NAMES,
                "skeleton": [],
            }
        ],
        "images": coco_images,
        "annotations": coco_annotations,
    }

    return Response(
        content=json.dumps(coco_doc, ensure_ascii=False, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="toeltonaut_coco_{job_id[:8]}.json"'},
    )


@router.get("/api/export/{job_id}", dependencies=[Depends(require_job_access)])
async def export_job_keypoints(
    job_id: str,
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Exportiert alle Keypoints + Annotationen eines Videos als COCO JSON.
    Keine Lernfreigabe-Pflicht – für alle abgeschlossenen Videos."""
    import cv2  # type: ignore
    _require_job_id(job_id)
    job = await get_job(db, job_id)
    if not job or job.status != "done":
        raise HTTPException(404, "Job nicht gefunden oder noch nicht abgeschlossen.")

    frames_result = await db.execute(
        select(Frame).where(Frame.video_id == job_id).order_by(Frame.frame_nr)
    )
    frames = frames_result.scalars().all()
    if not frames:
        raise HTTPException(404, "Keine Frame-Daten verfügbar.")

    # Echte Video-Dimensionen
    _vid_w, _vid_h = 1920, 1080
    if job.output_path and Path(job.output_path).exists():
        _cap = cv2.VideoCapture(job.output_path)
        if _cap.isOpened():
            _vid_w = int(_cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
            _vid_h = int(_cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
        _cap.release()

    frame_ids = [f.id for f in frames]

    # Annotations haben Vorrang
    ann_result = await db.execute(
        select(Annotation).where(Annotation.frame_id.in_(frame_ids))
    )
    ann_by_frame: dict[int, list] = {}
    for ann in ann_result.scalars().all():
        kps = ann.keypoints if isinstance(ann.keypoints, list) else []
        ann_by_frame[ann.frame_id] = kps

    kp_result = await db.execute(
        select(Keypoint).where(Keypoint.frame_id.in_(frame_ids))
    )
    kp_by_frame: dict[int, list] = {}
    for kp in kp_result.scalars().all():
        kp_by_frame[kp.frame_id] = kp.data if isinstance(kp.data, list) else []

    coco_images = []
    coco_annotations = []
    ann_id = 1

    for f in frames:
        kp_list = ann_by_frame.get(f.id) or kp_by_frame.get(f.id, [])
        if not kp_list:
            continue
        coco_images.append({
            "id": f.frame_nr,
            "file_name": f"frame_{f.frame_nr:06d}.jpg",
            "width": _vid_w,
            "height": _vid_h,
            "gait": f.gait,
            "timestamp_ms": f.timestamp_ms,
        })
        kp_name_map = {e["name"]: e for e in kp_list if "name" in e}
        flat_kps: list[float] = []
        num_kps = 0
        kp_names_used = list(kp_name_map.keys())
        for kp_name in kp_names_used:
            e = kp_name_map[kp_name]
            flat_kps.extend([
                float(e.get("x", 0)) * _vid_w,
                float(e.get("y", 0)) * _vid_h,
                2,
            ])
            num_kps += 1
        coco_annotations.append({
            "id": ann_id,
            "image_id": f.frame_nr,
            "category_id": 1,
            "keypoints": flat_kps,
            "num_keypoints": num_kps,
            "is_manual": f.id in ann_by_frame,
        })
        ann_id += 1

    kp_names_all = sorted({
        e["name"]
        for f_id in list(ann_by_frame.keys()) + list(kp_by_frame.keys())
        for e in (ann_by_frame.get(f_id) or kp_by_frame.get(f_id, []))
        if "name" in e
    })

    coco_doc = {
        "info": {"version": "1.0", "description": "Töltonaut Export", "job_id": job_id,
                 "horse_name": job.horse_name, "gait_label": job.gait_label},
        "categories": [{"id": 1, "name": "horse", "supercategory": "animal",
                        "keypoints": kp_names_all, "skeleton": []}],
        "images": coco_images,
        "annotations": coco_annotations,
    }
    return Response(
        content=json.dumps(coco_doc, ensure_ascii=False, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="toeltonaut_export_{job_id[:8]}.json"'},
    )


@router.get("/api/export-coco/{job_id}", dependencies=[Depends(require_job_access)])
async def export_coco_zip(
    job_id: str,
    db: AsyncSession = Depends(get_db),
) -> Response:
    """COCO ZIP export: coco.json + extracted frame images (Fine-Tuning-Datenbasis)."""
    _require_job_id(job_id)
    job = await get_job(db, job_id)
    if not job or job.status != "done":
        raise HTTPException(404, "Job nicht gefunden oder noch nicht abgeschlossen.")
    if not job.output_path or not Path(job.output_path).exists():
        raise HTTPException(404, "Ausgabedatei nicht gefunden.")

    frames_result = await db.execute(
        select(Frame).where(Frame.video_id == job_id).order_by(Frame.frame_nr)
    )
    frames_orm = list(frames_result.scalars().all())
    if not frames_orm:
        raise HTTPException(404, "Keine Frame-Daten verfügbar.")

    frame_ids = [f.id for f in frames_orm]

    ann_result = await db.execute(select(Annotation).where(Annotation.frame_id.in_(frame_ids)))
    ann_by_frame: dict[int, list] = {
        ann.frame_id: (ann.keypoints if isinstance(ann.keypoints, list) else [])
        for ann in ann_result.scalars().all()
    }

    kp_result = await db.execute(select(Keypoint).where(Keypoint.frame_id.in_(frame_ids)))
    kp_by_frame: dict[int, list] = {}
    for kp in kp_result.scalars().all():
        kp_by_frame.setdefault(kp.frame_id, [])
        if isinstance(kp.data, list):
            kp_by_frame[kp.frame_id].extend(kp.data)

    # Convert ORM objects to plain dicts before executor call
    frames_plain = [{"id": f.id, "frame_nr": f.frame_nr, "timestamp_ms": f.timestamp_ms} for f in frames_orm]

    loop = asyncio.get_running_loop()
    zip_bytes = await loop.run_in_executor(
        None, _build_coco_zip, job_id, job.output_path, frames_plain, ann_by_frame, kp_by_frame
    )

    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="toeltonaut_coco_{job_id[:8]}.zip"'},
    )
