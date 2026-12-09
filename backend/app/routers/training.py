import asyncio
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from fastapi import Depends, HTTPException
from fastapi.responses import Response
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..auth import (require_admin)
from ..config import MODELS_DIR
from ..database import get_db
from ..db_models import Annotation, Frame, Keypoint, TrainingJob, User, Video
from ..models import (
    CreateTrainingJobRequest, LearningStatus, TrainingJobItem, TrainingStatusResponse,
)
from fastapi import APIRouter
from ..coco_export import _build_bulk_coco_zip
from ..core import _DB_URL_SYNC, logger

router = APIRouter()


@router.get("/api/learning-status", response_model=LearningStatus)
async def get_learning_status(db: AsyncSession = Depends(get_db)) -> LearningStatus:
    """Übersicht über den Lern-Loop: Frames, Annotationen, Modellversion."""
    from ..ai_config import get_ai_config
    cfg = get_ai_config()

    total_videos = (await db.execute(select(func.count()).select_from(Video))).scalar_one()
    training_videos = (await db.execute(
        select(func.count()).select_from(Video)
        .where(Video.training_consent == True)
    )).scalar_one()
    total_frames = (await db.execute(select(func.count()).select_from(Frame))).scalar_one()
    annotated_frames = (await db.execute(
        select(func.count()).select_from(Annotation)
    )).scalar_one()

    gait_rows = (await db.execute(
        select(Video.gait_detected, func.count(Video.job_id))
        .where(Video.gait_detected.isnot(None))
        .group_by(Video.gait_detected)
    )).all()
    gait_distribution = {row[0]: row[1] for row in gait_rows}

    return LearningStatus(
        model_version=cfg.model_version,
        total_videos=total_videos,
        training_videos=training_videos,
        total_frames=total_frames,
        annotated_frames=annotated_frames,
        gait_distribution=gait_distribution,
    )


@router.get("/api/training/jobs", response_model=List[TrainingJobItem])
async def list_training_jobs(db: AsyncSession = Depends(get_db)) -> List[TrainingJobItem]:
    result = await db.execute(select(TrainingJob).order_by(TrainingJob.created_at.desc()))
    rows = result.scalars().all()
    return [
        TrainingJobItem(
            id=row.id,
            model_version=row.model_version,
            mlflow_run_id=row.mlflow_run_id,
            metrics=row.metrics,
            created_at=row.created_at.isoformat(),
        )
        for row in rows
    ]


@router.post("/api/training/jobs", response_model=TrainingJobItem, status_code=201)
async def create_training_job(
    body: CreateTrainingJobRequest,
    db: AsyncSession = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> TrainingJobItem:
    job = TrainingJob(
        model_version=body.model_version,
        dataset_snapshot=body.dataset_snapshot,
    )
    db.add(job)
    await db.commit()
    await db.refresh(job)
    return TrainingJobItem(
        id=job.id,
        model_version=job.model_version,
        mlflow_run_id=job.mlflow_run_id,
        metrics=job.metrics,
        created_at=job.created_at.isoformat(),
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


@router.post("/api/training/start", response_model=TrainingJobItem, status_code=202)
async def start_training(
    db: AsyncSession = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> TrainingJobItem:
    """Startet Fine-tuning in einem Hintergrundthread.
    Exportiert zunächst das Bulk-COCO-ZIP aus der DB, legt einen TrainingJob-Eintrag an
    und übergibt alles an start_training_thread()."""
    from ..trainer import start_training_thread as _train_thread, _states, _lock as _t_lock, TrainingState

    # Prüfen ob bereits ein Training läuft
    with _t_lock:
        running = [s for s in _states.values() if s.status in ("queued", "waiting", "running")]
    if running:
        raise HTTPException(409, "Ein Training läuft bereits. Bitte warten bis es abgeschlossen ist.")

    # COCO-Daten aus DB lesen (analog zu export_bulk_coco)
    v_result = await db.execute(
        select(Video).where(Video.training_consent == True).where(Video.status == "done")  # noqa: E712
    )
    valid_videos = [v for v in v_result.scalars().all() if v.output_path and Path(v.output_path).exists()]
    if not valid_videos:
        raise HTTPException(404, "Keine Trainingsvideos mit Freigabe vorhanden.")

    video_ids = [v.job_id for v in valid_videos]
    f_result = await db.execute(
        select(Frame).where(Frame.video_id.in_(video_ids)).order_by(Frame.video_id, Frame.frame_nr)
    )
    frames_orm = f_result.scalars().all()
    frame_ids = [f.id for f in frames_orm]

    ann_result = await db.execute(select(Annotation).where(Annotation.frame_id.in_(frame_ids)))
    ann_by_frame_id: dict[int, list] = {
        a.frame_id: (a.keypoints if isinstance(a.keypoints, list) else [])
        for a in ann_result.scalars().all()
    }
    kp_result = await db.execute(select(Keypoint).where(Keypoint.frame_id.in_(frame_ids)))
    kp_by_frame_id: dict[int, list] = {}
    for kp in kp_result.scalars().all():
        kp_by_frame_id.setdefault(kp.frame_id, [])
        if isinstance(kp.data, list):
            kp_by_frame_id[kp.frame_id].extend(kp.data)

    frames_by_video: dict[str, list[dict]] = {}
    ann_by_frame_nr: dict[str, dict[int, list]] = {}
    kp_by_frame_nr:  dict[str, dict[int, list]] = {}
    for f in frames_orm:
        frames_by_video.setdefault(f.video_id, []).append(
            {"frame_nr": f.frame_nr, "timestamp_ms": f.timestamp_ms}
        )
        if f.id in ann_by_frame_id:
            ann_by_frame_nr.setdefault(f.video_id, {})[f.frame_nr] = ann_by_frame_id[f.id]
        if f.id in kp_by_frame_id:
            kp_by_frame_nr.setdefault(f.video_id, {})[f.frame_nr] = kp_by_frame_id[f.id]

    jobs_data = [
        {
            "job_id":       v.job_id,
            "output_path":  v.output_path,
            "frames":       frames_by_video.get(v.job_id, []),
            "ann_by_frame": ann_by_frame_nr.get(v.job_id, {}),
            "kp_by_frame":  kp_by_frame_nr.get(v.job_id, {}),
        }
        for v in valid_videos
    ]

    # ZIP synchron im Thread-Pool generieren
    loop = asyncio.get_running_loop()
    zip_bytes: bytes = await loop.run_in_executor(None, _build_bulk_coco_zip, jobs_data)

    # ZIP in Tempfile schreiben (wird vom Training-Thread gelöscht)
    import tempfile as _tmp
    with _tmp.NamedTemporaryFile(delete=False, suffix=".zip", prefix="tlt_train_") as tf:
        tf.write(zip_bytes)
        zip_path = tf.name

    # AI-Config für Modellpfade
    from ..ai_config import get_ai_config
    cfg = get_ai_config()
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")
    new_version = f"v0.3-finetune-{ts_tag}"
    output_model = str(MODELS_DIR / f"hrnet_w32_finetuned_{ts_tag}.pth")

    # TrainingJob in DB anlegen (output_model_path für Rollback nach Neustart)
    tj = TrainingJob(
        model_version=new_version,
        dataset_snapshot={
            "source": "bulk_export",
            "num_videos": len(valid_videos),
            "output_model_path": output_model,
        },
    )
    db.add(tj)
    await db.commit()
    await db.refresh(tj)

    # In-Memory State initialisieren
    with _t_lock:
        _states[tj.id] = TrainingState(
            job_id=tj.id,
            status="queued",
            total_epochs=50,
            output_model_path=output_model,
        )

    # Hintergrundthread starten
    threading.Thread(
        target=_train_thread,
        args=(tj.id, zip_path, cfg.pose_model or "", cfg.pose_config or "", output_model, _DB_URL_SYNC),
        daemon=True,
        name=f"training-{tj.id}",
    ).start()

    return TrainingJobItem(
        id=tj.id,
        model_version=new_version,
        mlflow_run_id=None,
        metrics=None,
        created_at=tj.created_at.isoformat(),
        status="queued",
        epoch=0,
        total_epochs=50,
    )


@router.get("/api/training/status/{job_id}", response_model=TrainingStatusResponse)
async def get_training_status(job_id: int, db: AsyncSession = Depends(get_db)) -> TrainingStatusResponse:
    """Gibt Echtzeit-Fortschritt eines laufenden oder abgeschlossenen Fine-tuning-Jobs zurück.
    Fällt auf DB zurück, wenn der In-Memory State (z.B. nach Neustart) nicht verfügbar ist."""
    from ..trainer import _states, _lock as _t_lock
    with _t_lock:
        state = _states.get(job_id)
    if state:
        return TrainingStatusResponse(
            job_id=state.job_id,
            status=state.status,
            epoch=state.epoch,
            total_epochs=state.total_epochs,
            loss=state.loss,
            message=state.message,
        )
    # DB-Fallback: Status aus gespeicherten Metriken ableiten
    tj_result = await db.execute(select(TrainingJob).where(TrainingJob.id == job_id))
    tj = tj_result.scalar_one_or_none()
    if not tj:
        raise HTTPException(404, "Training-Job nicht gefunden.")
    if tj.metrics and isinstance(tj.metrics, dict):
        epochs_run = int(tj.metrics.get("epochs_run", 0))
        loss = float(tj.metrics.get("train_loss", 0.0))
        db_status = "done"
    else:
        epochs_run, loss, db_status = 0, 0.0, "queued"
    return TrainingStatusResponse(
        job_id=job_id,
        status=db_status,
        epoch=epochs_run,
        total_epochs=50,
        loss=loss,
        message="Aus Datenbank wiederhergestellt." if tj.metrics else "Kein Status verfügbar.",
    )


@router.post("/api/training/activate/{job_id}")
async def activate_model(
    job_id: int,
    db: AsyncSession = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> dict:
    """Aktiviert ein fertig trainiertes Modell: aktualisiert config.yaml und
    invalidiert die AIConfig- und PoseEstimator-Singletons (wirkt beim nächsten Video)."""
    from ..trainer import _states, _lock as _t_lock
    import yaml

    with _t_lock:
        state = _states.get(job_id)

    # TrainingJob aus DB laden
    tj_result = await db.execute(select(TrainingJob).where(TrainingJob.id == job_id))
    tj = tj_result.scalar_one_or_none()
    if not tj:
        raise HTTPException(404, "Training-Job nicht gefunden.")

    # Modellpfad: erst aus In-Memory State, dann aus DB (dataset_snapshot) – robust nach Neustart
    output_model: str | None = None
    if state and state.status == "done" and state.output_model_path:
        output_model = state.output_model_path
    elif tj.dataset_snapshot and isinstance(tj.dataset_snapshot, dict):
        output_model = tj.dataset_snapshot.get("output_model_path")

    if not output_model:
        raise HTTPException(409, "Training nicht abgeschlossen oder Modellpfad unbekannt.")
    if not Path(output_model).exists():
        raise HTTPException(404, f"Modell-Datei nicht gefunden: {output_model}")

    new_version = tj.model_version or "v0.3-finetune"

    # config.yaml aktualisieren
    config_path = Path(__file__).parent.parent.parent / "config.yaml"
    try:
        with open(config_path) as f:
            cfg_dict = yaml.safe_load(f) or {}
        cfg_dict.setdefault("ai", {})
        cfg_dict["ai"]["pose_model"]     = output_model
        cfg_dict["ai"]["model_version"]  = new_version
        with open(config_path, "w") as f:
            yaml.dump(cfg_dict, f, allow_unicode=True, default_flow_style=False)
    except OSError as exc:
        logger.warning("config.yaml konnte nicht geschrieben werden: %s", exc)

    # Singletons invalidieren → nächster Video-Job lädt neues Modell
    from .. import ai_config as _ai_mod
    from .. import pose_factory as _pf_mod
    _ai_mod._ai_config = None
    _pf_mod._estimator = None

    return {
        "activated":    output_model,
        "model_version": new_version,
        "job_id":       job_id,
    }
