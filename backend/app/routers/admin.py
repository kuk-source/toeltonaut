import asyncio
import io
import json
import threading
import uuid
import zipfile
from datetime import datetime
from pathlib import Path

from fastapi import BackgroundTasks, Depends, HTTPException, Request
from fastapi.responses import FileResponse, Response
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..auth import LocalAdmin, get_optional_user_or_local, is_admin, require_admin
from .. import config
from ..config import OUTPUTS_DIR, UPLOADS_DIR
from ..database import get_db
from ..db_models import Annotation, Frame, Keypoint, User, Video
from ..models import (
    AdminUserCreate, AdminUserItem, AdminUserUpdate, DatasetImportRequest, DatasetImportResponse,
)
from ..auth import hash_password
from .auth import check_password, find_user_by_email, normalize_email, other_active_admins
from fastapi import APIRouter
from ..core import _DB_URL_SYNC, logger

router = APIRouter()


@router.get("/api/admin/access")
async def admin_access(
    request: Request,
    user=Depends(get_optional_user_or_local),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Darf diese Anfrage Admin-Funktionen nutzen? Für das AdminPanel (kein Login-UI).

    mode: "local" (LOCAL_ADMIN + Anfrage von diesem Rechner), "account" (Admin-Token),
    "none". local_admin_enabled verrät nur, ob LOCAL_ADMIN gesetzt ist."""
    admin = await is_admin(user, db)
    mode = "local" if isinstance(user, LocalAdmin) else ("account" if admin else "none")
    return {"is_admin": admin, "mode": mode, "local_admin_enabled": config.LOCAL_ADMIN}


# ── Benutzerverwaltung (Admin) ───────────────────────────────────────────────

async def _user_item(db: AsyncSession, user: User) -> AdminUserItem:
    count = (await db.execute(
        select(func.count()).select_from(Video).where(Video.user_id == user.id)
    )).scalar_one()
    return AdminUserItem(id=user.id, email=user.email, created_at=user.created_at,
                         is_admin=bool(user.is_admin), is_active=bool(user.is_active),
                         video_count=int(count or 0))


async def _get_user_or_404(db: AsyncSession, user_id: int) -> User:
    user = (await db.execute(select(User).where(User.id == user_id))).scalar_one_or_none()
    if user is None:
        raise HTTPException(404, "Benutzer nicht gefunden.")
    return user


def _is_self(admin, user: User) -> bool:
    return getattr(admin, "id", None) is not None and admin.id == user.id


@router.get("/api/admin/users", response_model=list[AdminUserItem])
async def admin_list_users(
    db: AsyncSession = Depends(get_db),
    _admin=Depends(require_admin),
) -> list[AdminUserItem]:
    counts = dict((await db.execute(
        select(Video.user_id, func.count()).where(Video.user_id.isnot(None))
        .group_by(Video.user_id)
    )).all())
    users = (await db.execute(select(User).order_by(User.created_at, User.id))).scalars().all()
    return [AdminUserItem(id=u.id, email=u.email, created_at=u.created_at,
                          is_admin=bool(u.is_admin), is_active=bool(u.is_active),
                          video_count=int(counts.get(u.id, 0)))
            for u in users]


@router.post("/api/admin/users", response_model=AdminUserItem, status_code=201)
async def admin_create_user(
    body: AdminUserCreate,
    db: AsyncSession = Depends(get_db),
    _admin=Depends(require_admin),
) -> AdminUserItem:
    email = normalize_email(body.email)
    check_password(body.password)
    if await find_user_by_email(db, email) is not None:
        raise HTTPException(409, "E-Mail-Adresse bereits vergeben.")
    user = User(email=email, hashed_password=hash_password(body.password),
                is_admin=bool(body.is_admin), is_active=True)
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return await _user_item(db, user)


@router.patch("/api/admin/users/{user_id}", response_model=AdminUserItem)
async def admin_update_user(
    user_id: int,
    body: AdminUserUpdate,
    db: AsyncSession = Depends(get_db),
    admin=Depends(require_admin),
) -> AdminUserItem:
    user = await _get_user_or_404(db, user_id)
    demote = body.is_admin is False or body.is_active is False
    if demote and _is_self(admin, user):
        raise HTTPException(409, "Den eigenen Account nicht deaktivieren oder degradieren.")
    if demote and user.is_admin and user.is_active and await other_active_admins(db, user.id) == 0:
        raise HTTPException(409, "Letzter aktiver Admin – erst einen anderen Admin ernennen.")
    if body.password is not None:
        user.hashed_password = hash_password(check_password(body.password))
    if body.is_admin is not None:
        user.is_admin = body.is_admin
    if body.is_active is not None:
        user.is_active = body.is_active
    await db.commit()
    await db.refresh(user)
    return await _user_item(db, user)


@router.delete("/api/admin/users/{user_id}", status_code=204)
async def admin_delete_user(
    user_id: int,
    db: AsyncSession = Depends(get_db),
    admin=Depends(require_admin),
) -> Response:
    """Löscht das Konto; seine Videos gehen an den löschenden Admin über. Der lokale
    Admin (LOCAL_ADMIN, ohne Konto) übergibt sie an den ältesten anderen aktiven Admin
    (gibt es keinen: Videos ohne Besitzer = nur für Admins sichtbar)."""
    user = await _get_user_or_404(db, user_id)
    if _is_self(admin, user):
        raise HTTPException(409, "Den eigenen Account nicht hier löschen.")
    if user.is_admin and user.is_active and await other_active_admins(db, user.id) == 0:
        raise HTTPException(409, "Letzter aktiver Admin – erst einen anderen Admin ernennen.")
    heir = getattr(admin, "id", None)
    if heir is None:
        heir = (await db.execute(
            select(User.id).where(User.is_admin == True, User.is_active == True,  # noqa: E712
                                  User.id != user.id)
            .order_by(User.created_at, User.id).limit(1)
        )).scalar_one_or_none()
    await db.execute(update(Video).where(Video.user_id == user.id).values(user_id=heir))
    await db.delete(user)
    await db.commit()
    return Response(status_code=204)


@router.post("/api/admin/import-dataset", response_model=DatasetImportResponse)
async def admin_import_dataset(
    req: DatasetImportRequest,
    background_tasks: BackgroundTasks,
    _admin: User = Depends(require_admin),
) -> DatasetImportResponse:
    """Startet einen asynchronen Wikimedia-Bild-Import.

    Lädt lizenzgeprüfte Bilder (CC BY / CC BY-SA) von Wikimedia Commons herunter
    und legt für jedes Bild einen Video- und Frame-0-Eintrag in der DB an –
    bereit zum Annotieren im Annotations-Tool.

    Body:
        source:     "wikimedia" (derzeit einzige Option)
        category:   Wikimedia-Kategoriename ohne "Category:"-Präfix
        max_images: Maximale Anzahl Bilder (1–200)

    Returns:
        import_job_id: eindeutige ID für diesen Import-Lauf
        status:        "started"
        message:       Beschreibung
    """
    if req.source != "wikimedia":
        raise HTTPException(400, f"Unbekannte Quelle: {req.source!r}. Erlaubt: 'wikimedia'")
    if not (1 <= req.max_images <= 200):
        raise HTTPException(422, "max_images muss zwischen 1 und 200 liegen.")

    import_job_id = str(uuid.uuid4())

    def _run_import() -> None:
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
        try:
            from backend.scripts.import_dataset import run_import
        except ImportError:
            # Fallback: direkter relativer Import wenn als Package gestartet
            from scripts.import_dataset import run_import  # type: ignore[no-redef]

        logger.info(
            "Dataset-Import gestartet: import_job_id=%s category=%r max=%d",
            import_job_id, req.category, req.max_images,
        )
        try:
            stats = run_import(
                category=req.category,
                max_images=req.max_images,
                output_dir=OUTPUTS_DIR,
                db_url=_DB_URL_SYNC,
                dry_run=False,
            )
            logger.info(
                "Dataset-Import abgeschlossen: import_job_id=%s downloaded=%d skipped=%d errors=%d",
                import_job_id,
                stats.get("downloaded", 0),
                stats.get("skipped", 0),
                stats.get("errors", 0),
            )
        except Exception:
            logger.exception("Dataset-Import fehlgeschlagen: import_job_id=%s", import_job_id)

    background_tasks.add_task(
        lambda: threading.Thread(target=_run_import, daemon=True, name=f"dataset-import-{import_job_id[:8]}").start()
    )

    return DatasetImportResponse(
        import_job_id=import_job_id,
        status="started",
        message=f"Import gestartet: Category:{req.category}, max. {req.max_images} Bilder.",
    )


@router.delete("/api/admin/reset", response_model=dict)
async def admin_reset_all(
    db: AsyncSession = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> dict:
    """Löscht ALLE Videos, Frames, Keypoints, Annotationen und Output-Dateien."""
    result = await db.execute(delete(Video))
    await db.commit()

    deleted_files = 0
    for p in OUTPUTS_DIR.glob("*"):
        if p.is_file():
            p.unlink(missing_ok=True)
            deleted_files += 1
    for p in UPLOADS_DIR.glob("*"):
        if p.is_file():
            p.unlink(missing_ok=True)

    logger.warning("Admin-Reset: %d Videos und %d Dateien gelöscht", result.rowcount, deleted_files)
    return {"deleted_videos": result.rowcount, "deleted_files": deleted_files}


def _video_to_dict(v: "Video") -> dict:
    return {
        "job_id": v.job_id,
        "filename": v.filename,
        "horse_name": v.horse_name,
        "gait_label": v.gait_label,
        "gait_detected": v.gait_detected,
        "status": v.status,
        "training_consent": v.training_consent,
        "is_training_contribution": v.is_training_contribution,
        "output_path": v.output_path,
        "created_at": v.created_at.isoformat() if v.created_at else None,
    }


@router.get("/api/admin/backup/full")
async def admin_backup_full(
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> FileResponse:
    """ZIP: alle analysierten Videos + vollständiger DB-Export."""
    import tempfile

    v_result = await db.execute(select(Video))
    videos_json = json.dumps(
        [_video_to_dict(v) for v in v_result.scalars().all()],
        ensure_ascii=False, indent=2, default=str,
    )

    def build() -> str:
        tmp = tempfile.mktemp(suffix=".zip")
        with zipfile.ZipFile(tmp, "w") as zf:
            zf.writestr("db/videos.json", videos_json, compress_type=zipfile.ZIP_DEFLATED)
            for mp4 in OUTPUTS_DIR.glob("*.mp4"):
                zf.write(str(mp4), f"videos/{mp4.name}", compress_type=zipfile.ZIP_STORED)
        return tmp

    zip_path = await asyncio.get_running_loop().run_in_executor(None, build)
    background_tasks.add_task(lambda: Path(zip_path).unlink(missing_ok=True))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename=f"toeltonaut_backup_full_{ts}.zip",
    )


@router.get("/api/admin/backup/learned")
async def admin_backup_learned(
    db: AsyncSession = Depends(get_db),
    _admin: User = Depends(require_admin),
) -> Response:
    """ZIP: Keypoints + Annotationen aller freigegebenen Videos (kein Videomaterial)."""
    v_result = await db.execute(
        select(Video).where(Video.training_consent == True)  # noqa: E712
    )
    videos = v_result.scalars().all()
    if not videos:
        raise HTTPException(404, "Keine freigegebenen Videos vorhanden.")

    video_ids = [v.job_id for v in videos]

    f_result = await db.execute(
        select(Frame)
        .where(Frame.video_id.in_(video_ids))
        .order_by(Frame.video_id, Frame.frame_nr)
    )
    frames = f_result.scalars().all()
    frame_ids = [f.id for f in frames]

    kp_result = await db.execute(select(Keypoint).where(Keypoint.frame_id.in_(frame_ids)))
    kp_by_frame: dict[int, list] = {}
    for kp in kp_result.scalars().all():
        if isinstance(kp.data, list):
            kp_by_frame.setdefault(kp.frame_id, []).extend(kp.data)

    ann_result = await db.execute(select(Annotation).where(Annotation.frame_id.in_(frame_ids)))
    ann_by_frame: dict[int, list] = {
        ann.frame_id: (ann.keypoints if isinstance(ann.keypoints, list) else [])
        for ann in ann_result.scalars().all()
    }

    frames_by_video: dict[str, list] = {}
    for f in frames:
        frames_by_video.setdefault(f.video_id, []).append({
            "frame_nr": f.frame_nr,
            "timestamp_ms": f.timestamp_ms,
            "gait": f.gait,
            "is_side_view": f.is_side_view,
            "keypoints": kp_by_frame.get(f.id, []),
            "annotation": ann_by_frame.get(f.id),
        })

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "metadata.json",
            json.dumps([_video_to_dict(v) for v in videos], ensure_ascii=False, indent=2, default=str),
        )
        for vid_id, vid_frames in frames_by_video.items():
            zf.writestr(
                f"keypoints/{vid_id}.json",
                json.dumps(vid_frames, ensure_ascii=False, default=str),
            )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="toeltonaut_backup_learned_{ts}.zip"'},
    )
