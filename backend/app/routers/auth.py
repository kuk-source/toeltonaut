from pathlib import Path

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..auth import (create_access_token, get_current_user, hash_password,
                   MAX_PASSWORD_BYTES, is_admin, verify_password)
from ..database import get_db
from ..db_models import User, Video
from ..models import (
    RegisterRequest, TokenResponse,
    UserMe,
)
from fastapi import APIRouter
from ..core import _lock, jobs

router = APIRouter()


@router.post("/api/auth/register", response_model=TokenResponse, status_code=201)
async def register(body: RegisterRequest, db: AsyncSession = Depends(get_db)) -> TokenResponse:
    if len(body.password) < 8:
        raise HTTPException(422, "Passwort muss mindestens 8 Zeichen lang sein.")
    if len(body.password.encode("utf-8")) > MAX_PASSWORD_BYTES:
        raise HTTPException(422, f"Passwort darf höchstens {MAX_PASSWORD_BYTES} Byte lang sein.")
    existing = await db.execute(select(User).where(User.email == body.email))
    if existing.scalar_one_or_none() is not None:
        raise HTTPException(409, "E-Mail-Adresse bereits vergeben.")
    user = User(email=body.email, hashed_password=hash_password(body.password))
    db.add(user)
    await db.commit()
    await db.refresh(user)
    token = create_access_token(user.id, user.email)
    return TokenResponse(access_token=token)


@router.post("/api/auth/login", response_model=TokenResponse)
async def login(
    form: OAuth2PasswordRequestForm = Depends(),
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    result = await db.execute(select(User).where(User.email == form.username, User.is_active == True))
    user = result.scalar_one_or_none()
    if user is None or not verify_password(form.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="E-Mail oder Passwort falsch.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = create_access_token(user.id, user.email)
    return TokenResponse(access_token=token)


@router.get("/api/auth/me", response_model=UserMe)
async def me(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> UserMe:
    return UserMe(id=current_user.id, email=current_user.email, created_at=current_user.created_at,
                  is_admin=await is_admin(current_user, db))


@router.delete("/api/auth/account")
async def delete_account(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """DSGVO-konforme Account-Löschung: Videos, Frames, Keypoints (CASCADE), Output-Dateien, Jobs-Dict, User."""
    # 1. Alle Videos des Users aus DB laden (für Disk-Cleanup)
    videos_result = await db.execute(
        select(Video).where(Video.user_id == current_user.id)
    )
    user_videos = videos_result.scalars().all()

    # 2. Output-Dateien von Disk löschen
    for video in user_videos:
        if video.output_path:
            Path(video.output_path).unlink(missing_ok=True)

    # 3. In-Memory Jobs bereinigen (Upload-Dateien + Jobs-Dict)
    job_ids_to_remove = [v.job_id for v in user_videos]
    with _lock:
        for jid in job_ids_to_remove:
            job = jobs.pop(jid, None)
            if job and job.input_path:
                Path(job.input_path).unlink(missing_ok=True)

    # 4. Videos aus DB per Bulk-Delete (Frames + Keypoints + Annotations per CASCADE)
    await db.execute(delete(Video).where(Video.user_id == current_user.id))

    # 5. User selbst löschen
    user_email = current_user.email
    await db.delete(current_user)
    await db.commit()

    return {"deleted": user_email}
