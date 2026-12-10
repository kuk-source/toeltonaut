"""Anmeldung und eigenes Konto (minimal: Admin + Standardbenutzer, Cookie-Sitzung).

- Erster Benutzer: POST /api/auth/setup (nur ohne Benutzer und nur von diesem Rechner)
- weitere Benutzer legt ein Admin an (routers/admin.py); Selbstregistrierung nur mit
  ALLOW_REGISTRATION=true
- Sitzung: httpOnly-Cookie ``toeltonaut_session`` (JWT); Bearer-Header für Skripte
"""
import asyncio
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from .. import config
from ..auth import (MAX_PASSWORD_BYTES, clear_session_cookie, create_access_token,
                    get_current_user, get_optional_user, hash_password, is_local_request,
                    set_session_cookie, verify_password)
from ..database import get_db
from ..db_models import User, Video
from ..models import (AuthStatus, LoginResponse, PasswordChangeRequest, RegisterRequest,
                      TokenResponse, UserMe)

router = APIRouter()

# Kleine Bremse gegen Durchprobieren (keine Rate-Limits – Hobbyprojekt)
LOGIN_FAIL_DELAY_S = 0.5


# ── Hilfsfunktionen (auch für die Benutzerverwaltung in routers/admin.py) ─────

def normalize_email(email: str | None) -> str:
    e = (email or "").strip().lower()
    if "@" not in e or len(e) > 255 or any(c.isspace() for c in e):
        raise HTTPException(422, "Bitte eine gültige E-Mail-Adresse angeben.")
    return e


def check_password(password: str | None) -> str:
    if not password or len(password) < 8:
        raise HTTPException(422, "Passwort muss mindestens 8 Zeichen lang sein.")
    if len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
        raise HTTPException(422, f"Passwort darf höchstens {MAX_PASSWORD_BYTES} Byte lang sein.")
    return password


async def find_user_by_email(db: AsyncSession, email: str) -> User | None:
    return (await db.execute(
        select(User).where(func.lower(User.email) == email)
    )).scalar_one_or_none()


async def count_users(db: AsyncSession) -> int:
    return int((await db.execute(select(func.count()).select_from(User))).scalar_one() or 0)


async def other_active_admins(db: AsyncSession, exclude_id: int) -> int:
    return int((await db.execute(
        select(func.count()).select_from(User)
        .where(User.is_admin == True, User.is_active == True, User.id != exclude_id)  # noqa: E712
    )).scalar_one() or 0)


def user_out(user: User) -> UserMe:
    return UserMe(id=user.id, email=user.email, created_at=user.created_at,
                  is_admin=bool(user.is_admin))


def _login_response(user: User, request: Request, response: Response) -> LoginResponse:
    token = create_access_token(user.id, user.email)
    set_session_cookie(response, request, token)
    return LoginResponse(**user_out(user).model_dump(), access_token=token)


# ── Endpunkte ─────────────────────────────────────────────────────────────────

@router.get("/api/auth/status", response_model=AuthStatus)
async def auth_status(
    db: AsyncSession = Depends(get_db),
    user: User | None = Depends(get_optional_user),
) -> AuthStatus:
    """Ohne Login abrufbar: Ersteinrichtung nötig? Login-Pflicht? Wer ist angemeldet?"""
    return AuthStatus(
        needs_setup=await count_users(db) == 0,
        auth_required=config.AUTH_REQUIRED,
        user=user_out(user) if user is not None else None,
    )


@router.post("/api/auth/setup", response_model=LoginResponse)
async def setup(
    body: RegisterRequest,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
) -> LoginResponse:
    """Ersten Benutzer als Admin anlegen – nur ohne Benutzer und nur von diesem Rechner.
    Übernimmt alle Videos ohne Besitzer (Uploads aus der Zeit ohne Login)."""
    if await count_users(db) > 0:
        raise HTTPException(409, "Einrichtung bereits abgeschlossen – bitte anmelden.")
    if not is_local_request(request):
        raise HTTPException(403, "Die Ersteinrichtung ist nur direkt auf diesem Rechner "
                                 "möglich (http://localhost).")
    email = normalize_email(body.email)
    user = User(email=email, hashed_password=hash_password(check_password(body.password)),
                is_admin=True, is_active=True)
    db.add(user)
    await db.flush()
    await db.execute(update(Video).where(Video.user_id.is_(None)).values(user_id=user.id))
    await db.commit()
    await db.refresh(user)
    return _login_response(user, request, response)


@router.post("/api/auth/login", response_model=LoginResponse)
async def login(request: Request, response: Response,
                db: AsyncSession = Depends(get_db)) -> LoginResponse:
    """JSON ``{email, password}``; das alte Formular-Format (username/password) geht weiter."""
    if "application/json" in request.headers.get("content-type", ""):
        try:
            data = await request.json()
        except ValueError:
            raise HTTPException(422, "Ungültige Anfrage.")
        data = data if isinstance(data, dict) else {}
    else:
        data = dict(await request.form())
    email = data.get("email") or data.get("username")
    password = data.get("password")
    if not isinstance(email, str) or not isinstance(password, str) or not email or not password:
        raise HTTPException(422, "E-Mail und Passwort angeben.")

    user = await find_user_by_email(db, email.strip().lower())
    if user is None or not verify_password(password, user.hashed_password):
        await asyncio.sleep(LOGIN_FAIL_DELAY_S)
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "E-Mail oder Passwort falsch.",
                            headers={"WWW-Authenticate": "Bearer"})
    if not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED,
                            "Dieses Konto ist deaktiviert – bitte an einen Admin wenden.",
                            headers={"WWW-Authenticate": "Bearer"})
    return _login_response(user, request, response)


@router.post("/api/auth/logout", status_code=204)
async def logout() -> Response:
    res = Response(status_code=204)
    clear_session_cookie(res)
    return res


@router.get("/api/auth/me", response_model=UserMe)
async def me(current_user: User = Depends(get_current_user)) -> UserMe:
    return user_out(current_user)


@router.post("/api/auth/password", status_code=204)
async def change_password(
    body: PasswordChangeRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Response:
    if not verify_password(body.old_password, current_user.hashed_password):
        await asyncio.sleep(LOGIN_FAIL_DELAY_S)
        raise HTTPException(400, "Das bisherige Passwort ist falsch.")
    current_user.hashed_password = hash_password(check_password(body.new_password))
    await db.commit()
    return Response(status_code=204)


@router.post("/api/auth/register", response_model=TokenResponse, status_code=201)
async def register(body: RegisterRequest, request: Request, response: Response,
                   db: AsyncSession = Depends(get_db)) -> TokenResponse:
    """Selbstregistrierung nur mit ALLOW_REGISTRATION=true – immer als Standardbenutzer."""
    if not config.ALLOW_REGISTRATION:
        raise HTTPException(403, "Registrierung deaktiviert – Benutzer legt ein Admin an.")
    email = normalize_email(body.email)
    check_password(body.password)
    if await find_user_by_email(db, email) is not None:
        raise HTTPException(409, "E-Mail-Adresse bereits vergeben.")
    user = User(email=email, hashed_password=hash_password(body.password), is_admin=False)
    db.add(user)
    await db.commit()
    await db.refresh(user)
    token = create_access_token(user.id, user.email)
    set_session_cookie(response, request, token)
    return TokenResponse(access_token=token)


@router.delete("/api/auth/account")
async def delete_account(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """DSGVO-konforme Account-Löschung: Videos, Frames, Keypoints (CASCADE), Output-Dateien, User.
    Der letzte aktive Admin kann sich nicht selbst löschen."""
    if current_user.is_admin and current_user.is_active \
            and await other_active_admins(db, current_user.id) == 0:
        raise HTTPException(409, "Letzter aktiver Admin – erst einen anderen Admin ernennen.")
    user_videos = (await db.execute(
        select(Video).where(Video.user_id == current_user.id)
    )).scalars().all()
    for video in user_videos:
        for p in (video.output_path, video.input_path):
            if p:
                Path(p).unlink(missing_ok=True)

    # Frames + Keypoints + Annotations per CASCADE
    await db.execute(delete(Video).where(Video.user_id == current_user.id))
    user_email = current_user.email
    await db.delete(current_user)
    await db.commit()
    return {"deleted": user_email}
