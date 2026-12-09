import ipaddress
from datetime import datetime, timedelta, timezone

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
import bcrypt
import jwt  # PyJWT – ersetzt python-jose (Sprint 3, R3.2: CVEs, unmaintained)
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from . import config
from .config import ADMIN_EMAILS, SECRET_KEY
from .database import get_db
from .db_models import User

ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24

# bcrypt verarbeitet höchstens 72 Byte; längere Passwörter lehnt register() ab.
# passlib entfernt: 1.7.4 bricht mit bcrypt ≥ 4.1 (Registrierung warf ValueError).
MAX_PASSWORD_BYTES = 72
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")
oauth2_scheme_optional = OAuth2PasswordBearer(tokenUrl="/api/auth/login", auto_error=False)


def hash_password(password: str) -> str:
    pw = password.encode("utf-8")
    if len(pw) > MAX_PASSWORD_BYTES:
        raise ValueError(f"Passwort länger als {MAX_PASSWORD_BYTES} Byte")
    return bcrypt.hashpw(pw, bcrypt.gensalt()).decode("ascii")


def verify_password(plain: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("ascii"))
    except ValueError:  # zu lang oder kein gültiger Hash
        return False


def create_access_token(user_id: int, email: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    payload = {"sub": str(user_id), "email": email, "exp": expire}
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def decode_token(token: str) -> dict:
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    except jwt.PyJWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Ungültiges oder abgelaufenes Token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


async def _user_from_token(token: str, db: AsyncSession) -> User:
    payload = decode_token(token)
    user_id = int(payload["sub"])
    result = await db.execute(select(User).where(User.id == user_id, User.is_active == True))
    user = result.scalar_one_or_none()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Benutzer nicht gefunden.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


async def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    return await _user_from_token(token, db)


async def get_optional_user(
    token: str | None = Depends(oauth2_scheme_optional),
    db: AsyncSession = Depends(get_db),
) -> User | None:
    if token is None:
        return None
    try:
        return await _user_from_token(token, db)
    except HTTPException:
        return None


# ── Lokaler Admin (LOCAL_ADMIN) ──────────────────────────────────────────────
# Das Frontend hat kein Login (Ein-Personen-Hobbyprojekt, Ports nur auf 127.0.0.1).
# Mit LOCAL_ADMIN=true gelten Anfragen OHNE gültigen Token als Admin – aber nur,
# wenn sie nachweislich von dieser Maschine kommen:
#   * direkter Peer (request.client.host) in 127.0.0.0/8, ::1 oder 172.16.0.0/12.
#     Im Container sieht das Backend nie 127.0.0.1: Aufrufe über den nginx-Frontend-
#     Container kommen von dessen Compose-Adresse (z. B. 172.18.0.4), direkte Aufrufe
#     auf 127.0.0.1:8000 über docker-proxy vom Bridge-Gateway (z. B. 172.18.0.1).
#   * hat nginx X-Forwarded-For gesetzt, muss auch der LETZTE Eintrag (von nginx
#     angehängte $remote_addr = echter Browser) in diesen Netzen liegen. Damit bleibt
#     ein Browser aus dem LAN (BIND_ADDR=0.0.0.0 → z. B. 192.168.x.y) ausgesperrt,
#     obwohl nginx selbst aus dem Docker-Netz anfragt. Frühere Einträge sind vom Client
#     fälschbar und werden ignoriert.
LOCAL_NETWORKS = tuple(ipaddress.ip_network(n) for n in (
    "127.0.0.0/8", "::1/128", "172.16.0.0/12",
))


class LocalAdmin:
    """Platzhalter für den lokalen Admin ohne Konto (kein DB-Eintrag, keine id)."""
    id = None
    email = "local-admin"
    is_local_admin = True

    def __repr__(self) -> str:  # pragma: no cover
        return "LocalAdmin()"


LOCAL_ADMIN_USER = LocalAdmin()


def _is_local_address(host: str | None) -> bool:
    if not host:
        return False
    try:
        addr = ipaddress.ip_address(host.strip().split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return any(addr in net for net in LOCAL_NETWORKS)


def is_local_request(request: Request) -> bool:
    """True, wenn Peer und (falls vorhanden) letzter X-Forwarded-For-Eintrag lokal sind."""
    if not _is_local_address(request.client.host if request.client else None):
        return False
    xff = request.headers.get("x-forwarded-for")
    if xff:
        last = xff.split(",")[-1].strip()
        if not _is_local_address(last):
            return False
    return True


def local_admin_allowed(request: Request) -> bool:
    return config.LOCAL_ADMIN and is_local_request(request)


async def get_request_user(
    request: Request,
    token: str | None = Depends(oauth2_scheme_optional),
    db: AsyncSession = Depends(get_db),
) -> "User | LocalAdmin | None":
    """Wer fragt an? Gültiger Token → Konto (wie bisher). Ohne Token bzw. mit
    ungültigem Token: LocalAdmin bei LOCAL_ADMIN + lokaler Adresse, sonst None
    (ungültiger Token ohne lokalen Admin → 401 wie bisher)."""
    if token is not None:
        try:
            return await _user_from_token(token, db)
        except HTTPException:
            # Veralteter Token aus der Zeit mit Login-UI darf den lokalen Admin
            # nicht aussperren – es gibt keinen Weg mehr, ihn zu erneuern.
            if local_admin_allowed(request):
                return LOCAL_ADMIN_USER
            raise
    if local_admin_allowed(request):
        return LOCAL_ADMIN_USER
    return None


async def get_optional_user_or_local(
    request: Request,
    token: str | None = Depends(oauth2_scheme_optional),
    db: AsyncSession = Depends(get_db),
) -> "User | LocalAdmin | None":
    """Wie get_optional_user (ungültiger Token → anonym), aber mit lokalem Admin.
    Nur für Rechteprüfungen (_require_owner) – nie für user_id beim Anlegen."""
    if token is not None:
        try:
            return await _user_from_token(token, db)
        except HTTPException:
            pass
    return LOCAL_ADMIN_USER if local_admin_allowed(request) else None


async def is_admin(user: "User | LocalAdmin | None", db: AsyncSession) -> bool:
    """Admin = lokaler Admin (LOCAL_ADMIN) oder E-Mail in ADMIN_EMAILS; ist die
    Liste leer, das zuerst registrierte Konto."""
    if user is None:
        return False
    if isinstance(user, LocalAdmin):
        return True
    if ADMIN_EMAILS:
        return user.email.lower() in ADMIN_EMAILS
    first_id = (await db.execute(select(func.min(User.id)))).scalar_one_or_none()
    return first_id is not None and user.id == first_id


async def require_admin(
    user: "User | LocalAdmin | None" = Depends(get_request_user),
    db: AsyncSession = Depends(get_db),
) -> "User | LocalAdmin":
    if user is None:
        detail = ("Admin-Zugang nur von diesem Rechner (LOCAL_ADMIN) – Anfrage kam von außerhalb."
                  if config.LOCAL_ADMIN else
                  "Anmeldung als Administrator erforderlich (oder LOCAL_ADMIN=true setzen).")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=detail,
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not await is_admin(user, db):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Nur für Administratoren.")
    return user
