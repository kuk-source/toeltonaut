from pathlib import Path
import os

# ai_config darf NICHT config.py importieren (zirkuläre Importe vermeiden).
# config.py importiert ai_config – Richtung ist immer config → ai_config.
from .ai_config import get_ai_config as _get_ai_config

_ai = _get_ai_config()

DATABASE_URL: str = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://toeltonaut:toeltonaut@localhost:5432/toeltonaut",
)

UPLOADS_DIR = Path(os.getenv("UPLOADS_DIR", "/data/uploads"))
OUTPUTS_DIR = Path(os.getenv("OUTPUTS_DIR", "/data/outputs"))
# Trained/fine-tuned models landen im persistenten Volume, nicht im Image-Layer
MODELS_DIR  = Path(os.getenv("MODELS_DIR",  "/data/models"))
OUTPUT_TTL_HOURS = int(os.getenv("OUTPUT_TTL_HOURS", "24"))
UPLOAD_TTL_HOURS = int(os.getenv("UPLOAD_TTL_HOURS", str(_ai.upload_ttl_hours)))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "4096"))

# Werte aus config.yaml, überschreibbar via Umgebungsvariablen.
YOLO_MODEL = os.getenv("YOLO_MODEL", _ai.model_path)
YOLO_CONF = float(os.getenv("YOLO_CONF", str(_ai.yolo_conf)))
YOLO_IMGSZ = int(os.getenv("YOLO_IMGSZ", str(_ai.yolo_imgsz)))
# VID_STRIDE: None = automatisch pro Video (siehe app/strides.py); Zahl = fester Analyse-Stride.
_vs_env = os.getenv("VID_STRIDE")
if _vs_env is not None:
    VID_STRIDE: int | None = None if _vs_env.strip().lower() == "auto" else int(_vs_env)
else:
    VID_STRIDE = _ai.vid_stride
ANALYSIS_TARGET_HZ = float(os.getenv("ANALYSIS_TARGET_HZ", str(_ai.analysis_target_hz)))
OUTPUT_TARGET_FPS = float(os.getenv("OUTPUT_TARGET_FPS", str(_ai.output_target_fps)))
# Stride alter Jobs ohne gespeicherte Werte (bis Dez 2026 fest 2)
LEGACY_VID_STRIDE = 2
MAX_OUTPUT_WIDTH = int(os.getenv("MAX_OUTPUT_WIDTH", str(_ai.max_output_width)))

_DEFAULT_SECRET = "dev-secret-key-change-in-production"
# Kein Default mehr (Sprint 3, R3.1): ohne eigenen Schlüssel ließen sich Tokens fälschen.
# Nur Tests/Entwicklung dürfen mit ALLOW_DEV_SECRET=1 auf den Entwicklungswert zurückfallen.
SECRET_KEY: str = os.getenv("SECRET_KEY", "")
if not SECRET_KEY or SECRET_KEY == _DEFAULT_SECRET:
    if os.getenv("ALLOW_DEV_SECRET", "").lower() in ("1", "true", "yes"):
        SECRET_KEY = _DEFAULT_SECRET
    else:
        raise RuntimeError(
            "SECRET_KEY fehlt oder ist der Entwicklungswert – in .env setzen, z. B. "
            "SECRET_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')"
        )

def _env_flag(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes")


# Rollen stehen in users.is_admin (Alembic 0007). ADMIN_EMAILS dient nur noch als
# Bootstrap: Konten mit diesen E-Mails werden bei Migration 0007 und bei jedem Start
# zum Admin befördert (nie degradiert).
ADMIN_EMAILS: set[str] = {
    e.strip().lower() for e in os.getenv("ADMIN_EMAILS", "").split(",") if e.strip()
}

# Notfall-Zugang: LOCAL_ADMIN=true macht Anfragen ohne Anmeldung von dieser Maschine
# (Loopback / Docker-Bridge, siehe auth.LOCAL_NETWORKS) zum Admin – auch bei AUTH_REQUIRED.
LOCAL_ADMIN: bool = _env_flag("LOCAL_ADMIN")

# Login-Pflicht für alle /api/*-Routen außer Status/Setup/Login/Logout/Health/Docs.
# Code-Default false (Tests, Entwicklung); docker-compose setzt true.
AUTH_REQUIRED: bool = _env_flag("AUTH_REQUIRED")

# Selbstregistrierung (POST /api/auth/register); sonst legt ein Admin Benutzer an.
ALLOW_REGISTRATION: bool = _env_flag("ALLOW_REGISTRATION")

CORS_ORIGINS: list[str] = [
    o.strip()
    for o in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000").split(",")
    if o.strip()
]

for _d in (UPLOADS_DIR, OUTPUTS_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
