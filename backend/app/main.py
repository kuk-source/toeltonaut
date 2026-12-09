import asyncio
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import CORS_ORIGINS, MAX_UPLOAD_MB, SECRET_KEY, _DEFAULT_SECRET
from .database import init_db
from .core import _recover_completed_jobs, _recover_unfinished_jobs, logger
from .migrations import _migrate_add_frame_unique_constraint, _migrate_add_side_view_column, _migrate_add_training_columns
from .routers import jobs, analysis, auth, annotations, export, training, admin

app = FastAPI(title="Töltonaut API", version="0.1.0", docs_url="/api/docs", redoc_url="/api/redoc")
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _limit_upload_size(request, call_next):
    """Zu große Uploads abweisen, bevor Starlette sie in eine Temp-Datei spoolt."""
    if request.url.path == "/api/upload":
        length = request.headers.get("content-length")
        # + 1 MB Spielraum für Formularfelder/Multipart-Grenzen
        if length and length.isdigit() and int(length) > (MAX_UPLOAD_MB + 1) * 1024 * 1024:
            return JSONResponse({"detail": f"Datei zu groß. Maximum: {MAX_UPLOAD_MB} MB"}, status_code=413)
    return await call_next(request)

# Dokumentation als statische Dateien: /docs/* → docs/-Ordner im Projekt
# Achtung: Path("") == Path(".") ist „truthy“ und ein Verzeichnis – leere ENV daher vorher filtern,
# sonst wird das Arbeitsverzeichnis statt der Doku unter /docs eingehängt (404 auf alle Seiten).
_DOCS_CANDIDATES = [
    *([Path(os.environ["DOCS_DIR"])] if os.getenv("DOCS_DIR") else []),
    Path(__file__).parent.parent.parent / "docs",   # dev: Töltonaut/docs
    Path("/app/docs"),                               # Docker-Volume-Mount
]
_DOCS_DIR = next((p for p in _DOCS_CANDIDATES if (p / "index.html").is_file()), None)
if _DOCS_DIR:
    app.mount("/docs", StaticFiles(directory=str(_DOCS_DIR), html=True), name="docs")


@app.on_event("startup")
async def startup() -> None:
    if SECRET_KEY == _DEFAULT_SECRET:
        logger.warning("⚠ SECRET_KEY ist der Standard-Entwicklungswert – bitte in .env setzen!")
    await init_db()
    _migrate_add_training_columns()
    _migrate_add_frame_unique_constraint()
    _migrate_add_side_view_column()
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, _recover_completed_jobs)
    await loop.run_in_executor(None, _recover_unfinished_jobs)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "version": "0.1.0"}

app.include_router(jobs.router)
app.include_router(analysis.router)
app.include_router(auth.router)
app.include_router(annotations.router)
app.include_router(export.router)
app.include_router(training.router)
app.include_router(admin.router)
