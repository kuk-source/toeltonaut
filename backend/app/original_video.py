"""Originalvideo eines fertigen Jobs (Huf-Validierung auf dem Analyse-Raster, Review W3).

Das Ausgabevideo enthält nur jedes ``output_stride``-te Quellbild (bei 60 fps → 30 Hz),
analysiert wird aber jedes ``analysis_stride``-te (bei Kappi 60 Hz). Ist
``videos.keep_original`` gesetzt und liegt das Original noch vor, liefert der
Frame-Endpunkt Bilder für **jede** analysierte frame_nr aus dem Original.

frame_nr = Index des Quellbilds beim sequentiellen Lesen (wie im video_processor).
Hier wird per ``CAP_PROP_POS_FRAMES`` gesprungen und danach vorwärts gelesen;
``check_alignment`` prüft beim Anhängen, dass Sprung und sequentielles Lesen dasselbe
Bild liefern (Vergleich mit dem Ausgabevideo).
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .config import MAX_OUTPUT_WIDTH
from .core import _output_stride
from .db_models import Video

# Bis zu so vielen Bildern wird vorwärts gelesen statt neu gesprungen (Annotation = +1-Schritte)
_FORWARD_MAX = 90

_lock = threading.Lock()
_cache: dict = {"key": None, "cap": None, "next": 0}


async def original_path(db: AsyncSession, job_id: str) -> Optional[str]:
    """Pfad des aufbewahrten Originals – nur mit ``keep_original`` und vorhandener Datei."""
    video = (await db.execute(select(Video).where(Video.job_id == job_id))).scalar_one_or_none()
    if not isinstance(video, Video) or video.keep_original is not True:
        return None
    path = video.input_path
    return path if path and Path(path).is_file() else None


async def image_stride(db: AsyncSession, job_id: str) -> int:
    """Raster der Frames, für die es ein Bild gibt: mit Original jedes gespeicherte
    (analysierte) Bild, sonst nur die im Ausgabevideo."""
    if await original_path(db, job_id):
        return 1
    return await _output_stride(db, job_id)


def _reset() -> None:
    if _cache["cap"] is not None:
        try:
            _cache["cap"].release()
        except Exception:
            pass
    _cache.update(key=None, cap=None, next=0)


def read_frame(path: str, frame_nr: int) -> Optional[np.ndarray]:
    """Quellbild ``frame_nr`` (BGR, auf MAX_OUTPUT_WIDTH verkleinert wie die Analyse) oder None."""
    import cv2  # type: ignore
    if frame_nr < 0:
        return None
    try:
        key = (path, Path(path).stat().st_mtime_ns)
    except OSError:
        return None
    with _lock:
        if _cache["key"] != key or _cache["cap"] is None:
            _reset()
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                return None
            _cache.update(key=key, cap=cap, next=0)
        cap = _cache["cap"]
        if not 0 <= frame_nr - _cache["next"] <= _FORWARD_MAX:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_nr)
            _cache["next"] = frame_nr
        while _cache["next"] < frame_nr:
            if not cap.grab():
                _reset()
                return None
            _cache["next"] += 1
        ok, frame = cap.read()
        if not ok or frame is None:
            _reset()
            return None
        _cache["next"] = frame_nr + 1
    h, w = frame.shape[:2]
    if w > MAX_OUTPUT_WIDTH:
        scale = MAX_OUTPUT_WIDTH / w
        frame = cv2.resize(frame, (MAX_OUTPUT_WIDTH, int(h * scale) & ~1), interpolation=cv2.INTER_AREA)
    return frame


def frame_jpeg(path: str, frame_nr: int) -> Optional[bytes]:
    import cv2  # type: ignore
    frame = read_frame(path, frame_nr)
    if frame is None:
        return None
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else None


def _thumb(frame: np.ndarray) -> np.ndarray:
    import cv2  # type: ignore
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)


def check_alignment(original: str, output: str, output_stride: int, frame_nrs: list[int],
                    max_shift: int = 2) -> list[int]:
    """Für jede frame_nr (Ausgabe-Raster): Verschiebung des Originals, bei der das Bild am
    besten zum Ausgabevideo passt (0 = deckungsgleich). Leere Liste, wenn nicht prüfbar."""
    import cv2  # type: ignore
    if not output or not Path(output).is_file():
        return []
    shifts: list[int] = []
    cap = cv2.VideoCapture(output)
    try:
        if not cap.isOpened():
            return []
        for f in frame_nrs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, round(f / output_stride))
            ok, out = cap.read()
            if not ok or out is None:
                continue
            ref = _thumb(out)
            diffs = {}
            for d in range(-max_shift, max_shift + 1):
                img = read_frame(original, f + d)
                if img is not None:
                    diffs[d] = float(np.mean(np.abs(_thumb(img) - ref)))
            if diffs:
                shifts.append(min(diffs, key=lambda d: (diffs[d], abs(d))))
    finally:
        cap.release()
    return shifts
