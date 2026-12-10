"""Pose-Estimator laden: SuperAnimal-Quadruped (ONNX), Backbone wählbar.

Kein stiller Fallback (Review W5): Früher fiel die Fabrik bei einem Ladefehler auf
Horse-10, MMPose oder proportionale Fake-Keypoints zurück – die UI zeigte dann eine Note
aus unbrauchbaren Daten. Jetzt gilt: Modell nicht ladbar → PoseModelUnavailable, der
Analyse-Job endet mit dieser Meldung als Fehler. Das gilt auch für ein gewähltes, aber
fehlendes Backbone – es wird nie stillschweigend das Standardmodell genommen.

Auswahl (``resolve_pose_model``): Env ``POSE_MODEL`` > config.yaml ``ai.pose_model`` >
Standard ``superanimal_quadruped_hrnet_w32``. Erlaubt sind die Namen aus
``superanimal_estimator.POSE_MODELS`` (= Wert in ``videos.pose_model``), Kurzformen ohne
Präfix (``hrnet_w48``, ``superanimal_rtmpose_m``) und – wie bis Dez 2026 – ein Pfad zu einer
.onnx-Datei, deren Dateiname ein bekannter Modellname ist.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

from .ai_config import get_ai_config
from .base_pose_estimator import BasePoseEstimator

logger = logging.getLogger(__name__)

# Geladene Estimatoren je Modellname (jeder nur einmal geladen und gehasht)
_estimators: dict[str, BasePoseEstimator] = {}
# Rückwärtskompatibel: zuletzt geladener Standard-Estimator (Tests setzen ihn auf None)
_estimator: BasePoseEstimator | None = None
_lock = threading.Lock()

_PREFIXES = ("superanimal_quadruped_", "superanimal_")


class PoseModelUnavailable(RuntimeError):
    """Das konfigurierte Pose-Modell lässt sich nicht laden."""


def resolve_pose_model(value: str | None, model_dir: str | Path | None = None):
    """Modellangabe → (PoseModelSpec, Pfad der .onnx). Unbekannt → PoseModelUnavailable."""
    from .superanimal_estimator import POSE_MODELS

    raw = (value or "").strip()
    if not raw:
        raise PoseModelUnavailable("Kein Pose-Modell konfiguriert (config.yaml: ai.pose_model).")
    allowed = ", ".join(POSE_MODELS)
    if raw.endswith(".onnx") or "/" in raw:
        path = Path(raw)
        spec = POSE_MODELS.get(path.stem)
        if spec is None:
            raise PoseModelUnavailable(
                f"Unbekanntes Pose-Modell {path.name!r} – der Dateiname muss einer von {allowed} sein.")
        return spec, path
    name = raw.lower()
    for prefix in _PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    spec = POSE_MODELS.get(f"superanimal_quadruped_{name}")
    if spec is None:
        raise PoseModelUnavailable(f"Unbekanntes Pose-Modell {raw!r} – erlaubt: {allowed}.")
    base = Path(model_dir) if model_dir else Path(getattr(get_ai_config(), "pose_model_dir", "") or "/app/models")
    return spec, base / spec.filename


def configured_pose_model_name() -> str | None:
    """Name des konfigurierten Modells (ohne es zu laden); None, wenn die Angabe ungültig ist."""
    try:
        return resolve_pose_model(get_ai_config().pose_model)[0].name
    except PoseModelUnavailable:
        return None


def get_pose_estimator(model: str | None = None) -> BasePoseEstimator:
    """Estimator für ``model`` (Name/Pfad wie in ``resolve_pose_model``) oder das konfigurierte
    Modell. Jeder Estimator wird einmal geladen und gehasht."""
    global _estimator
    with _lock:
        if model is None and _estimator is not None:
            return _estimator
        spec, path = resolve_pose_model(model if model is not None else get_ai_config().pose_model)
        key = f"{spec.name}:{path}"
        est = _estimators.get(key)
        if est is None:
            if not path.exists():
                raise PoseModelUnavailable(
                    f"Pose-Modell {spec.name} nicht vorhanden ({path}). Im Image sind die drei "
                    "SuperAnimal-Backbones enthalten – Pfad/ai.pose_model_dir prüfen.")
            try:
                from .superanimal_estimator import SuperAnimalPoseEstimator

                est = SuperAnimalPoseEstimator(model_path=path, spec=spec)
            except Exception as exc:
                raise PoseModelUnavailable(
                    f"Pose-Modell SuperAnimal nicht ladbar ({spec.name}, {path}): {exc}"
                ) from exc
            logger.info("SuperAnimal-Quadruped geladen: %s (%s, sha256 %s)",
                        spec.name, path, est.model_sha256[:12])
            _estimators[key] = est
        if model is None:
            _estimator = est
        return est
