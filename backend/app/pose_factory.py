"""Pose-Estimator laden: ausschließlich SuperAnimal-Quadruped (ONNX).

Kein stiller Fallback (Review W5): Früher fiel die Fabrik bei einem Ladefehler auf
Horse-10, MMPose oder proportionale Fake-Keypoints zurück – die UI zeigte dann eine Note
aus unbrauchbaren Daten. Jetzt gilt: Modell nicht ladbar → PoseModelUnavailable, der
Analyse-Job endet mit dieser Meldung als Fehler.
"""
from __future__ import annotations

import logging
import threading

from .ai_config import get_ai_config
from .base_pose_estimator import BasePoseEstimator

logger = logging.getLogger(__name__)

_estimator: BasePoseEstimator | None = None
_lock = threading.Lock()


class PoseModelUnavailable(RuntimeError):
    """Das konfigurierte Pose-Modell lässt sich nicht laden."""


def get_pose_estimator() -> BasePoseEstimator:
    global _estimator
    with _lock:
        if _estimator is not None:
            return _estimator
        path = get_ai_config().pose_model
        if not path:
            raise PoseModelUnavailable("Kein Pose-Modell konfiguriert (config.yaml: ai.pose_model).")
        try:
            from .superanimal_estimator import SuperAnimalPoseEstimator

            est = SuperAnimalPoseEstimator(model_path=path)
        except Exception as exc:
            raise PoseModelUnavailable(
                f"Pose-Modell SuperAnimal nicht ladbar ({path}): {exc}"
            ) from exc
        logger.info("SuperAnimal-Quadruped geladen: %s (sha256 %s)", path, est.model_sha256[:12])
        _estimator = est
        return est
