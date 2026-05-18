"""Reiter-Maskierung via YOLOv8n-seg vor Pose-Estimation.

Erkennt den Reiter im Pferd-Crop per Personen-Segmentierung und füllt
die Reiter-Pixel mit der Hintergrundfarbe, bevor Horse-10 läuft.
So sieht das Modell keinen Reiter und lokalisiert Schulter/Widerrist korrekt.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_RIDER_SEG_MODEL = "yolov8n-seg.pt"
_PERSON_CLASS_ID = 0          # COCO class 0 = Person
_RIDER_CONF = 0.40
_MAX_MASK_RATIO = 0.60        # Maske > 60 % der Bbox → Fehlklassifikation, verwerfen


class RiderMasker:
    """Maskiert den Reiter im Pferd-Crop vor der Pose-Estimation."""

    def __init__(self) -> None:
        from ultralytics import YOLO  # bereits als Abhängigkeit vorhanden
        self._model = YOLO(_RIDER_SEG_MODEL)
        logger.info("RiderMasker geladen: %s", _RIDER_SEG_MODEL)

    def mask_frame(
        self,
        frame: np.ndarray,
        horse_bbox: tuple[int, int, int, int],
    ) -> np.ndarray:
        """Gibt einen Frame zurück, bei dem der Reiter neutral gefüllt ist.

        Fallback: original Frame wenn
          - kein Reiter gefunden, oder
          - Maske > 60 % der Bbox (Fehlklassifikation), oder
          - ein Fehler auftritt.
        """
        x1, y1, x2, y2 = horse_bbox
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return frame

        try:
            results = self._model.predict(
                source=crop,
                classes=[_PERSON_CLASS_ID],
                conf=_RIDER_CONF,
                verbose=False,
                device="cpu",
            )
        except Exception:
            logger.exception("RiderMasker.predict fehlgeschlagen – Fallback auf Original-Frame")
            return frame

        if not results or results[0].masks is None:
            return frame

        h_crop, w_crop = crop.shape[:2]
        combined = np.zeros((h_crop, w_crop), dtype=np.uint8)
        try:
            for mask_tensor in results[0].masks.data:
                m = (mask_tensor.cpu().numpy() * 255).astype(np.uint8)
                m = cv2.resize(m, (w_crop, h_crop))
                combined = cv2.bitwise_or(combined, m)
        except Exception:
            logger.exception("RiderMasker Masken-Verarbeitung fehlgeschlagen – Fallback")
            return frame

        # Sicherheitscheck: Maske zu groß → wahrscheinlich Pferd fälschlicherweise erkannt
        if np.mean(combined > 127) > _MAX_MASK_RATIO:
            logger.debug("RiderMasker: Maske > %.0f %% der Bbox – verworfen", _MAX_MASK_RATIO * 100)
            return frame

        # Füllfarbe: Median der Randpixel des Crops
        border = np.concatenate([
            crop[0, :].reshape(-1, 3),
            crop[-1, :].reshape(-1, 3),
            crop[:, 0].reshape(-1, 3),
            crop[:, -1].reshape(-1, 3),
        ])
        fill = np.median(border, axis=0).astype(np.uint8)

        result = frame.copy()
        mask_full = np.zeros(frame.shape[:2], dtype=np.uint8)
        mask_full[y1:y2, x1:x2] = combined
        result[mask_full > 127] = fill
        return result
