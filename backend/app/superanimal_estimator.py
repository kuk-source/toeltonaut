"""
ONNX-Pose-Estimator mit DeepLabCut SuperAnimal-Quadruped (HRNet-W32, 39 KP) – v0.3-superanimal.

Warum: Horse-10 HRNet lieferte auf gerittenen Islandpferden (Testvideo Kappi, Dez 2026)
Huf-Konfidenzen von 0,05–0,5 und häufig falsche Positionen. SuperAnimal (40k+ Vierbeiner-
Bilder) trifft die Hufe dort mit Konfidenz ≈0,9; aus den Spuren ergeben sich plausible
Tölt-Werte (Fußfolge HL→VL→HR→VR, LAP 25–34 %, DF 0,30–0,51).

Pipeline (repliziert DeepLabCut 3.0 Top-Down-Inferenz, verifiziert gegen DLC-Ausgabe):
  1. Box (x1,y1,x2,y2) → quadratischer Ausschnitt um die Box-Mitte, Seite = max(w, h)
     (DLC top_down_crop, crop_with_context=True, margin=0), außerhalb des Bildes 0-Padding
  2. Resize auf 256×256, BGR→RGB, ImageNet-Normalisierung
  3. 39 Heatmaps 64×64 (Stride 4): argmax → x = ix*4 + 2, Score = Maximum (0…1)
  4. Rückprojektion in Frame-Koordinaten

Kein Spiegeln nach Blickrichtung: SuperAnimal unterscheidet linkes/rechtes Bein anatomisch.
`facing_left` wird ignoriert (die frühere Blickrichtungs-Erkennung lag beim Testvideo in
68 % der Frames falsch und vertauschte damit links/rechts).

Ausgabe im Horse-10-Schema (22 KP), damit Scorer, Takt-Timeline und Annotationstool
unverändert bleiben. SuperAnimal hat keinen separaten Fesselgelenk-Punkt: der Huf-Punkt
(`*_paw`) wird für Fetlock UND Foot verwendet. Punkte ohne Entsprechung → Konfidenz 0.

Modell-Export (Docker-Build-Stufe `superanimal-export`): models/export_onnx_superanimal.py
Lizenz: DeepLabCut LGPL-3.0; SuperAnimal-Gewichte siehe docs/developer.html (nicht-kommerziell).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .base_pose_estimator import BasePoseEstimator
from .onnx_pose_estimator import HORSE10_KEYPOINTS, OnnxPoseEstimator

_DEFAULT_MODEL = Path("/app/models/superanimal_quadruped_hrnet_w32.onnx")

INPUT_SIZE = 256
STRIDE = 4

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Reihenfolge der 39 Ausgabekanäle (DLC superanimal_quadruped Metadaten).
SUPERANIMAL_KEYPOINTS: list[str] = [
    "nose", "upper_jaw", "lower_jaw", "mouth_end_right", "mouth_end_left",
    "right_eye", "right_earbase", "right_earend", "right_antler_base", "right_antler_end",
    "left_eye", "left_earbase", "left_earend", "left_antler_base", "left_antler_end",
    "neck_base", "neck_end", "throat_base", "throat_end",
    "back_base", "back_end", "back_middle", "tail_base", "tail_end",
    "front_left_thai", "front_left_knee", "front_left_paw",
    "front_right_thai", "front_right_knee", "front_right_paw",
    "back_left_paw", "back_left_thai", "back_right_thai",
    "back_left_knee", "back_right_knee", "back_right_paw",
    "belly_bottom", "body_middle_right", "body_middle_left",
]

# Horse-10-Name → SuperAnimal-Quelle(n). Bei mehreren Quellen gewinnt die sicherere.
# Anatomische Näherungen: SuperAnimal "knee" am Vorderbein = Karpus, am Hinterbein =
# Sprunggelenk; "thai" (thigh) vorne ≈ Ellbogen, hinten ≈ Kniegelenk (Stifle).
HORSE10_FROM_SUPERANIMAL: dict[str, tuple[str, ...]] = {
    "Nose": ("nose",),
    "Eye": ("left_eye", "right_eye"),
    "Nearknee": ("front_left_knee",),
    "Nearfrontfetlock": ("front_left_paw",),
    "Nearfrontfoot": ("front_left_paw",),
    "Offknee": ("front_right_knee",),
    "Offfrontfetlock": ("front_right_paw",),
    "Offfrontfoot": ("front_right_paw",),
    "Shoulder": ("neck_base",),
    "Midshoulder": (),
    "Elbow": ("front_left_thai", "front_right_thai"),
    "Girth": ("belly_bottom",),
    "Wither": ("back_base",),
    "Nearhindhock": ("back_left_knee",),
    "Nearhindfetlock": ("back_left_paw",),
    "Nearhindfoot": ("back_left_paw",),
    "Hip": ("back_end",),
    "Stifle": ("back_left_thai", "back_right_thai"),
    "Offhindhock": ("back_right_knee",),
    "Offhindfetlock": ("back_right_paw",),
    "Offhindfoot": ("back_right_paw",),
    "Ischium": ("tail_base",),
}

_SA_INDEX = {n: i for i, n in enumerate(SUPERANIMAL_KEYPOINTS)}
_MAPPING: list[tuple[int, ...]] = [
    tuple(_SA_INDEX[s] for s in HORSE10_FROM_SUPERANIMAL[name]) for name in HORSE10_KEYPOINTS
]


def crop_params(bbox: tuple[float, float, float, float]) -> tuple[int, int, float]:
    """(x0, y0, scale) des quadratischen Ausschnitts wie DLC top_down_crop (256×256, margin 0)."""
    x1, y1, x2, y2 = bbox
    w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx, cy = x1 + w / 2, y1 + h / 2
    side = max(w, h)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x_end = int(round(cx + side / 2))
    return x0, y0, INPUT_SIZE / max(1, x_end - x0)


def crop_canvas(frame: np.ndarray, x0: int, y0: int, side: int) -> np.ndarray:
    """Quadratischer Ausschnitt ab (x0, y0); Bereiche außerhalb des Bildes = 0."""
    H, W = frame.shape[:2]
    canvas = np.zeros((side, side) + frame.shape[2:], dtype=frame.dtype)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(W, x0 + side), min(H, y0 + side)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame[sy0:sy1, sx0:sx1]
    return canvas


def preprocess(frame_bgr: np.ndarray, bbox) -> tuple[np.ndarray, tuple[int, int, float]]:
    x0, y0, scale = crop_params(bbox)
    canvas = crop_canvas(frame_bgr, x0, y0, int(round(INPUT_SIZE / scale)))
    crop = cv2.resize(canvas, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = ((rgb - _MEAN) / _STD).transpose(2, 0, 1)[None]
    return np.ascontiguousarray(inp, dtype=np.float32), (x0, y0, scale)


def decode(heatmaps: np.ndarray, params: tuple[int, int, float]) -> np.ndarray:
    """(39, 64, 64) Heatmaps → (39, 3) Frame-Koordinaten + Score."""
    x0, y0, scale = params
    k, h, w = heatmaps.shape
    flat = heatmaps.reshape(k, -1)
    idx = flat.argmax(axis=1)
    iy, ix = np.divmod(idx, w)
    out = np.empty((k, 3), dtype=np.float32)
    out[:, 0] = x0 + (ix * STRIDE + STRIDE / 2) / scale
    out[:, 1] = y0 + (iy * STRIDE + STRIDE / 2) / scale
    out[:, 2] = np.clip(flat[np.arange(k), idx], 0.0, 1.0)
    return out


def to_horse10(sa: np.ndarray) -> list[tuple[int, int, float]]:
    result: list[tuple[int, int, float]] = []
    for sources in _MAPPING:
        if not sources:
            result.append((0, 0, 0.0))
            continue
        best = max(sources, key=lambda i: sa[i, 2])
        x, y, c = sa[best]
        result.append((int(round(float(x))), int(round(float(y))), float(c)))
    return result


class SuperAnimalPoseEstimator(BasePoseEstimator):
    NUM_KEYPOINTS = len(HORSE10_KEYPOINTS)
    KEYPOINT_NAMES = HORSE10_KEYPOINTS
    # Gleiche Indizes wie Horse-10 – ohne diese Angabe fiel der GaitDetector auf das
    # v0.1-Schema zurück (Widerrist als Huf vorne links → Live-Gangart „Trab“ bei Tölt).
    FETLOCK_INDICES = OnnxPoseEstimator.FETLOCK_INDICES

    def __init__(self, model_path: str | Path = _DEFAULT_MODEL, num_threads: int = 0) -> None:
        import onnxruntime as ort

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"SuperAnimal-ONNX nicht gefunden: {path}")
        names_file = path.with_suffix(".names.json")
        if names_file.exists():
            names = json.loads(names_file.read_text())
            if names != SUPERANIMAL_KEYPOINTS:
                raise ValueError("Keypoint-Reihenfolge des ONNX-Modells passt nicht zum Mapping")
        opts = ort.SessionOptions()
        if num_threads:
            opts.intra_op_num_threads = num_threads
        self._session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name

    def estimate_raw(self, frame: np.ndarray, bbox) -> np.ndarray:
        """Alle 39 SuperAnimal-Punkte (x, y, score) in Frame-Koordinaten."""
        inp, params = preprocess(frame, bbox)
        heat = self._session.run(None, {self._input_name: inp})[0][0]
        return decode(heat, params)

    def estimate(self, frame, bbox, facing_left: bool = True):
        return to_horse10(self.estimate_raw(frame, bbox))

    def keypoint_names(self) -> list[str]:
        return self.KEYPOINT_NAMES
