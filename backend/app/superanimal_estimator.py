"""
ONNX-Pose-Estimator mit DeepLabCut SuperAnimal-Quadruped (39 KP) – v0.3-superanimal.

Warum: Horse-10 HRNet lieferte auf gerittenen Islandpferden (Testvideo Kappi, Dez 2026)
Huf-Konfidenzen von 0,05–0,5 und häufig falsche Positionen. SuperAnimal (40k+ Vierbeiner-
Bilder) trifft die Hufe dort mit Konfidenz ≈0,9; aus den Spuren ergeben sich plausible
Tölt-Werte (Fußfolge HL→VL→HR→VR, LAP 25–34 %, DF 0,30–0,51).

Wählbare Backbones (``POSE_MODELS``, alle aus demselben HF-Repo, gleiches 39-KP-Schema,
gleiche Lizenz; Auswahl über ai.pose_model / POSE_MODEL, siehe pose_factory):
  superanimal_quadruped_hrnet_w32  Standard. Heatmap-Kopf ohne Location-Refinement.
  superanimal_quadruped_hrnet_w48  Heatmap + Location-Refinement (DLC-Top-Down-Kopf).
  superanimal_quadruped_rtmpose_m  RTMPose, SimCC-Kopf (x/y-Verteilungen statt Heatmap).

Pipeline (repliziert DeepLabCut 3.0 Top-Down-Inferenz, für alle drei gleich):
  1. Box (x1,y1,x2,y2) → quadratischer Ausschnitt um die Box-Mitte, Seite = max(w, h)
     (DLC top_down_crop, crop_with_context=True, margin=0), außerhalb des Bildes 0-Padding
  2. Resize auf 256×256, BGR→RGB, ImageNet-Normalisierung
  3. Dekodierung je Kopf:
     - Heatmap (W32): 39 Heatmaps 64×64 (Stride 4): argmax + Sub-Pixel-Verfeinerung
       (Taylor-Entwicklung 2. Ordnung um das Maximum, DARK-ähnlich, ``refine_subpixel``)
       → x = (ix+dx)*4 + 2, Score = Maximum (0…1)
     - Heatmap + Locref (W48): wie DLC ``HeatmapPredictor``: x = ix*4 + 2 + locref_x*7,2801
       (das Modell wurde mit diesen Offsets trainiert – sie ersetzen die Taylor-Verfeinerung)
     - SimCC (RTMPose): je Keypoint eine x- und eine y-Verteilung über 512 Bins
       (simcc_split_ratio 2 → ½ px im 256er-Ausschnitt): argmax + Sub-Bin-Verfeinerung
       (``decode_simcc``), x = (bin+dx)/2. Score = Schärfe der Verteilung relativ zum
       Trainingsziel (0…1) – Begründung und Vergleich mit Heatmap-Scores in ``decode_simcc``.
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

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .base_pose_estimator import BasePoseEstimator
from .horse10_schema import FETLOCK_INDICES, HORSE10_KEYPOINTS

MODEL_DIR = Path("/app/models")


@dataclass(frozen=True)
class PoseModelSpec:
    """Ein wählbares SuperAnimal-Backbone. ``name`` landet in ``videos.pose_model``."""
    name: str
    head: str                       # "heatmap" | "simcc"
    locref_std: float | None = None  # nur Heatmap: Location-Refinement (DLC locref_std)
    simcc_split_ratio: float = 2.0   # nur SimCC: Bins je Pixel
    simcc_sigma: float = 5.66        # nur SimCC: σ der Gauß-Zielkurve (Bins)
    simcc_beta: float = 10.0         # nur SimCC: Softmax-Temperatur des KL-Verlusts im Training

    @property
    def filename(self) -> str:
        return f"{self.name}.onnx"

    @property
    def outputs(self) -> list[str]:
        if self.head == "simcc":
            return ["simcc_x", "simcc_y"]
        return ["heatmaps", "locref"] if self.locref_std else ["heatmaps"]


# Dekodier-Parameter aus den DLC-3.0.3-Configs (der Export schreibt sie zusätzlich in
# <modell>.meta.json; der Estimator prüft beides auf Gleichheit)
POSE_MODELS: dict[str, PoseModelSpec] = {s.name: s for s in (
    PoseModelSpec("superanimal_quadruped_hrnet_w32", "heatmap"),
    PoseModelSpec("superanimal_quadruped_hrnet_w48", "heatmap", locref_std=7.2801),
    PoseModelSpec("superanimal_quadruped_rtmpose_m", "simcc", simcc_split_ratio=2.0,
                  simcc_sigma=5.66, simcc_beta=10.0),
)}
DEFAULT_MODEL_NAME = "superanimal_quadruped_hrnet_w32"
_DEFAULT_MODEL = MODEL_DIR / POSE_MODELS[DEFAULT_MODEL_NAME].filename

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


# Maximaler Sub-Pixel-Versatz (Zellen). Das wahre Maximum liegt höchstens eine halbe Zelle
# neben dem argmax (bei Gleichstand genau ½); Spielraum bis 1 für Rauschen,
# größere Schätzwerte stammen aus flachen/verrauschten Spitzen.
_MAX_SUBPIXEL_SHIFT = 1.0


def refine_subpixel(heatmaps: np.ndarray, ix: np.ndarray, iy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sub-Pixel-Lage des Maximums je Heatmap (W4, DARK-ähnlich).

    Taylor-Entwicklung 2. Ordnung der log-Heatmap um das argmax: Gradient und Hesse-Matrix
    per zentraler Differenzen, Versatz = −H⁻¹·∇. Für eine Gauß-Spitze ist log(h) exakt
    quadratisch – der Versatz ist dann exakt. Randzellen, nicht negativ definite Hesse-
    Matrix (Sattel/Plateau) oder zu große Versätze → keine Verfeinerung (Ganzzahl-Lage).
    Rückgabe: (x, y) in Heatmap-Zellen (float).
    """
    k, h, w = heatmaps.shape
    x = ix.astype(np.float64)
    y = iy.astype(np.float64)
    eps = 1e-10
    for j in range(k):
        cx, cy = int(ix[j]), int(iy[j])
        if not (1 <= cx < w - 1 and 1 <= cy < h - 1):
            continue
        patch = np.log(np.maximum(heatmaps[j, cy - 1:cy + 2, cx - 1:cx + 2].astype(np.float64), eps))
        dx = 0.5 * (patch[1, 2] - patch[1, 0])
        dy = 0.5 * (patch[2, 1] - patch[0, 1])
        dxx = patch[1, 2] - 2 * patch[1, 1] + patch[1, 0]
        dyy = patch[2, 1] - 2 * patch[1, 1] + patch[0, 1]
        dxy = 0.25 * (patch[2, 2] - patch[2, 0] - patch[0, 2] + patch[0, 0])
        det = dxx * dyy - dxy * dxy
        if not (dxx < 0 and det > 1e-12):
            continue
        ox = -(dyy * dx - dxy * dy) / det
        oy = -(dxx * dy - dxy * dx) / det
        if abs(ox) > _MAX_SUBPIXEL_SHIFT or abs(oy) > _MAX_SUBPIXEL_SHIFT:
            continue
        x[j] += ox
        y[j] += oy
    return x, y


def decode(
    heatmaps: np.ndarray,
    params: tuple[int, int, float],
    locref: np.ndarray | None = None,
    locref_std: float | None = None,
) -> np.ndarray:
    """(39, 64, 64) Heatmaps → (39, 3) Frame-Koordinaten + Score.

    Ohne ``locref``: Sub-Pixel-Verfeinerung per Taylor-Entwicklung (``refine_subpixel``).
    Mit ``locref`` (2·39 Kanäle, je Keypoint dx, dy): wie DLC ``HeatmapPredictor`` –
    Offset an der argmax-Zelle × ``locref_std`` (in Ausschnitt-Pixeln)."""
    x0, y0, scale = params
    k, h, w = heatmaps.shape
    flat = heatmaps.reshape(k, -1)
    idx = flat.argmax(axis=1)
    iy, ix = np.divmod(idx, w)
    out = np.empty((k, 3), dtype=np.float32)
    if locref is not None:
        std = float(locref_std or 1.0)
        lr = locref.reshape(k, 2, h, w)
        dx = lr[np.arange(k), 0, iy, ix] * std
        dy = lr[np.arange(k), 1, iy, ix] * std
        cx = ix * STRIDE + STRIDE / 2 + dx
        cy = iy * STRIDE + STRIDE / 2 + dy
    else:
        fx, fy = refine_subpixel(heatmaps, ix, iy)
        cx = fx * STRIDE + STRIDE / 2
        cy = fy * STRIDE + STRIDE / 2
    out[:, 0] = x0 + cx / scale
    out[:, 1] = y0 + cy / scale
    out[:, 2] = np.clip(flat[np.arange(k), idx], 0.0, 1.0)
    return out


def refine_bins(dist: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Sub-Bin-Lage des Maximums je 1-D-Verteilung (K, N) um das argmax ``idx``.

    Parabel durch die drei Bins um das Maximum, bei positiven Werten im Log-Raum (für eine
    Gauß-Spitze exakt, analog ``refine_subpixel``). Randbins, flache/nicht konkave Spitzen
    → keine Verfeinerung. Versatz höchstens ±½ Bin (das wahre Maximum einer unimodalen
    Spitze liegt nie weiter vom argmax entfernt).
    """
    k, n = dist.shape
    pos = idx.astype(np.float64)
    for j in range(k):
        i = int(idx[j])
        if not 1 <= i < n - 1:
            continue
        a, b, c = (float(v) for v in dist[j, i - 1:i + 2])
        if min(a, b, c) > 0:
            a, b, c = np.log(a), np.log(b), np.log(c)
        denom = a - 2 * b + c
        if denom >= -1e-12:
            continue
        off = 0.5 * (a - c) / denom
        pos[j] += float(np.clip(off, -0.5, 0.5))
    return pos


def _softmax_peak(logits: np.ndarray, beta: float) -> np.ndarray:
    z = logits.astype(np.float64) * beta
    z -= z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e.max(axis=-1) / e.sum(axis=-1)


def simcc_ideal_peak(n_bins: int, sigma: float, beta: float) -> float:
    """Softmax-Spitze (Temperatur ``beta``) der Trainings-Zielkurve: Gauß mit Spitze 1, σ in Bins."""
    x = np.arange(n_bins, dtype=np.float64)
    g = np.exp(-((x - n_bins // 2) ** 2) / (2 * sigma ** 2))
    return float(_softmax_peak(g[None], beta)[0])


def decode_simcc(
    simcc_x: np.ndarray,
    simcc_y: np.ndarray,
    params: tuple[int, int, float],
    split_ratio: float = 2.0,
    sigma: float = 5.66,
    beta: float = 10.0,
) -> np.ndarray:
    """(39, Nx), (39, Ny) SimCC-Logits (RTMPose) → (39, 3) Frame-Koordinaten + Score.

    Lage: argmax + ``refine_bins``; Bin b ↔ b / split_ratio Ausschnitt-Pixel (DLC
    SimCCGenerator setzt das Ziel auf round(x · split_ratio), kein Halb-Bin-Versatz).

    Score (Wahl dokumentiert in docs/developer.html): Trainiert wurde mit KL-Verlust zwischen
    softmax(β·Logits) und softmax(β·Gauß) (β = 10, σ = 5,66 Bins, Gauß mit Spitze 1). Der
    Score ist die Softmax-Spitze bei dieser Trainingstemperatur, geteilt durch die Spitze der
    idealen Zielkurve, min über x und y: 1 = so scharf wie das Trainingsziel, ≈ 0 = flach
    (Punkt nicht gefunden). Verworfen:
      - rohe Logit-Spitze (mmpose): der KL-Verlust legt die Logits nur bis auf eine Konstante
        fest; auf Kappi lag sie bei 55 % der Punkte über 1 (geclippt → keine Abstufung)
      - DLC-Score (Softmax nach Skalierung mit σ·decode_beta ≈ 850): fast immer ≈ 1
    Die gewählte Größe ordnet am besten (Kappi, 30 Frames × 39 KP: Rangkorrelation mit dem
    W32-Score 0,67, mit der Übereinstimmung RTMPose↔W32 0,61; rohe Spitze 0,57/0,51), liegt
    aber im Niveau tiefer als die Heatmap-Maxima (Median 0,43 statt 0,71 bei W32).
    """
    x0, y0, scale = params
    k = simcc_x.shape[0]
    ix = simcc_x.argmax(axis=1)
    iy = simcc_y.argmax(axis=1)
    fx = refine_bins(simcc_x, ix) / split_ratio
    fy = refine_bins(simcc_y, iy) / split_ratio
    px = _softmax_peak(simcc_x, beta) / simcc_ideal_peak(simcc_x.shape[1], sigma, beta)
    py = _softmax_peak(simcc_y, beta) / simcc_ideal_peak(simcc_y.shape[1], sigma, beta)
    out = np.empty((k, 3), dtype=np.float32)
    out[:, 0] = x0 + fx / scale
    out[:, 1] = y0 + fy / scale
    out[:, 2] = np.clip(np.minimum(px, py), 0.0, 1.0)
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


# Name des Standardmodells für videos.pose_model (Herkunft der gespeicherten Keypoints, W5);
# die Instanz trägt den Namen des tatsächlich geladenen Modells (``self.MODEL_NAME``).
MODEL_NAME = DEFAULT_MODEL_NAME


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


class SuperAnimalPoseEstimator(BasePoseEstimator):
    NUM_KEYPOINTS = len(HORSE10_KEYPOINTS)
    KEYPOINT_NAMES = HORSE10_KEYPOINTS
    # Horse-10-Indizes – ohne diese Angabe las der GaitDetector den Widerrist als Huf
    # (Live-Gangart „Trab“ bei Tölt, R5.1).
    FETLOCK_INDICES = FETLOCK_INDICES
    MODEL_NAME = MODEL_NAME

    def __init__(
        self,
        model_path: str | Path = _DEFAULT_MODEL,
        num_threads: int = 0,
        spec: PoseModelSpec | None = None,
    ) -> None:
        import onnxruntime as ort

        path = Path(model_path)
        if spec is None:
            spec = POSE_MODELS.get(path.stem, POSE_MODELS[DEFAULT_MODEL_NAME])
        if not path.exists():
            raise FileNotFoundError(f"SuperAnimal-ONNX nicht gefunden: {path}")
        names_file = path.with_suffix(".names.json")
        if names_file.exists():
            names = json.loads(names_file.read_text())
            if names != SUPERANIMAL_KEYPOINTS:
                raise ValueError("Keypoint-Reihenfolge des ONNX-Modells passt nicht zum Mapping")
        meta_file = path.with_suffix(".meta.json")
        if meta_file.exists():
            _check_meta(json.loads(meta_file.read_text()), spec)
        opts = ort.SessionOptions()
        if num_threads:
            opts.intra_op_num_threads = num_threads
        self._session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        outputs = [o.name for o in self._session.get_outputs()]
        if outputs != spec.outputs:
            raise ValueError(f"ONNX-Ausgaben {outputs} passen nicht zu {spec.name} ({spec.outputs})")
        self.spec = spec
        self.MODEL_NAME = spec.name
        # Einmal beim Laden: Prüfsumme der Gewichte je Analyse speichern (W5)
        self.model_sha256: str = file_sha256(path)

    def estimate_raw(self, frame: np.ndarray, bbox) -> np.ndarray:
        """Alle 39 SuperAnimal-Punkte (x, y, score) in Frame-Koordinaten."""
        inp, params = preprocess(frame, bbox)
        out = self._session.run(None, {self._input_name: inp})
        spec = self.spec
        if spec.head == "simcc":
            return decode_simcc(out[0][0], out[1][0], params, spec.simcc_split_ratio,
                                spec.simcc_sigma, spec.simcc_beta)
        if spec.locref_std:
            return decode(out[0][0], params, locref=out[1][0], locref_std=spec.locref_std)
        return decode(out[0][0], params)

    def estimate(self, frame, bbox, facing_left: bool = True):
        return to_horse10(self.estimate_raw(frame, bbox))

    def keypoint_names(self) -> list[str]:
        return self.KEYPOINT_NAMES


def _check_meta(meta: dict, spec: PoseModelSpec) -> None:
    """Export-Metadaten (aus der DLC-Config) müssen zur Registry passen – sonst würde z. B.
    eine SimCC-Ausgabe als Heatmap gelesen."""
    problems = []
    if meta.get("head") != spec.head:
        problems.append(f"Kopf {meta.get('head')} ≠ {spec.head}")
    if meta.get("input_size", INPUT_SIZE) != INPUT_SIZE:
        problems.append(f"Eingabe {meta.get('input_size')} ≠ {INPUT_SIZE}")
    if spec.head == "heatmap" and (meta.get("locref_std") or None) != spec.locref_std:
        problems.append(f"locref_std {meta.get('locref_std')} ≠ {spec.locref_std}")
    if spec.head == "simcc":
        if meta.get("simcc_split_ratio") != spec.simcc_split_ratio:
            problems.append(f"simcc_split_ratio {meta.get('simcc_split_ratio')} ≠ {spec.simcc_split_ratio}")
        sig = meta.get("sigma")
        if sig is not None and any(abs(float(v) - spec.simcc_sigma) > 1e-6 for v in (sig if isinstance(sig, list) else [sig])):
            problems.append(f"sigma {sig} ≠ {spec.simcc_sigma}")
        if meta.get("kl_beta") is not None and abs(float(meta["kl_beta"]) - spec.simcc_beta) > 1e-6:
            problems.append(f"kl_beta {meta.get('kl_beta')} ≠ {spec.simcc_beta}")
    if problems:
        raise ValueError(f"Metadaten passen nicht zu {spec.name}: " + "; ".join(problems))
