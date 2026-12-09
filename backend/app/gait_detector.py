"""
Regelbasierte Gangart-Erkennung aus Fesselgelenk-Positionen, Bbox-Bewegung und Gelenk-Winkeln.

Korrekte biomechanische Metriken:
  LAP  = Lateral Advanced Placement: zeitlicher Versatz LH→LF / T_stride (%)
  DF   = Duty Factor: Standphasenanteil pro Schrittzyklus (%)

Ground-Truth-Matrix (Hildebrand-Diagramm):
  Schritt : LAP ~25%, DF 60–70%, keine Schwebephase
  Trab    : LAP ~50%, DF 30–55%, Schwebephase
  Galopp  : LAP N/A,  DF 20–30% (Vorhand-DF > Hinterhand-DF → asymmetrisch), Schwebephase
  Tölt    : LAP ~25%, DF 30–55%, keine Schwebephase (LAP<22%→passig, >28%→trabig)
  Rennpass: LAP ~0%,  DF <30%,   Schwebephase

WICHTIG: Videos sind immer 2D-Seitenansichten mit Reiter.
- Das Reiterbein verdeckt oft das Vorderbein des Pferds im Tölt (angehobenes Bein)
- MMPose halluziniert dann das Fesselgelenk auf Bodenebene → Kinematic Consistency Check
- Der Reiter verändert die Bewegungsdynamik (zusätzliches Gewicht auf dem Pferderücken)
- Keine 3D-Infos verfügbar → Facing-Erkennung ist kritisch für Near/Off-Zuordnung
"""
from collections import deque
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .timeseries import LEGS, build_hoof_series, is_plausible, lap_of, strides


def _angle(p1: tuple, vertex: tuple, p2: tuple) -> float:
    """2D-Gelenkwinkel am vertex zwischen p1-vertex und vertex-p2 (Grad, 0–180).
    Akzeptiert (x,y) und (x,y,conf) – nur erste zwei Elemente werden genutzt."""
    v1 = np.array(p1[:2], dtype=float) - np.array(vertex[:2], dtype=float)
    v2 = np.array(p2[:2], dtype=float) - np.array(vertex[:2], dtype=float)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))))


def _find_peaks(arr: np.ndarray, min_prominence: float = 0.02) -> list[int]:
    """Lokale Maxima via Savitzky-Golay-Glättung + scipy find_peaks mit Prominenz-Filter."""
    from scipy.signal import find_peaks as _scipy_peaks, savgol_filter as _savgol
    if len(arr) < 7:
        return []
    win = min(7, len(arr) if len(arr) % 2 == 1 else len(arr) - 1)
    if win < 3:
        return []
    smooth = _savgol(arr, window_length=win, polyorder=min(3, win - 1))
    peaks, _ = _scipy_peaks(smooth, prominence=min_prominence, distance=3)
    return peaks.tolist()


def _find_foot_on_events(
    y_rel_seq: np.ndarray,
    ground_y: float,
    threshold: float = 0.05,
    min_stance_frames: int = 3,
    conf_weights: np.ndarray | None = None,
) -> list[int]:
    """Erkennt Foot-On-Ereignisse basierend auf Bodenlinie.

    Ein Foot-On tritt auf wenn y_rel >= ground_y - threshold (Huf nahe am Boden).
    Foot-Off: erste Frame nach einem Foot-On wo y_rel < ground_y - threshold.
    Rückgabe: Frame-Indizes der Foot-On-Ereignisse (erster Frame jeder Standphase).

    min_stance_frames verhindert Rausch-Ereignisse: eine Standphase muss mindestens
    so viele aufeinanderfolgende Frames enthalten.

    conf_weights: Wenn gegeben, müssen NUR Frames mit conf >= threshold als Stance zählen.
                  Niedrig-konfidente Frames (z.B. durch Reiterbein verdeckt) werden ignoriert.
    """
    if len(y_rel_seq) == 0 or ground_y < 0.1:
        return []

    on_threshold = ground_y - threshold
    events: list[int] = []
    in_stance = False
    stance_start = 0
    stance_len = 0

    for idx, y in enumerate(y_rel_seq):
        # Konfidenz-Check: Bei niedriger Konfidenz (Reiter-Okklusion) Frame ignorieren
        if conf_weights is not None and idx < len(conf_weights) and conf_weights[idx] < 0.3:
            if in_stance:
                # Stance beenden wenn wir durch Okklusion gehen
                if stance_len >= min_stance_frames:
                    events.append(stance_start)
                in_stance = False
                stance_len = 0
            continue
        if y >= on_threshold:
            if not in_stance:
                in_stance = True
                stance_start = idx
                stance_len = 1
            else:
                stance_len += 1
        else:
            if in_stance:
                if stance_len >= min_stance_frames:
                    events.append(stance_start)
                in_stance = False
                stance_len = 0

    # Offene Standphase am Ende berücksichtigen
    if in_stance and stance_len >= min_stance_frames:
        events.append(stance_start)

    return events


def _smooth(a: np.ndarray, window: int = 5) -> np.ndarray:
    """Gleitender Mittelwert (mode='same'); bei zu kurzer Trajektorie unverändert."""
    if len(a) < window:
        return a
    return np.convolve(a, np.ones(window) / window, mode="same")


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Robuste Pearson-Korrelation mit NaN-Handling und Varianz-Guard."""
    n = min(len(a), len(b))
    if n < 3:
        return 0.0
    mask = ~(np.isnan(a[-n:]) | np.isnan(b[-n:]))
    a_clean = a[-n:][mask]
    b_clean = b[-n:][mask]
    if len(a_clean) < 3 or np.var(a_clean) < 1e-9 or np.var(b_clean) < 1e-9:
        return 0.0
    c = np.corrcoef(a_clean, b_clean)
    return float(c[0, 1]) if not np.isnan(c[0, 1]) else 0.0


def _confidence_weighted_trajectory(
    y_vals: np.ndarray,
    conf_vals: np.ndarray | None,
    max_jump: float = 0.05,
    max_gap: int = 15,
) -> np.ndarray:
    """Trajektorien-Reinigung mit Konfidenz-Gewichtung.

    Sichere KP (conf ≥ 0.3) dürfen größere Sprünge machen (1.5 × max_jump),
    da ein echter Tölt-Ausschlag (Fesselgelenk Boden → angehoben) schnell ist.
    Unsichere KP (Reiter-Okklusion) bekommen die Standard-Toleranz – nicht
    aggressiver, sonst gehen echte Bewegungsdaten verloren.
    Referenz ist immer der letzte gültige Wert, damit nach einem NaN weiter
    gefiltert wird.
    """
    if conf_vals is None:
        return _clean_trajectory(y_vals, max_jump=max_jump, max_gap=max_gap)

    cleaned = y_vals.astype(float).copy()
    confs = np.asarray(conf_vals, dtype=float)

    last_valid: float | None = None
    for i in range(len(cleaned)):
        if np.isnan(cleaned[i]):
            continue
        if last_valid is not None:
            tolerance = max_jump if confs[i] < 0.3 else max_jump * 1.5
            if abs(cleaned[i] - last_valid) > tolerance:
                cleaned[i] = np.nan
                continue
        last_valid = cleaned[i]

    return _interpolate_nan_gaps(cleaned, max_gap=max_gap)


def _clean_trajectory(arr: np.ndarray, max_jump: float = 0.05, max_gap: int = 15) -> np.ndarray:
    """Displacement-Filterung + Cubic-Spline-Interpolation für Keypoint-Trajektorien.
    (Original, behalten für Fallback ohne Konfidenz)
    """
    if len(arr) < 3:
        return arr
    cleaned = arr.astype(float).copy()
    diffs = np.abs(np.diff(cleaned))
    for i, d in enumerate(diffs):
        if d > max_jump:
            cleaned[i + 1] = np.nan
    return _interpolate_nan_gaps(cleaned, max_gap=max_gap)


def _interpolate_nan_gaps(arr: np.ndarray, max_gap: int = 15) -> np.ndarray:
    """Interpoliert NaN-Lücken in einem Array. Kurze Lücken (≤max_gap) per Cubic-Spline,
    längere per Forward-Fill. Fallback auf lineare Interpolation wenn zu wenig Daten für Spline."""
    cleaned = arr.copy()
    nan_mask = np.isnan(cleaned)
    if not nan_mask.any():
        return cleaned
    x_valid = np.where(~nan_mask)[0]
    if len(x_valid) < 4:
        # Linearer Fallback
        cleaned = np.interp(np.arange(len(cleaned)), x_valid, cleaned[x_valid])
        return cleaned
    from scipy.interpolate import CubicSpline
    cs = CubicSpline(x_valid, cleaned[x_valid])
    x_all = np.arange(len(cleaned))
    interpolated = cs(x_all)
    nan_indices = np.where(nan_mask)[0]
    if len(nan_indices) > 0:
        gaps = np.split(nan_indices, np.where(np.diff(nan_indices) != 1)[0] + 1)
        for gap in gaps:
            if len(gap) <= max_gap:
                cleaned[gap] = interpolated[gap]
            else:
                for idx in gap:
                    prev = idx - 1
                    while prev >= 0 and np.isnan(cleaned[prev]):
                        prev -= 1
                    if prev >= 0:
                        cleaned[idx] = cleaned[prev]
    return cleaned


@dataclass
class GaitResult:
    name: str
    confidence: float
    note: str = ""
    speed_ms: float | None = None


# ── Konstanten ──────────────────────────────────────────────────────────────

# Tölt-Subklassifikation nach FEIF-Richtlinien (LAP-Grenzwerte)
LAP_PASSIG_UPPER = 0.22    # <22% = passiger Tölt (zu lateral)
LAP_CORRECT_UPPER = 0.28   # 22-28% = korrekter Tölt
LAP_TRABIG_LOWER = 0.28    # >28% = trabiger Tölt (zu diagonal)

# Geschwindigkeits-Obergrenzen pro Gangart (m/s), großzügig aber physikalisch
GAIT_SPEED_MAX_MS: dict[str, float] = {
    "Schritt":  3.0,    # ~10,8 km/h
    "Tölt":    10.0,    # ~36 km/h (schneller Wettkampf-Tölt)
    "Trab":     8.0,    # ~28,8 km/h
    "Galopp":  12.0,    # ~43 km/h
    "Rennpass": 17.0,   # ~61 km/h
}


class GaitDetector:
    """Regelbasierte Gangart-Erkennung aus Fesselgelenk-Positionen, Bbox-Bewegung und Gelenk-Winkeln.

    Verbesserungen (Sprint Analyse):
    - Konfidenz-gewichtete Trajektorien: Niedrig-konfidente KPs (Reiter-Okklusion) werden
      aggressiver gefiltert
    - Galopp-Asymmetrie-Metrik: Vorhand-DF vs. Hinterhand-DF → asymmetrisches Muster
    - Zentralisierte LAP-Quelle: Peaks werden in _cached_*_peaks bereitgestellt, sodass
      ToltScorer und RennpassScorer die gleichen LAP-Werte nutzen
    - Robustere Facing-Erkennung via Bbox-Seitenverhältnis + Bewegungsrichtung
    - Reiter-Hinweise in der note
    """

    # Sprint 2 (R2.0): Foot-On-Quelle ist die gemeinsame Huf-Zeitreihe (app/timeseries.py)
    # über ein gleitendes Zeitfenster – dieselbe Logik wie ToltScorer/RennpassScorer.
    TS_WINDOW_MS = 3000.0     # ≥ 3 Schrittzyklen bei Tölt (Zyklus ≈ 0,5–0,8 s)
    TS_RECOMPUTE_MS = 100.0   # Zeitreihe höchstens alle 100 ms Videozeit neu rechnen
    TS_MIN_STRIDES = 2        # plausible, vollständige Zyklen im Fenster

    WINDOW = 30          # Bilder bei REFERENCE_HZ (≈ 1 s), pro Instanz zeitlich skaliert
    MIN_FRAMES = 10
    REFERENCE_HZ = 30.0

    # v0.1 PropPoseEstimator KP-Indizes (31 KP Schema)
    _DEFAULT_FETLOCK = {"l_front": 12, "r_front": 13, "l_hind": 14, "r_hind": 15, "withers": 6}

    # Foot-On-Erkennungs-Parameter
    GROUND_THRESHOLD = 0.08   # Abstand zur Bodenlinie für Foot-On (bbox-relativ)
    MIN_STANCE_FRAMES = 3     # Mindest-Standphasen-Länge gegen Rauschen

    def __init__(
        self,
        fps: float = 30.0,
        vid_stride: int = 2,
        fetlock_indices: dict[str, int] | None = None,
        smooth_window: int = 5,
        conf_threshold: float = 0.15,
        stockmass_cm: int | None = None,
    ) -> None:
        self.effective_fps = fps / vid_stride
        # Fenster und Mindestlängen sind auf 30 Hz Analyse-Rate abgestimmt (60 fps, Stride 2).
        # Bei anderer Rate auf gleiche Dauer skalieren (Sprint 2, R2.1) – sonst schrumpft
        # das 1-s-Fenster bei 60 Hz auf 0,5 s und enthält keinen vollen Schrittzyklus mehr.
        # Nur nach oben skalieren: unter 30 Hz bleiben die Mindestlängen (Rauschschutz).
        k = max(1.0, self.effective_fps / self.REFERENCE_HZ)
        self._time_scale = k
        self.WINDOW = max(10, round(type(self).WINDOW * k))
        self.MIN_FRAMES = max(5, round(type(self).MIN_FRAMES * k))
        self.MIN_STANCE_FRAMES = max(2, round(type(self).MIN_STANCE_FRAMES * k))
        sw = max(3, round(smooth_window * k))
        self.smooth_window = sw if sw % 2 == 1 else sw + 1
        self.conf_threshold = conf_threshold
        self.stockmass_m: float | None = stockmass_cm / 100.0 if stockmass_cm is not None else None
        fi = fetlock_indices or self._DEFAULT_FETLOCK
        self._idx_lf      = fi.get("l_front",  12)
        self._idx_rf      = fi.get("r_front",  13)
        self._idx_lh      = fi.get("l_hind",   14)
        self._idx_rh      = fi.get("r_hind",   15)
        self._idx_withers = fi.get("withers",   6)
        self._idx_hock_l  = fi.get("l_hock",  None)
        self._idx_hock_r  = fi.get("r_hock",  None)
        self._idx_stifle  = fi.get("stifle",  None)
        self._idx_carp_l  = fi.get("l_carpus", None)
        self._idx_carp_r  = fi.get("r_carpus", None)
        self._idx_elbow   = fi.get("elbow",   None)
        # Huf-Keypoints: anatomisch tiefer als Fesselgelenk → Bodenlinie-Fallback
        self._idx_lf_foot = fi.get("lf_foot", None)
        self._idx_rf_foot = fi.get("rf_foot", None)
        self._idx_lh_foot = fi.get("lh_foot", None)
        self._idx_rh_foot = fi.get("rh_foot", None)
        # Fesselgelenk Y normiert (bbox-relativ: 0=oben, 1=unten/Boden)
        self._lf: deque[float] = deque(maxlen=self.WINDOW)
        self._rf: deque[float] = deque(maxlen=self.WINDOW)
        self._lh: deque[float] = deque(maxlen=self.WINDOW)
        self._rh: deque[float] = deque(maxlen=self.WINDOW)
        # Konfidenz-Trajektorien synchron zu _lf/_rf/_lh/_rh
        self._conf_lf: deque[float] = deque(maxlen=self.WINDOW)
        self._conf_rf: deque[float] = deque(maxlen=self.WINDOW)
        self._conf_lh: deque[float] = deque(maxlen=self.WINDOW)
        self._conf_rh: deque[float] = deque(maxlen=self.WINDOW)
        self._bbox_h: deque[float] = deque(maxlen=self.WINDOW)
        self._is_side_view: deque[bool] = deque(maxlen=self.WINDOW)
        # Bbox-Bewegungsfeatures (v0.1)
        self._bbox_cx: deque[float] = deque(maxlen=self.WINDOW)
        self._bbox_cy: deque[float] = deque(maxlen=self.WINDOW)
        # Geschwindigkeits-Trajektorie: cx, bbox_h und bg_flow synchron für linreg (~2 s Fenster)
        _traj_size = max(10, int(self.effective_fps * 2))
        self._traj_cx: deque[float] = deque(maxlen=_traj_size)
        self._traj_h: deque[float] = deque(maxlen=_traj_size)
        self._traj_bg_flow: deque[float] = deque(maxlen=_traj_size)
        # Gelenkwinkel (v0.2)
        self._hock_l: deque[float] = deque(maxlen=self.WINDOW)
        self._hock_r: deque[float] = deque(maxlen=self.WINDOW)
        self._carpus_l: deque[float] = deque(maxlen=self.WINDOW)
        self._carpus_r: deque[float] = deque(maxlen=self.WINDOW)
        # Topline (v0.2)
        self._withers_y: deque[float] = deque(maxlen=self.WINDOW)
        self._croup_y: deque[float] = deque(maxlen=self.WINDOW)
        # Sprunggelenk-Y
        self._hock_l_y: deque[float] = deque(maxlen=self.WINDOW)
        self._hock_r_y: deque[float] = deque(maxlen=self.WINDOW)
        # Rolling-Minimum-Buffer pro Bein für dynamische Bodenlinie (~2 s)
        rolling_window = max(1, int(self.effective_fps * 2))
        self._ground_buf_lf: deque[float] = deque(maxlen=rolling_window)
        self._ground_buf_rf: deque[float] = deque(maxlen=rolling_window)
        self._ground_buf_lh: deque[float] = deque(maxlen=rolling_window)
        self._ground_buf_rh: deque[float] = deque(maxlen=rolling_window)
        # Huf-KP ground_bufs: Fallback wenn Fesselgelenk herausgefiltert (Reiter-Okklusion)
        self._ground_buf_lf_foot: deque[float] = deque(maxlen=rolling_window)
        self._ground_buf_rf_foot: deque[float] = deque(maxlen=rolling_window)
        self._ground_buf_lh_foot: deque[float] = deque(maxlen=rolling_window)
        self._ground_buf_rh_foot: deque[float] = deque(maxlen=rolling_window)
        # LH Fesselgelenk X-Position für Stride-Length-Berechnung
        self._lh_x: deque[float] = deque(maxlen=self.WINDOW)
        self._lh_bg_flow: deque[float] = deque(maxlen=self.WINDOW)
        # Foot-On-Peak-Cache: von _compute_lap_df gesetzt, von ToltScorer/RennpassScorer gelesen
        # ZENTRALISIERTE LAP-QUELLE: Alle Komponenten nutzen diese Peaks
        self._cached_lh_peaks: list[int] = []
        self._cached_lf_peaks: list[int] = []
        self._cached_rh_peaks: list[int] = []
        self._cached_rf_peaks: list[int] = []
        self._frame_count = 0
        # Zeitreihen-Fenster (R2.0): Zeit + bbox-relative Hufhöhe je Bein, NaN = unbekannt
        ts_len = int(self.effective_fps * self.TS_WINDOW_MS / 1000.0) + 2
        self._ts_t: deque[float] = deque(maxlen=ts_len)
        self._ts_y: dict[str, deque[float]] = {leg: deque(maxlen=ts_len) for leg in LEGS}
        self._ts_cache: tuple[float, float, float | None, int] | None = None
        self._ts_cache_t = float("-inf")

    def get_landings(self) -> dict[str, list[int]]:
        """Gibt die zuletzt berechneten Foot-On-Events zurück.

        ZENTRALISIERTE LAP-QUELLE: ToltScorer und RennpassScorer nutzen
        diese Methode statt eigener Landungs-Erkennung, um konsistente LAP-Werte
        sicherzustellen.
        """
        return {
            "HL": self._cached_lh_peaks,
            "VL": self._cached_lf_peaks,
            "HR": self._cached_rh_peaks,
            "VR": self._cached_rf_peaks,
        }

    def _kp_y(self, keypoints: list[tuple], idx: int, y1: int, h: int) -> tuple[float | None, float | None]:
        """Normierte Y-Koordinate eines Keypoints + Konfidenz.
        Returns (y_norm, confidence) oder (None, None) wenn Index fehlt oder Confidence < Threshold.
        """
        if idx >= len(keypoints):
            return None, None
        kp = keypoints[idx]
        conf = float(kp[2]) if len(kp) > 2 else 1.0
        if conf < self.conf_threshold:
            return None, None
        return (int(kp[1]) - y1) / h, conf

    def _apply_anatomy_prior(self, kpts: list, bbox_h: float = 1.0, y_top: float = 0.0) -> list:
        """Anatomy-Prior: Fesselgelenk muss UNTER Karpalgelenk/Sprunggelenk liegen (y größer).

        REITER-OKKLUSION: Sitzt ein Reiter auf dem Pferd, kann das Reiterbein das
        Vorderbein des Pferds im Tölt-Ausschlag verdecken. MMPose halluziniert dann
        das Fesselgelenk oft auf Bodenebene, obwohl es angehoben ist.

        Verbesserter Check:
        1. Wenn das Karpalgelenk angehoben ist (obere 45%) UND Fesselgelenk nahe Boden
           → Fesselgelenk halluziniert → invalidieren
        2. Wenn Fesselgelenk-Konfidenz < 0.3 UND Karpus-Winkel > 100°
           → Vorderbein ist wahrscheinlich gebeugt (Tölt-Ausschlag) → Fesselgelenk
             ist wahrscheinlich vom Reiterbein verdeckt → invalidieren
        3. Toleranz für Vorderbein im Tölt: bis zu 55% der Bbox-Höhe über dem Karpus
        """
        TOLERANCE_FRONT = -0.55 * bbox_h  # Erhöht von -0.50 (Tölt-Vorderbein schwingt weiter aus)
        TOLERANCE_HIND  = -0.35 * bbox_h
        RAISED_REL_THRESHOLD = 0.45       # obere 45 % der Bbox-Höhe
        MAX_RAISED_DELTA     = 0.30
        # Reiter-Okklusion: Niedrige Konfidenz + gebeugtes Gelenk = verdeckt
        RIDER_OCCLUSION_CONF = 0.30       # KP-Konfidenz unter 30% = wahrscheinlich verdeckt
        CARPUS_BENT_ANGLE = 110.0         # Winkel > 110° = stark gebeugt (Tölt-Ausschlag)
        HOCK_BENT_ANGLE = 120.0           # Sprunggelenk-Winkel > 120° = gestreckter Hinterlauf
        CONF_MIN = 0.1

        def _conf(kp: tuple) -> float:
            return float(kp[2]) if len(kp) > 2 else 1.0

        def _y(kp: tuple) -> float:
            return float(kp[1])

        def _y_rel(kp: tuple) -> float:
            return (_y(kp) - y_top) / bbox_h

        def _invalidate(kps: list, idx: int) -> None:
            kp = kps[idx]
            if isinstance(kp, (list, tuple)):
                kps[idx] = list(kp)
                kps[idx][2] = 0.0

        # Vorderbeine: Fesselgelenk vs. Karpalgelenk
        for fetlock_idx, carpus_idx in [
            (self._idx_lf, self._idx_carp_l),
            (self._idx_rf, self._idx_carp_r),
        ]:
            if carpus_idx is None:
                continue
            if fetlock_idx >= len(kpts) or carpus_idx >= len(kpts):
                continue
            kp_f = kpts[fetlock_idx]
            kp_c = kpts[carpus_idx]
            if _conf(kp_f) <= CONF_MIN or _conf(kp_c) <= CONF_MIN:
                continue

            # Check 1: Fesselgelenk physikalisch zu weit oberhalb des Karpus
            if _y(kp_f) <= _y(kp_c) + TOLERANCE_FRONT:
                _invalidate(kpts, fetlock_idx)
                continue

            # Check 2: Karpus angehoben, Fesselgelenk bleibt trotzdem auf Bodenebene
            # → Modell halluziniert Fesselgelenk (häufig bei Reiter-Okklusion im Tölt)
            # WICHTIG: NUR invalidieren, wenn die Fesselgelenk-Konfidenz < 0.3 ist.
            # Bei Konfidenz ≥ 0.3 ist der KP real = Tölt-Ausschlag (angehobener Karpus
            # + Fesselgelenk am Boden = natürlicher Tölt-Vorderbeinschlag).
            kp_f_conf = _conf(kp_f)
            if kp_f_conf < RIDER_OCCLUSION_CONF:
                c_rel = _y_rel(kp_c)
                f_rel = _y_rel(kp_f)
                if c_rel < RAISED_REL_THRESHOLD and (f_rel - c_rel) > MAX_RAISED_DELTA:
                    _invalidate(kpts, fetlock_idx)
                    continue

            # Check 3: Reiter-Okklusion – niedrige Fesselgelenk-Konfidenz + gebeugter Karpus
            # = Vorderbein im Tölt-Ausschlag, Fesselgelenk wird vom Reiterbein verdeckt
            kp_f_conf = _conf(kp_f)
            if kp_f_conf < RIDER_OCCLUSION_CONF:
                # Prüfen ob Karpus gebeugt ist → dann ist Vorderbein definitiv in der Luft
                carpus_angle = _angle(
                    kpts[self._idx_elbow] if self._idx_elbow is not None and self._idx_elbow < len(kpts) else kp_c,
                    kp_c,
                    kp_f,
                )
                if carpus_angle > CARPUS_BENT_ANGLE:
                    _invalidate(kpts, fetlock_idx)
                    continue

        # Hinterbeine: Fesselgelenk vs. Sprunggelenk (Hock)
        for fetlock_idx, hock_idx in [
            (self._idx_lh, self._idx_hock_l),
            (self._idx_rh, self._idx_hock_r),
        ]:
            if hock_idx is None:
                continue
            if fetlock_idx >= len(kpts) or hock_idx >= len(kpts):
                continue
            kp_f = kpts[fetlock_idx]
            kp_h = kpts[hock_idx]
            if _conf(kp_f) <= CONF_MIN or _conf(kp_h) <= CONF_MIN:
                continue
            if _y(kp_f) <= _y(kp_h) + TOLERANCE_HIND:
                _invalidate(kpts, fetlock_idx)
                continue
            h_rel = _y_rel(kp_h)
            f_rel = _y_rel(kp_f)
            if h_rel < RAISED_REL_THRESHOLD and (f_rel - h_rel) > MAX_RAISED_DELTA:
                _invalidate(kpts, fetlock_idx)
                continue

        return kpts

    def update(
        self,
        keypoints: list[tuple],
        bbox: tuple[int, int, int, int],
        is_side_view: bool = True,
        bg_flow_px: float = 0.0,
    ) -> None:
        x1, y1, x2, y2 = bbox
        h = max(1, y2 - y1)
        self._is_side_view.append(is_side_view)
        # Anatomy-Prior (inkl. Reiter-Okklusion)
        keypoints = self._apply_anatomy_prior(list(keypoints), bbox_h=float(h), y_top=float(y1))
        self._ts_t.append(self._frame_count * 1000.0 / self.effective_fps)
        for leg, idx in (("HL", self._idx_lh), ("VL", self._idx_lf),
                         ("HR", self._idx_rh), ("VR", self._idx_rf)):
            val = self._kp_y(keypoints, idx, y1, h)[0] if is_side_view else None
            self._ts_y[leg].append(float(val) if val is not None else float("nan"))
        if is_side_view:
            for deq, conf_deq, ground_buf, idx, x_deq in [
                (self._lf, self._conf_lf, self._ground_buf_lf, self._idx_lf, None),
                (self._rf, self._conf_rf, self._ground_buf_rf, self._idx_rf, None),
                (self._lh, self._conf_lh, self._ground_buf_lh, self._idx_lh, self._lh_x),
                (self._rh, self._conf_rh, self._ground_buf_rh, self._idx_rh, None),
            ]:
                val, conf = self._kp_y(keypoints, idx, y1, h)
                if val is not None:
                    deq.append(val)
                    conf_deq.append(conf if conf is not None else 1.0)
                    ground_buf.append(val)
                    if x_deq is not None:
                        x_deq.append(float(keypoints[idx][0]))
                        self._lh_bg_flow.append(bg_flow_px)
            # Huf-KPs: nur ground_buf befüllen
            for foot_idx, ground_buf_foot in [
                (self._idx_lf_foot, self._ground_buf_lf_foot),
                (self._idx_rf_foot, self._ground_buf_rf_foot),
                (self._idx_lh_foot, self._ground_buf_lh_foot),
                (self._idx_rh_foot, self._ground_buf_rh_foot),
            ]:
                if foot_idx is not None:
                    val, _ = self._kp_y(keypoints, foot_idx, y1, h)
                    if val is not None:
                        ground_buf_foot.append(val)
        self._bbox_h.append(float(h))
        bbox_cx = float(x1 + x2) / 2.0
        self._bbox_cx.append(bbox_cx)
        self._bbox_cy.append(float(y1 + y2) / 2.0)
        if is_side_view and h > 10:
            self._traj_cx.append(bbox_cx)
            self._traj_h.append(float(h))
            self._traj_bg_flow.append(bg_flow_px)
        # Gelenkwinkel aktualisieren (unverändert)
        if (self._idx_hock_l is not None and self._idx_stifle is not None
                and len(keypoints) > max(self._idx_hock_l, self._idx_stifle, self._idx_lh)):
            self._hock_l.append(_angle(
                keypoints[self._idx_stifle], keypoints[self._idx_hock_l], keypoints[self._idx_lh],
            ))
        if (self._idx_hock_r is not None and self._idx_stifle is not None
                and len(keypoints) > max(self._idx_hock_r, self._idx_stifle, self._idx_rh)):
            self._hock_r.append(_angle(
                keypoints[self._idx_stifle], keypoints[self._idx_hock_r], keypoints[self._idx_rh],
            ))
        if (self._idx_carp_l is not None and self._idx_elbow is not None
                and len(keypoints) > max(self._idx_carp_l, self._idx_elbow, self._idx_lf)):
            self._carpus_l.append(_angle(
                keypoints[self._idx_elbow], keypoints[self._idx_carp_l], keypoints[self._idx_lf],
            ))
        if (self._idx_carp_r is not None and self._idx_elbow is not None
                and len(keypoints) > max(self._idx_carp_r, self._idx_elbow, self._idx_rf)):
            self._carpus_r.append(_angle(
                keypoints[self._idx_elbow], keypoints[self._idx_carp_r], keypoints[self._idx_rf],
            ))
        if len(keypoints) > self._idx_withers:
            self._withers_y.append((keypoints[self._idx_withers][1] - y1) / h)
        _croup_idx = 21 if len(keypoints) <= 22 else 30
        if len(keypoints) > _croup_idx:
            self._croup_y.append((keypoints[_croup_idx][1] - y1) / h)
        self._frame_count += 1

    # ── Bodenlinie ──────────────────────────────────────────────────────────

    def _ground_y(self, ground_buf: deque) -> float | None:
        """Dynamische Bodenlinie: Maximum der bbox-relativen Y-Werte im Rolling-Window."""
        if not ground_buf:
            return None
        g = float(max(ground_buf))
        if g < 0.3 or g < 0.72:
            return None
        return g

    # ── LAP / DF – Kernalgorithmus ──────────────────────────────────────────

    def _compute_lap_df(self) -> tuple[float, float, str] | None:
        """Berechnet LAP (Lateral Advanced Placement) und mittleren Duty Factor.

        Returns (lap, df, note_extra) oder None.
        note_extra enthält Zusatzinfo für GaitResult.note (z.B. Reiter-Hinweise).

        ZENTRALISIERTE LAP-QUELLE: Berechnet Foot-On-Peaks für alle 4 Beine und
        speichert sie in _cached_*_peaks, sodass ToltScorer/RennpassScorer
        konsistente Werte erhalten.
        """
        lh = np.array(self._lh)
        lf = np.array(self._lf)
        rh = np.array(self._rh)
        rf = np.array(self._rf)
        conf_lh = np.array(self._conf_lh)
        conf_lf = np.array(self._conf_lf)
        conf_rh = np.array(self._conf_rh)
        conf_rf = np.array(self._conf_rf)

        if len(lh) < self.MIN_FRAMES:
            return None

        # Konfidenz-gewichtete Trajektorien-Reinigung
        lh = _confidence_weighted_trajectory(lh, conf_lh if len(conf_lh) == len(lh) else None)
        lf = _confidence_weighted_trajectory(lf, conf_lf if len(conf_lf) == len(lf) else None)
        rh = _confidence_weighted_trajectory(rh, conf_rh if len(conf_rh) == len(rh) else None)
        rf = _confidence_weighted_trajectory(rf, conf_rf if len(conf_rf) == len(rf) else None)

        # FFT-Fensterprüfung
        if len(lh) >= 16:
            fft_mag = np.abs(np.fft.rfft(lh - np.nanmean(lh) if np.any(~np.isnan(lh)) else 0.0))
            freqs = np.fft.rfftfreq(len(lh))
            dominant_idx = int(np.argmax(fft_mag[1:]) + 1)
            if dominant_idx > 0 and freqs[dominant_idx] > 0:
                estimated_stride_frames = int(round(1.0 / freqs[dominant_idx]))
                if estimated_stride_frames > len(lh) * 0.8:
                    return None

        lh_s = _smooth(lh, self.smooth_window)
        lf_s = _smooth(lf, self.smooth_window)
        rh_s = _smooth(rh, self.smooth_window)
        rf_s = _smooth(rf, self.smooth_window)

        # Bodenlinie pro Bein mit Fallback auf Huf-KP
        g_lh = self._ground_y(self._ground_buf_lh) or self._ground_y(self._ground_buf_lh_foot)
        g_lf = self._ground_y(self._ground_buf_lf) or self._ground_y(self._ground_buf_lf_foot)
        g_rh = self._ground_y(self._ground_buf_rh) or self._ground_y(self._ground_buf_rh_foot)
        g_rf = self._ground_y(self._ground_buf_rf) or self._ground_y(self._ground_buf_rf_foot)
        use_ground_line = g_lh is not None and g_lf is not None

        note_extra = ""
        if use_ground_line:
            # Konfidenz-gewichtete Foot-On-Erkennung
            lh_peaks = _find_foot_on_events(lh_s, g_lh, self.GROUND_THRESHOLD, self.MIN_STANCE_FRAMES,
                                             conf_weights=conf_lh if len(conf_lh) == len(lh_s) else None)
            lf_peaks = _find_foot_on_events(lf_s, g_lf, self.GROUND_THRESHOLD, self.MIN_STANCE_FRAMES,
                                             conf_weights=conf_lf if len(conf_lf) == len(lf_s) else None)
            rh_peaks = _find_foot_on_events(rh_s, g_rh or g_lh, self.GROUND_THRESHOLD, self.MIN_STANCE_FRAMES,
                                             conf_weights=conf_rh if len(conf_rh) == len(rh_s) else None)
            rf_peaks = _find_foot_on_events(rf_s, g_rf or g_lf, self.GROUND_THRESHOLD, self.MIN_STANCE_FRAMES,
                                             conf_weights=conf_rf if len(conf_rf) == len(rf_s) else None)
        else:
            lh_peaks = _find_peaks(lh_s)
            lf_peaks = _find_peaks(lf_s)
            rh_peaks = _find_peaks(rh_s)
            rf_peaks = _find_peaks(rf_s)
            if self._frame_count > 20:
                note_extra = "Keine Bodenlinie – unsichere Foot-On-Detektion"

        # Peaks für zentralisierte LAP-Quelle cachen
        self._cached_lh_peaks = lh_peaks
        self._cached_lf_peaks = lf_peaks
        self._cached_rh_peaks = rh_peaks
        self._cached_rf_peaks = rf_peaks

        rider_occlusion_hint = ""
        if len(lh_peaks) < 2 and len(self._conf_lh) >= self.MIN_FRAMES:
            # Wenig LH-Peaks bei niedriger Konfidenz = Reiter-Okklusion
            low_conf_ratio = float(np.mean(np.array(self._conf_lh) < 0.4))
            if low_conf_ratio > 0.5:
                rider_occlusion_hint = " (Reiterbein verdeckt Hinterbein?)"

        if len(lh_peaks) < 2:
            return None

        strides = [lh_peaks[i + 1] - lh_peaks[i] for i in range(len(lh_peaks) - 1)]
        T = float(np.median(strides))
        if T < 4 * self._time_scale or T > self.WINDOW * 0.9:
            return None

        # LAP: Phasenversatz LF relativ zu LH innerhalb eines Schrittzyklus
        lap_values: list[float] = []
        for lh_fo in lh_peaks[:-1]:
            candidates = [p for p in lf_peaks if 0 < (p - lh_fo) < T]
            if candidates:
                dt = min(candidates, key=lambda p: abs(p - lh_fo - T * 0.25)) - lh_fo
                lap_values.append(float(dt) / T)

        if not lap_values:
            return None
        lap = float(np.median(lap_values))
        if lap > 0.75:
            lap = 1.0 - lap

        # DF: Perzentil-basiert – NUR Fesselgelenke
        df_values = []
        for arr in [lh_s, lf_s, rh_s, rf_s]:
            if len(arr) < self.MIN_FRAMES:
                continue
            # NaN-sichere Perzentile
            clean_arr = arr[~np.isnan(arr)] if np.any(np.isnan(arr)) else arr
            if len(clean_arr) < 3:
                continue
            p_low  = float(np.percentile(clean_arr, 15))
            p_high = float(np.percentile(clean_arr, 90))
            rng = p_high - p_low
            if rng < 0.04:
                continue
            thr = p_low + 0.55 * rng
            df_values.append(float(np.mean(clean_arr >= thr)))
        df = float(np.mean(df_values)) if df_values else 0.5

        return lap, df, note_extra + rider_occlusion_hint

    # ── Geschwindigkeitsschätzung ───────────────────────────────────────────

    def _compute_speed_stride(self, gait: str = "---") -> float | None:
        """Geschwindigkeit aus Schrittlänge × Schrittfrequenz: v = L / T.
        Mit Konfidenz-Filter: Niedrig-konfidente Strides werden verworfen.
        """
        peaks = self._cached_lh_peaks
        if len(peaks) < 2 or self.stockmass_m is None:
            return None
        lh_x = np.array(self._lh_x)
        bh   = np.array(self._bbox_h)
        if len(lh_x) < max(peaks) + 1:
            return None
        bg_arr = np.array(self._lh_bg_flow)
        has_bg = len(bg_arr) == len(lh_x)

        stride_px: list[float] = []
        stride_durations: list[float] = []
        for i in range(len(peaks) - 1):
            p0, p1 = peaks[i], peaks[i + 1]
            raw_dx = lh_x[p1] - lh_x[p0]
            if has_bg and p1 < len(bg_arr):
                cum_bg_stride = float(np.sum(bg_arr[p0:p1]))
                corrected_dx = raw_dx - cum_bg_stride
            else:
                corrected_dx = raw_dx
            local_bh = float(np.median(bh[p0 : p1 + 1])) if p1 < len(bh) else 0.0
            if local_bh > 0 and abs(corrected_dx) > local_bh * 3.0:
                continue
            stride_px.append(abs(corrected_dx))
            stride_durations.append((p1 - p0) / self.effective_fps)

        if not stride_px:
            return None
        median_stride_px = float(np.median(stride_px))
        if median_stride_px < 5:
            return None
        median_bh = float(np.median(bh))
        if median_bh < 10:
            return None
        stride_length_m = median_stride_px / (median_bh / self.stockmass_m)
        median_stride_s = float(np.median(stride_durations))
        if median_stride_s < 0.15:
            return None
        speed = stride_length_m / median_stride_s
        upper = GAIT_SPEED_MAX_MS.get(gait, 17.0)
        if speed < 0.3 or speed > upper:
            return None
        return round(speed, 2)

    def _compute_speed(self, gait: str = "---") -> float | None:
        """Schätzt Pferd-Geschwindigkeit in m/s."""
        if len(self._cached_lh_peaks) >= 2:
            stride_speed = self._compute_speed_stride(gait)
            if stride_speed is not None:
                return stride_speed

        # Fallback: Lineare Regression über cx-Trajektorie
        cx = np.array(self._traj_cx)
        bh = np.array(self._traj_h)
        min_pts = max(6, int(self.effective_fps * 0.5))
        if len(cx) < min_pts or len(bh) < min_pts:
            return None
        bg = np.array(self._traj_bg_flow)
        if len(bg) == len(cx) and len(bg) > 0:
            cum_bg = np.cumsum(bg)
            cx_corrected = cx - cum_bg
        else:
            cx_corrected = cx
        n = len(cx_corrected)
        t = np.arange(n, dtype=float)
        slope, intercept = np.polyfit(t, cx_corrected, 1)
        speed_px_per_s = abs(slope) * self.effective_fps
        median_h = float(np.median(bh))
        if median_h < 10:
            return None
        if self.stockmass_m is None:
            return None
        px_per_m = median_h / self.stockmass_m
        speed = speed_px_per_s / px_per_m
        upper = GAIT_SPEED_MAX_MS.get(gait, 17.0)
        if speed < 0.3 or speed > upper:
            return None
        cx_fit = slope * t + intercept
        ss_res = float(np.sum((cx_corrected - cx_fit) ** 2))
        ss_tot = float(np.sum((cx_corrected - np.mean(cx_corrected)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
        if r2 < 0.10:
            return None
        return round(speed, 2)

    # ── Klassifikation ──────────────────────────────────────────────────────

    def detect(self) -> GaitResult:
        """Erkennt Gangart und fügt Geschwindigkeitsschätzung + Reiter-Hinweis hinzu."""
        result = self._detect_gait()
        result.speed_ms = self._compute_speed(result.name)
        # Reiter-Hinweis für niedrige Konfidenz
        if result.confidence > 0.0 and result.confidence < 0.5:
            result.note += " (niedrige Keypoint-Konfidenz – möglicherweise durch Reiter verdeckt)"
        return result

    def _timeseries_metrics(self) -> tuple[float, float, float | None, int] | None:
        """(LAP, DF, Schwebephasen-Anteil, Zyklen) aus der Huf-Zeitreihe des Fensters.

        Nur vollständige, plausible Zyklen (links/rechts im Gegentakt) – Galopp und
        Keypoint-Verwechslungen fallen dadurch heraus und gehen an den alten Pfad.
        """
        if not self._ts_t:
            return None
        now = self._ts_t[-1]
        if now - self._ts_cache_t < self.TS_RECOMPUTE_MS:
            return self._ts_cache
        self._ts_cache_t = now
        self._ts_cache = None
        times = list(self._ts_t)
        frame_times = {i: t for i, t in enumerate(times)}
        tracks = {
            leg: [{"frame": i, "y_norm": y} for i, y in enumerate(self._ts_y[leg]) if y == y]
            for leg in LEGS
        }
        if any(len(tracks[leg]) < self.MIN_FRAMES for leg in LEGS):
            return None
        series = build_hoof_series(tracks, frame_times=frame_times, fps=self.effective_fps)
        good = [s for s in strides(series) if s.complete and is_plausible(s)]
        if len(good) < self.TS_MIN_STRIDES:
            return None
        laps = [v for v in (lap_of(s) for s in good) if v is not None]
        dfs = [v for v in (series.duty_factor(leg) for leg in LEGS) if v is not None]
        if not laps or not dfs:
            return None
        self._ts_cache = (float(np.median(laps)), float(np.mean(dfs)),
                          series.suspension_ratio(), len(good))
        return self._ts_cache

    def _detect_from_timeseries(self) -> GaitResult | None:
        ts = self._timeseries_metrics()
        if ts is None:
            return None
        lap, df, susp, n = ts
        note = f"LAP={lap:.2f} DF={df:.2f} · {n} Zyklen (Zeitreihe)"
        if 0.40 <= lap <= 0.60:
            return GaitResult("Trab", min(0.85, 1.0 - abs(lap - 0.50) * 5),
                              f"{note} – diagonales Zweitakt-Muster")
        # LAP ≈ 0 bei Gegentakt links/rechts = lateraler Zweitakt. Keine DF-Grenze: die
        # Zeitreihe zählt das untere Viertel der Hubhöhe als Kontakt (DF ≈ +0,1 zu hoch).
        if abs(lap) < 0.10:
            has_susp = susp is not None and susp > 0.02
            return GaitResult("Rennpass", 0.80 if has_susp else 0.65,
                              f"{note} – laterale Synchronizität"
                              + (" + Schwebephase" if has_susp else ""))
        if 0.15 <= lap <= 0.35:
            if df >= 0.60:
                return GaitResult("Schritt", 0.78, f"{note} – hoher Stützphasenanteil")
            if lap < LAP_PASSIG_UPPER:
                sub = "PASSIGER Tölt – LAP zu niedrig (<22%)"
            elif lap > LAP_TRABIG_LOWER:
                sub = "TRABIGER Tölt – LAP zu hoch (>28%)"
            else:
                sub = "korrektes laterales Viergang-Muster"
            conf = 0.88 if LAP_PASSIG_UPPER <= lap <= LAP_CORRECT_UPPER else 0.72
            return GaitResult("Tölt", conf, f"{note} – {sub}")
        return None  # Zwischenbereich → alter Pfad (Galopp, Korrelationen)

    def _detect_gait(self) -> GaitResult:
        if self._frame_count < self.MIN_FRAMES:
            return GaitResult("---", 0.0, "Zu wenig Frames")

        ts_result = self._detect_from_timeseries()
        if ts_result is not None:
            return ts_result

        lf = np.array(self._lf)
        rf = np.array(self._rf)
        lh = np.array(self._lh)
        rh = np.array(self._rh)

        mean_var = float(np.mean([np.var(lf), np.var(rf), np.var(lh), np.var(rh)]))

        # ── Pfad A: Echte ML-Keypoints (v0.2+) ─────────────────────────────
        if mean_var > 0.0003:
            lap_df = self._compute_lap_df()
            if lap_df is not None:
                lap, df, note_extra = lap_df
                note_base = f"LAP={lap:.2f} DF={df:.2f}"
                if note_extra:
                    note_base += f" · {note_extra}"

                # ── GALOPP-ERKENNUNG (verbessert) ──────────────────────────
                # Asymmetrie-Metrik: Vorhand-DF vs. Hinterhand-DF
                # Im Galopp trägt die Vorhand (LF+RF) mehr Gewicht → höherer DF
                # Die Hinterhand (LH+RH) hat kürzere Standphasen → niedrigerer DF
                # Dadurch entsteht ein asymmetrisches Muster.
                rh_arr = np.array(self._rh) if len(self._rh) >= self.MIN_FRAMES else None
                rf_arr = np.array(self._rf) if len(self._rf) >= self.MIN_FRAMES else None
                lh_arr = np.array(self._lh) if len(self._lh) >= self.MIN_FRAMES else None
                lf_arr = np.array(self._lf) if len(self._lf) >= self.MIN_FRAMES else None

                def _leg_df(arr: np.ndarray | None) -> float | None:
                    if arr is None or len(arr) < self.MIN_FRAMES:
                        return None
                    clean = arr[~np.isnan(arr)] if np.any(np.isnan(arr)) else arr
                    if len(clean) < 3:
                        return None
                    p_low = float(np.percentile(clean, 15))
                    p_high = float(np.percentile(clean, 90))
                    rng = p_high - p_low
                    if rng < 0.04:
                        return None
                    thr = p_low + 0.55 * rng
                    return float(np.mean(clean >= thr))

                df_f = []
                for arr in [lf_arr, rf_arr]:
                    v = _leg_df(arr)
                    if v is not None:
                        df_f.append(v)
                df_h = []
                for arr in [lh_arr, rh_arr]:
                    v = _leg_df(arr)
                    if v is not None:
                        df_h.append(v)

                asymmetry = None
                if df_f and df_h:
                    mean_df_f = float(np.mean(df_f))
                    mean_df_h = float(np.mean(df_h))
                    if mean_df_f > 0 and mean_df_h > 0:
                        asymmetry = mean_df_f / mean_df_h  # >1 = Vorhand stärker belastet

                # Galopp-Check: Asymmetrie + niedriger DF
                is_gallop = False
                gallop_note = ""
                if asymmetry is not None and asymmetry > 1.25 and df < 0.40:
                    # Deutlich höherer Vorhand-DF = asymmetrisches Muster = Galopp
                    is_gallop = True
                    gallop_note = f" Asymmetrie={asymmetry:.2f}"
                elif df < 0.30:
                    # Fallback: sehr niedriger Gesamt-DF ohne Schwebephase-Hinweis
                    # (Rennpass hat df<0.30 + lap≈0 + Schwebephase)
                    is_gallop = True

                # ── ENTSCHEIDUNGSBAUM ──────────────────────────────────────
                # Reihenfolge: Spezifisches zuerst, dann generisches

                # Trab: LAP≈50%, diagonal
                if 0.40 <= lap <= 0.60 and df < 0.55:
                    return GaitResult("Trab", min(0.85, 1.0 - abs(lap - 0.50) * 5),
                                      f"{note_base} – diagonales Zweitakt-Muster")

                # Rennpass: LAP≈0%, DF<30%, Schwebephase
                if lap < 0.10 and df < 0.35:
                    return GaitResult("Rennpass", 0.80,
                                      f"{note_base} – laterale Synchronizität + Schwebephase")

                # Galopp (verbessert): Asymmetrie + niedriger DF
                if is_gallop:
                    return GaitResult("Galopp", 0.62 if asymmetry is None else min(0.75, 0.50 + asymmetry * 0.15),
                                      f"{note_base} – asymmetrisches Muster{gallop_note}")

                # Schritt: LAP~25%, DF≥60%
                if 0.15 <= lap <= 0.35 and df >= 0.60:
                    return GaitResult("Schritt", 0.78,
                                      f"{note_base} – hoher Stützphasenanteil (3-4-Bein-Support)")

                # Tölt: LAP~25%, DF<60%
                if 0.15 <= lap <= 0.35 and df < 0.60:
                    if lap < LAP_PASSIG_UPPER:
                        sub = "PASSIGER Tölt – LAP zu niedrig (<22%)"
                    elif lap > LAP_TRABIG_LOWER:
                        sub = "TRABIGER Tölt – LAP zu hoch (>28%)"
                    else:
                        sub = "korrektes laterales Viergang-Muster"
                    conf = 0.88 if LAP_PASSIG_UPPER <= lap <= LAP_CORRECT_UPPER else 0.72
                    return GaitResult("Tölt", conf, f"{note_base} – {sub}")

            # ── Korrelations-Fallback (wenn LAP-Berechnung scheitert) ──────
            lat_sync = (abs(_safe_corr(lf, lh)) + abs(_safe_corr(rf, rh))) / 2.0
            diag_sync = (abs(_safe_corr(lf, rh)) + abs(_safe_corr(rf, lh))) / 2.0

            # Asymmetrie auch im Korrelations-Fallback prüfen
            if lat_sync > 0.65 and diag_sync < 0.40:
                if mean_var > 0.012:
                    return GaitResult("Rennpass", min(lat_sync, 0.80),
                                      "Laterale Synchronität + hohe Dynamik (Korrelations-Fallback)")
                conf = min(lat_sync, 0.85)
                return GaitResult("Tölt", conf,
                                  "Laterales Muster + Topline-Analyse (Korrelations-Fallback)")
            if diag_sync > 0.60 and lat_sync < 0.40:
                return GaitResult("Trab", min(diag_sync, 0.85),
                                  "Diagonales Muster erkannt (Korrelations-Fallback)")
            if mean_var > 0.008:
                # Korrelations-Fallback für Galopp: Asymmetrie-Korrelation
                # Im Galopp sind diagonale Paare (LF+RH, RF+LH) NICHT synchron
                # → lat_sync ≈ diag_sync ≈ niedrig bei hoher mean_var
                if lat_sync < 0.5 and diag_sync < 0.5 and mean_var > 0.010:
                    return GaitResult("Galopp", 0.52, "Hohe Bewegungsdynamik (Korrelations-Fallback)")
                return GaitResult("Galopp", 0.52, "Hohe Bewegungsdynamik")
            if mean_var < 0.003 and lat_sync < 0.30:
                return GaitResult("Nicht erkannt", 0.20, "Bewegungsmuster nicht eindeutig")
            return GaitResult("Unbekannt", 0.28, "Muster nicht eindeutig")

        # ── Pfad B: Proportionale Keypoints (v0.1) ─────────────────────────
        bbox_arr = np.array(self._bbox_h)
        bbox_speed = 0.0
        bbox_bounce = 0.0
        if len(self._bbox_cx) >= 3:
            cx_arr = np.array(self._bbox_cx)
            bbox_speed = float(np.mean(np.abs(np.diff(cx_arr))) / (np.mean(bbox_arr) + 1e-9))
        if len(self._bbox_cy) >= 3:
            cy_arr = np.array(self._bbox_cy)
            bbox_bounce = float(np.var(cy_arr) / (np.mean(bbox_arr) ** 2 + 1e-9))

        if bbox_speed < 0.005 and bbox_bounce < 0.0005:
            return GaitResult("Nicht erkannt", 0.20, "Zu wenig Bewegung für Gangartbestimmung")
        if bbox_speed > 0.060:
            if bbox_bounce > 0.0015:
                return GaitResult("Galopp", 0.42, "Hohe Dynamik erkannt (v0.1)")
            return GaitResult("Rennpass", 0.38, "Hohe Geschwindigkeit erkannt (v0.1)")
        if bbox_bounce > 0.0012:
            return GaitResult("Trab", 0.42, "Vertikale Bewegung erkannt (v0.1)")
        if bbox_speed > 0.015:
            return GaitResult("Tölt", 0.42, "Gleichmäßige Vorwärtsbewegung (v0.1)")
        return GaitResult("Nicht erkannt", 0.20, "Geringe Dynamik, Gangart unbestimmt")


def detect_facing(
    frame: np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
    prev_cx: float | None = None,
    curr_cx: float | None = None,
) -> bool:
    """Erkennt ob Pferd nach links schaut (True) oder rechts (False).

    VERBESSERTE VERSION: Kombiniert 3 Methoden:
    1. Bbox-Seitenverhältnis: Wenn w/h >> 1 → Pferd von der Seite
    2. Pixel-Varianz: Kopfbereich links vs. rechts
    3. Bewegungsrichtung: cx-Verschiebung über Zeit

    2D-Constraint: Keine 3D-Tiefe → Facing kann nur aus 2D-Hinweisen
    erschlossen werden. Bei frontalen Aufnahmen (w/h < 1.2) ist facing
    nicht eindeutig → wir nutzen die letzte bekannte facing-Richtung
    oder default (True).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    w = x2 - x1
    h = y2 - y1
    aspect_ratio = w / h if h > 0 else 0

    # Methode 1: Zu breit → vermutlich frontal/weg → unsicher
    if aspect_ratio < 1.2:
        # Nutze Bewegungsrichtung als Proxy (wenn verfügbar)
        if prev_cx is not None and curr_cx is not None and abs(curr_cx - prev_cx) > 5:
            return curr_cx < prev_cx  # Pferd bewegt sich links → schaut wahrscheinlich links
        return True  # Default: facing left

    # Methode 2: Klassische Pixel-Varianz (nur wenn Bbox groß genug)
    if h > 30 and w > 60:
        left_crop  = gray[y1:y2, x1:x1 + w // 3]
        right_crop = gray[y1:y2, x2 - w // 3:x2]
        if left_crop.size > 0 and right_crop.size > 0:
            left_std = float(np.std(left_crop))
            right_std = float(np.std(right_crop))
            # Nur bei ausreichendem Unterschied (20%) der Varianz
            if left_std + right_std > 0 and abs(left_std - right_std) / (left_std + right_std) > 0.15:
                return left_std >= right_std

    # Methode 3: Fallback auf Bewegungsrichtung
    if prev_cx is not None and curr_cx is not None and abs(curr_cx - prev_cx) > 3:
        return curr_cx < prev_cx

    return True  # Default: facing left