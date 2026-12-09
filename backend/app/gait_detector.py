"""
Live-Gangart während der Videoverarbeitung (Overlay, Frame-Gangart, dominante Gangart).

Quelle ist dieselbe Huf-Zeitreihe wie bei ToltScorer/RennpassScorer (app/timeseries.py)
über ein gleitendes 3-s-Fenster: nur vollständige, plausible Schrittzyklen (links/rechts
im Gegentakt) zählen. Daraus LAP und DF:

  Trab    : LAP ≈ 50 %
  Rennpass: LAP ≈ 0 % (lateraler Zweitakt; Schwebephase erhöht die Konfidenz)
  Schritt : LAP 15–35 %, DF ≥ 60 %
  Tölt    : LAP 15–35 %, DF < 60 % (LAP < 22 % passig, > 28 % trabig – Literaturwert)
  Galopp  : Galopp-Fußfolge (timeseries.galopp_lead) in nicht-symmetrischen Zyklen
  sonst   : „Unbekannt“ (Muster nicht eindeutig) / „Nicht erkannt“ (kein Zyklus)

Seit dem Aufräumen (Review W7, Dez 2026) gibt es keinen zweiten Pfad mehr (alte
Peak-Erkennung, Korrelations-Fallback, v0.1-Bbox-Heuristik): Diese Pfade lieferten
abweichende Werte zum Scorer.

Geschwindigkeit: Schätzung aus Schrittlänge (Pixel) und Boxhöhe ≈ Stockmaß. Die Boxhöhe
ist NICHT die Widerristhöhe (Kopf, ggf. Reiter) – der Wert ist eine nicht validierte
Schätzung (SPEED_NOTE).
"""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .horse10_schema import FETLOCK_INDICES
from .timeseries import LEGS, build_hoof_series, galopp_lead, is_plausible, lap_of, strides


def _angle(p1: tuple, vertex: tuple, p2: tuple) -> float:
    """2D-Gelenkwinkel am vertex zwischen p1-vertex und vertex-p2 (Grad, 0–180).
    Akzeptiert (x,y) und (x,y,conf) – nur erste zwei Elemente werden genutzt."""
    v1 = np.array(p1[:2], dtype=float) - np.array(vertex[:2], dtype=float)
    v2 = np.array(p2[:2], dtype=float) - np.array(vertex[:2], dtype=float)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))))


@dataclass
class GaitResult:
    name: str
    confidence: float
    note: str = ""
    speed_ms: float | None = None
    """Geschätzte Geschwindigkeit (m/s) – nicht validiert, siehe SPEED_NOTE."""


# ── Konstanten ──────────────────────────────────────────────────────────────

# Tölt-Subklassifikation (Reynisson 2017, Literaturwert – keine FEIF-Norm)
LAP_PASSIG_UPPER = 0.22    # <22% = passiger Tölt (zu lateral)
LAP_CORRECT_UPPER = 0.28   # 22-28% = korrekter Tölt
LAP_TRABIG_LOWER = 0.28    # >28% = trabiger Tölt (zu diagonal)

SPEED_NOTE = "Schätzung aus Boxhöhe und Stockmaß – nicht validiert"

# Geschwindigkeits-Obergrenzen pro Gangart (m/s), großzügig aber physikalisch
GAIT_SPEED_MAX_MS: dict[str, float] = {
    "Schritt":  3.0,    # ~10,8 km/h
    "Tölt":    10.0,    # ~36 km/h (schneller Wettkampf-Tölt)
    "Trab":     8.0,    # ~28,8 km/h
    "Galopp":  12.0,    # ~43 km/h
    "Rennpass": 17.0,   # ~61 km/h
}


@dataclass
class _WindowMetrics:
    lap: float | None
    df: float | None
    susp: float | None
    n_good: int
    n_galopp: int
    n_complete: int
    speed_ms: float | None


class GaitDetector:
    """Live-Gangart aus der Huf-Zeitreihe eines gleitenden Fensters (siehe Modul-Docstring)."""

    TS_WINDOW_MS = 3000.0     # ≥ 3 Schrittzyklen bei Tölt (Zyklus ≈ 0,5–0,8 s)
    TS_RECOMPUTE_MS = 100.0   # Zeitreihe höchstens alle 100 ms Videozeit neu rechnen
    TS_MIN_STRIDES = 2        # plausible, vollständige Zyklen im Fenster

    MIN_FRAMES = 10           # bei REFERENCE_HZ, pro Instanz zeitlich skaliert
    REFERENCE_HZ = 30.0

    def __init__(
        self,
        fps: float = 30.0,
        vid_stride: int = 2,
        fetlock_indices: dict[str, int] | None = None,
        conf_threshold: float = 0.15,
        stockmass_cm: int | None = None,
    ) -> None:
        self.effective_fps = fps / vid_stride
        # Mindestlängen sind auf 30 Hz abgestimmt; bei höherer Rate auf gleiche Dauer skalieren
        # (Sprint 2, R2.1). Nur nach oben skalieren: unter 30 Hz bleiben sie Rauschschutz.
        k = max(1.0, self.effective_fps / self.REFERENCE_HZ)
        self.MIN_FRAMES = max(5, round(type(self).MIN_FRAMES * k))
        self.conf_threshold = conf_threshold
        self.stockmass_m: float | None = stockmass_cm / 100.0 if stockmass_cm is not None else None
        fi = fetlock_indices or FETLOCK_INDICES
        self._idx_lf      = fi["l_front"]
        self._idx_rf      = fi["r_front"]
        self._idx_lh      = fi["l_hind"]
        self._idx_rh      = fi["r_hind"]
        self._idx_hock_l  = fi.get("l_hock")
        self._idx_hock_r  = fi.get("r_hock")
        self._idx_carp_l  = fi.get("l_carpus")
        self._idx_carp_r  = fi.get("r_carpus")
        self._idx_elbow   = fi.get("elbow")
        self._frame_count = 0
        # Zeitreihen-Fenster: Zeit + bbox-relative Hufhöhe je Bein, NaN = unbekannt;
        # synchron dazu HL-x, Boxhöhe und Kameraschwenk (Geschwindigkeit)
        ts_len = int(self.effective_fps * self.TS_WINDOW_MS / 1000.0) + 2
        self._ts_t: deque[float] = deque(maxlen=ts_len)
        self._ts_y: dict[str, deque[float]] = {leg: deque(maxlen=ts_len) for leg in LEGS}
        self._ts_lh_x: deque[float] = deque(maxlen=ts_len)
        self._ts_bbox_h: deque[float] = deque(maxlen=ts_len)
        self._ts_bg_flow: deque[float] = deque(maxlen=ts_len)
        self._ts_cache: _WindowMetrics | None = None
        self._ts_cache_t = float("-inf")
        # Geschwindigkeits-Fallback (lineare Regression, ~2 s): cx, Boxhöhe, Kameraschwenk
        _traj_size = max(10, int(self.effective_fps * 2))
        self._traj_cx: deque[float] = deque(maxlen=_traj_size)
        self._traj_h: deque[float] = deque(maxlen=_traj_size)
        self._traj_bg_flow: deque[float] = deque(maxlen=_traj_size)

    def _kp_y(self, keypoints: list[tuple], idx: int, y1: int, h: int) -> float | None:
        """Bbox-relative Y-Koordinate eines Keypoints; None bei fehlendem Index/zu niedriger Konfidenz."""
        if idx >= len(keypoints):
            return None
        kp = keypoints[idx]
        conf = float(kp[2]) if len(kp) > 2 else 1.0
        if conf < self.conf_threshold:
            return None
        return (int(kp[1]) - y1) / h

    def _apply_anatomy_prior(self, kpts: list, bbox_h: float = 1.0, y_top: float = 0.0) -> list:
        """Anatomy-Prior: Fesselgelenk muss UNTER Karpalgelenk/Sprunggelenk liegen (y größer).

        REITER-OKKLUSION: Sitzt ein Reiter auf dem Pferd, kann das Reiterbein das
        Vorderbein des Pferds im Tölt-Ausschlag verdecken. Das Pose-Modell halluziniert dann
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
        t_ms: float | None = None,
    ) -> None:
        """Ein analysiertes Bild hinzufügen. t_ms = Zeitstempel aus dem Video (PTS);
        ohne Angabe Bildnummer / effektive fps."""
        x1, y1, x2, y2 = bbox
        h = max(1, y2 - y1)
        # Anatomy-Prior (inkl. Reiter-Okklusion)
        keypoints = self._apply_anatomy_prior(list(keypoints), bbox_h=float(h), y_top=float(y1))
        self._ts_t.append(float(t_ms) if t_ms is not None
                          else self._frame_count * 1000.0 / self.effective_fps)
        for leg, idx in (("HL", self._idx_lh), ("VL", self._idx_lf),
                         ("HR", self._idx_rh), ("VR", self._idx_rf)):
            val = self._kp_y(keypoints, idx, y1, h) if is_side_view else None
            self._ts_y[leg].append(float(val) if val is not None else float("nan"))
        lh_ok = is_side_view and self._kp_y(keypoints, self._idx_lh, y1, h) is not None
        self._ts_lh_x.append(float(keypoints[self._idx_lh][0]) if lh_ok else float("nan"))
        self._ts_bbox_h.append(float(h))
        self._ts_bg_flow.append(float(bg_flow_px))
        if is_side_view and h > 10:
            self._traj_cx.append(float(x1 + x2) / 2.0)
            self._traj_h.append(float(h))
            self._traj_bg_flow.append(bg_flow_px)
        self._frame_count += 1

    # ── Zeitreihe ───────────────────────────────────────────────────────────

    def _window_metrics(self) -> _WindowMetrics | None:
        """LAP/DF/Schwebephase/Zyklen (+ Schritt-Geschwindigkeit) aus dem aktuellen Fenster."""
        if not self._ts_t:
            return None
        now = self._ts_t[-1]
        if now - self._ts_cache_t < self.TS_RECOMPUTE_MS:
            return self._ts_cache
        self._ts_cache_t = now
        self._ts_cache = None
        frame_times = {i: t for i, t in enumerate(self._ts_t)}
        tracks = {
            leg: [{"frame": i, "y_norm": y} for i, y in enumerate(self._ts_y[leg]) if y == y]
            for leg in LEGS
        }
        if any(len(tracks[leg]) < self.MIN_FRAMES for leg in LEGS):
            return None
        series = build_hoof_series(tracks, frame_times=frame_times, fps=self.effective_fps)
        complete = [s for s in strides(series) if s.complete]
        good = [s for s in complete if is_plausible(s)]
        n_galopp = sum(1 for s in complete if galopp_lead(s) is not None)
        lap = df = susp = None
        if len(good) >= self.TS_MIN_STRIDES:
            laps = [v for v in (lap_of(s) for s in good) if v is not None]
            dfs = [v for v in (series.duty_factor(leg) for leg in LEGS) if v is not None]
            if laps and dfs:
                lap, df = float(np.median(laps)), float(np.mean(dfs))
                susp = series.suspension_ratio()
        self._ts_cache = _WindowMetrics(
            lap=lap, df=df, susp=susp, n_good=len(good), n_galopp=n_galopp,
            n_complete=len(complete), speed_ms=self._speed_from_strides(good or complete),
        )
        return self._ts_cache

    # ── Geschwindigkeitsschätzung (nicht validiert, SPEED_NOTE) ─────────────

    def _speed_from_strides(self, stride_list: list) -> float | None:
        """Geschwindigkeit = Schrittlänge / Schrittdauer (HL-Foot-On → HL-Foot-On).

        Schrittlänge in Pixeln (HL-x, um den Kameraschwenk korrigiert), in Meter über
        Boxhöhe ≈ Stockmaß – eine grobe Näherung (Kopf, Reiter in der Box)."""
        if self.stockmass_m is None or not stride_list:
            return None
        t = np.array(self._ts_t, dtype=float)
        x = np.array(self._ts_lh_x, dtype=float)
        bh = np.array(self._ts_bbox_h, dtype=float)
        bg = np.array(self._ts_bg_flow, dtype=float)
        lengths_m: list[float] = []
        durations_s: list[float] = []
        for s in stride_list:
            i0, i1 = int(np.argmin(np.abs(t - s.t_start))), int(np.argmin(np.abs(t - s.t_end)))
            if i1 <= i0 or not (np.isfinite(x[i0]) and np.isfinite(x[i1])):
                continue
            dx = abs((x[i1] - x[i0]) - float(np.sum(bg[i0:i1])))
            local_bh = float(np.median(bh[i0:i1 + 1]))
            if local_bh < 10 or dx < 5 or dx > local_bh * 3.0:
                continue
            lengths_m.append(dx / (local_bh / self.stockmass_m))
            durations_s.append(s.duration_ms / 1000.0)
        if not lengths_m:
            return None
        dur = float(np.median(durations_s))
        if dur < 0.15:
            return None
        return float(np.median(lengths_m)) / dur

    def _speed_linreg(self) -> float | None:
        """Fallback: lineare Regression über die Box-Mitte (~2 s), um Kameraschwenk korrigiert."""
        if self.stockmass_m is None:
            return None
        cx = np.array(self._traj_cx)
        bh = np.array(self._traj_h)
        min_pts = max(6, int(self.effective_fps * 0.5))
        if len(cx) < min_pts:
            return None
        bg = np.array(self._traj_bg_flow)
        cx_corrected = cx - np.cumsum(bg) if len(bg) == len(cx) else cx
        tt = np.arange(len(cx_corrected), dtype=float)
        slope, intercept = np.polyfit(tt, cx_corrected, 1)
        median_h = float(np.median(bh))
        if median_h < 10:
            return None
        speed = abs(slope) * self.effective_fps / (median_h / self.stockmass_m)
        cx_fit = slope * tt + intercept
        ss_res = float(np.sum((cx_corrected - cx_fit) ** 2))
        ss_tot = float(np.sum((cx_corrected - np.mean(cx_corrected)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
        return speed if r2 >= 0.10 else None

    def _compute_speed(self, gait: str, metrics: _WindowMetrics | None) -> float | None:
        speed = metrics.speed_ms if metrics is not None else None
        if speed is None:
            speed = self._speed_linreg()
        if speed is None or speed < 0.3 or speed > GAIT_SPEED_MAX_MS.get(gait, 17.0):
            return None
        return round(speed, 2)

    # ── Klassifikation ──────────────────────────────────────────────────────

    def detect(self) -> GaitResult:
        """Gangart des aktuellen Fensters + geschätzte Geschwindigkeit."""
        if self._frame_count < self.MIN_FRAMES:
            return GaitResult("---", 0.0, "Zu wenig Frames")
        metrics = self._window_metrics()
        result = self._classify(metrics)
        result.speed_ms = self._compute_speed(result.name, metrics)
        return result

    def _classify(self, m: _WindowMetrics | None) -> GaitResult:
        if m is None or m.n_complete == 0:
            return GaitResult("Nicht erkannt", 0.20, "Kein vollständiger Schrittzyklus im Fenster")
        if m.lap is not None and m.df is not None:
            lap, df, susp = m.lap, m.df, m.susp
            note = f"LAP={lap:.2f} DF={df:.2f} · {m.n_good} Zyklen (Zeitreihe)"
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
        # Galopp: Fußfolge HL → HR+VL → VR (bzw. gespiegelt) in mehreren Zyklen – diese
        # Zyklen sind nicht links/rechts-symmetrisch und fehlen deshalb oben.
        if m.n_galopp >= self.TS_MIN_STRIDES and m.n_galopp * 2 >= m.n_complete:
            return GaitResult("Galopp", 0.65,
                              f"Galopp-Fußfolge in {m.n_galopp}/{m.n_complete} Zyklen (Zeitreihe)")
        return GaitResult("Unbekannt", 0.28, "Muster nicht eindeutig")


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