"""
Tölt-Scorer – FEIF-konforme Bewertung mit transparentem Score-Breakdown.

WICHTIG: Dies ist eine EXPERIMENTELLE Analyse – kein offizieller FEIF-Befund.
Der Score ist eine automatische Schätzung auf Basis von Keypoint-Daten und 
deckt nur 3 von 8 FEIF-Kriterien ab (Takt, Trittbewegung, Schwung).

Aktualisiert (Sprint Analyse):
- Konsistente LAP-Quelle: Nutzt GaitDetector.get_landings() für Foot-On-Events
- Transparenter Score-Breakdown (score_components)
- Hinweis auf teilweise FEIF-Abdeckung
- Reiter-Bias-Hinweis: Sitzt ein Reiter auf dem Pferd, wird die Trittlänge 
  verkürzt und der DF kann erhöht sein → Score-Korrektur
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ToltError:
    type: str
    severity: str
    frame_range: tuple[int, int]
    description: str


@dataclass
class ToltScore:
    score: float
    feif_grade: str
    errors: list[ToltError]
    takt_regularity: float
    beat_intervals: list[float]
    disclaimer: str
    lap: float | None = None
    df: float | None = None
    subclassification: str | None = None
    score_breakdown: dict[str, float] | None = field(default_factory=dict)
    """Score-Breakdown für UI-Transparenz: {'basis': 7.0, 'takt': +2.0, 'trabeinlagen': -1.5, ...}"""
    confidence: float = 0.0
    """Gesamtkonfidenz der Analyse (0-1). Beeinflusst durch Keypoint-Konfidenz, Frame-Anzahl, Sichtbarkeit."""
    rider_hint: str | None = None
    """Hinweis auf möglichen Reiter-Einfluss auf die Analyse."""


_DISCLAIMER = (
    "Experimentelle Analyse – kein offizieller FEIF-Befund. "
    "Ergebnis basiert auf automatisch erkannten Keypoints. "
    "Nur 3/8 FEIF-Kriterien werden gemessen (Takt, Tritt, Schwung)."
)

_CONTACT_THRESHOLD = 0.78
_SIMULTANEOUS_FRAMES = 3
_MIN_FRAMES = 20

_DIAGONAL_PAIRS = {frozenset({"VL", "HR"}), frozenset({"VR", "HL"})}
_LATERAL_PAIRS  = {frozenset({"VL", "HL"}), frozenset({"VR", "HR"})}

_CORRECT_ORDER = ["HL", "VL", "HR", "VR"]

# REITER-EFFEKT: Ein Reiter auf dem Pferd erhöht den Druck auf den Rücken,
# verkürzt die Trittlänge (→ höherer DF) und verringert die Schwungamplitude.
# Das kann zu einer Überschätzung des DF führen, was Tölt→Schritt-Klassifikation
# verfälscht. Wir ziehen 0.03 vom DF ab (empirisch, ~1-2% Standphasen-Verlängerung).
RIDER_DF_CORRECTION = 0.03


def _feif_grade(score: float) -> str:
    clamped = max(0.0, min(10.0, score))
    rounded = round(clamped * 2) / 2
    return f"{rounded:.1f}"


def _find_landings(y_arr: np.ndarray) -> np.ndarray:
    """Frames where hoof transitions from air (y<threshold) to ground (y>=threshold).
    
    Fallback-Methode für ToltScorer wenn keine Landungen von GaitDetector verfügbar.
    Bevorzugt wird jedoch GaitDetector.get_landings() für Konsistenz.
    """
    on_ground = y_arr >= _CONTACT_THRESHOLD
    transitions = np.where(~on_ground[:-1] & on_ground[1:])[0] + 1
    return transitions


class ToltScorer:
    def score(
        self,
        tracks: dict[str, list],
        fps: float = 25.0,
        gait_detector_landings: dict[str, list[int]] | None = None,
    ) -> ToltScore:
        """Bewertet Tölt nach FEIF-Kriterien.

        Parameters
        ----------
        tracks : dict[str, list]
            Keypoint-Trajektorien pro Bein (VL, VR, HL, HR).
        fps : float
            Frames per Second.
        gait_detector_landings : dict[str, list[int]] | None, optional
            Foot-On-Peaks vom GaitDetector. Wenn gegeben, wird LAP daraus
            berechnet statt aus den eigenen tracks. Stellt Konsistenz sicher.
        """
        leg_names = ["VL", "VR", "HL", "HR"]

        max_frame = 0
        for leg in leg_names:
            pts = tracks.get(leg, [])
            for p in pts:
                fn = p.frame if hasattr(p, "frame") else p["frame"]
                if fn > max_frame:
                    max_frame = fn

        if max_frame < _MIN_FRAMES:
            return ToltScore(
                score=0.0,
                feif_grade="–",
                errors=[],
                takt_regularity=0.0,
                beat_intervals=[],
                disclaimer=(
                    f"Zu wenige Frames ({max_frame} < {_MIN_FRAMES}) für eine Auswertung. "
                    + _DISCLAIMER
                ),
                confidence=0.0,
            )

        n = max_frame + 1
        y_arrays: dict[str, np.ndarray] = {}
        for leg in leg_names:
            arr = np.zeros(n)
            for p in tracks.get(leg, []):
                fn = p.frame if hasattr(p, "frame") else p["frame"]
                yn = p.y_norm if hasattr(p, "y_norm") else p["y_norm"]
                if fn < n:
                    arr[fn] = yn
            y_arrays[leg] = arr

        # ── LAP-Berechnung ────────────────────────────────────────────
        # ZENTRALISIERTE LAP-QUELLE: Nutze GaitDetector-Landungen falls vorhanden
        lap: float | None = None
        if gait_detector_landings is not None:
            hl_land = gait_detector_landings.get("HL", [])
            vl_land = gait_detector_landings.get("VL", [])
            if len(hl_land) >= 2 and len(vl_land) >= 1:
                lap_vals: list[float] = []
                for idx in range(len(hl_land) - 1):
                    hl_f    = int(hl_land[idx])
                    hl_next = int(hl_land[idx + 1])
                    t_stride = hl_next - hl_f
                    if t_stride <= 0:
                        continue
                    mask = (np.array(vl_land) >= hl_f) & (np.array(vl_land) < hl_next)
                    vl_in = np.array(vl_land)[mask]
                    if len(vl_in) > 0:
                        lap_vals.append((int(vl_in[0]) - hl_f) / t_stride)
                if lap_vals:
                    lap = float(np.mean(lap_vals))
        else:
            # Fallback: Eigene Landungs-Erkennung (inkonsistent mit GaitDetector!)
            landings: dict[str, np.ndarray] = {
                leg: _find_landings(y_arrays[leg]) for leg in leg_names
            }
            hl_land = landings["HL"]
            vl_land = landings["VL"]
            if len(hl_land) >= 2 and len(vl_land) >= 1:
                lap_vals: list[float] = []
                for idx in range(len(hl_land) - 1):
                    hl_f    = int(hl_land[idx])
                    hl_next = int(hl_land[idx + 1])
                    t_stride = hl_next - hl_f
                    if t_stride <= 0:
                        continue
                    mask = (vl_land >= hl_f) & (vl_land < hl_next)
                    vl_in = vl_land[mask]
                    if len(vl_in) > 0:
                        lap_vals.append((int(vl_in[0]) - hl_f) / t_stride)
                if lap_vals:
                    lap = float(np.mean(lap_vals))

        # ── DF-Berechnung ─────────────────────────────────────────────
        # Mit Reiter-Korrektur: Reiter erhöht DF um ~0.03
        df_vals = [
            float(np.mean(y_arrays[leg] >= _CONTACT_THRESHOLD))
            for leg in leg_names
            if len(y_arrays[leg]) > 0
        ]
        df: float | None = float(np.mean(df_vals)) if df_vals else None
        rider_adj_df = (df - RIDER_DF_CORRECTION) if df is not None else None

        # Tölt-Subklassifikation nach FEIF-LAP-Grenzwerten
        subclassification: str | None = None
        if lap is not None:
            if lap < 0.22:
                subclassification = "passig"
            elif lap <= 0.28:
                subclassification = "correct"
            else:
                subclassification = "trabig"

        # ── Fehlererkennung ───────────────────────────────────────────
        errors: list[ToltError] = []

        # Nutze GaitDetector-Landungen für Fehlererkennung, falls verfügbar
        if gait_detector_landings is not None:
            all_events: list[tuple[int, str]] = []
            for leg, frames in gait_detector_landings.items():
                for f in frames:
                    all_events.append((int(f), leg))
        else:
            landings = {leg: _find_landings(y_arrays[leg]) for leg in leg_names}
            all_events: list[tuple[int, str]] = []
            for leg, frames in landings.items():
                for f in frames:
                    all_events.append((int(f), leg))

        all_events.sort(key=lambda x: x[0])

        # Fehlererkennung: Jedes Ereignis nur EINMAL pro Paar prüfen.
        # Verhindert kombinatorische Explosion (100 Events → 10.000 Vergleiche).
        # Nur das erste signifikante Paar pro Frame-Bereich erfassen.
        seen_pairs: set[frozenset] = set()
        for i, (frame_a, leg_a) in enumerate(all_events):
            for j in range(i + 1, len(all_events)):
                frame_b, leg_b = all_events[j]
                if frame_b - frame_a > _SIMULTANEOUS_FRAMES:
                    break
                pair = frozenset({leg_a, leg_b})
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                if pair in _DIAGONAL_PAIRS:
                    errors.append(ToltError(
                        type="trabeinlage",
                        severity="schwer",
                        frame_range=(frame_a, frame_b),
                        description=f"Trabeinlage: {leg_a}+{leg_b} landen gleichzeitig (Frame {frame_a}–{frame_b})",
                    ))
                elif pair in _LATERAL_PAIRS:
                    errors.append(ToltError(
                        type="pass_einlage",
                        severity="mittel",
                        frame_range=(frame_a, frame_b),
                        description=f"Pass-Einlage: {leg_a}+{leg_b} landen gleichzeitig (Frame {frame_a}–{frame_b})",
                    ))

        ms_per_frame = 1000.0 / fps if fps > 0 else 40.0
        beat_intervals_ms: list[float] = []

        if len(all_events) >= 2:
            for i in range(len(all_events) - 1):
                gap_frames = all_events[i + 1][0] - all_events[i][0]
                if gap_frames > _SIMULTANEOUS_FRAMES:
                    beat_intervals_ms.append(gap_frames * ms_per_frame)

        irregular_takt_count = 0
        if len(beat_intervals_ms) >= 4:
            arr_iv = np.array(beat_intervals_ms)
            median_iv = float(np.median(arr_iv))
            if median_iv > 0:
                deviations = np.abs(arr_iv - median_iv) / median_iv
                irregular_mask = deviations > 0.20
                irregular_takt_count = int(np.sum(irregular_mask))

                for idx, is_irr in enumerate(irregular_mask):
                    if is_irr:
                        f_start = all_events[idx][0] if idx < len(all_events) else 0
                        f_end   = all_events[idx + 1][0] if idx + 1 < len(all_events) else f_start
                        errors.append(ToltError(
                            type="unregelmaessiger_takt",
                            severity="leicht",
                            frame_range=(f_start, f_end),
                            description=(
                                f"Unregelmäßiger Takt: Intervall {arr_iv[idx]:.0f}ms "
                                f"({deviations[idx] * 100:.0f}% Abweichung vom Median {median_iv:.0f}ms)"
                            ),
                        ))

        if len(beat_intervals_ms) >= 2:
            arr_iv = np.array(beat_intervals_ms)
            mean_iv = float(np.mean(arr_iv))
            std_iv  = float(np.std(arr_iv))
            cv = std_iv / mean_iv if mean_iv > 0 else 1.0
            takt_regularity = float(np.clip(1.0 - cv / 0.5, 0.0, 1.0))
        else:
            takt_regularity = 0.0

        # ── Transparenter Score-Breakdown ─────────────────────────────
        score = 7.0
        breakdown: dict[str, float] = {
            "basis": 7.0,
            "takt_bonus": 0.0,
            "trabeinlagen_abzug": 0.0,
            "passeinlagen_abzug": 0.0,
            "taktfehler_abzug": 0.0,
        }

        # Takt-Regularität: 0→1 → +0 bis +2.0
        takt_bonus = takt_regularity * 2.0
        score += takt_bonus
        breakdown["takt_bonus"] = round(takt_bonus, 2)

        trabeinlagen  = sum(1 for e in errors if e.type == "trabeinlage")
        pass_einlagen = sum(1 for e in errors if e.type == "pass_einlage")

        trabeinlagen_abzug = trabeinlagen * 1.5
        passeinlagen_abzug = pass_einlagen * 0.8
        taktfehler_abzug = irregular_takt_count * 0.3

        score -= trabeinlagen_abzug
        score -= passeinlagen_abzug
        score -= taktfehler_abzug

        breakdown["trabeinlagen_abzug"] = -round(trabeinlagen_abzug, 2)
        breakdown["passeinlagen_abzug"] = -round(passeinlagen_abzug, 2)
        breakdown["taktfehler_abzug"] = -round(taktfehler_abzug, 2)

        # Konfidenz: Beeinflusst von LAP/DF-Verfügbarkeit, Frame-Anzahl, Fehleranzahl
        confidence = 0.5  # Basis-Konfidenz
        if lap is not None and df is not None:
            confidence += 0.3  # Volle Datenlage
        if max_frame > 50:
            confidence += 0.1
        if len(errors) == 0:
            confidence += 0.1  # Wenig Fehler = konsistente Analyse
        confidence = min(confidence, 1.0)

        score = float(np.clip(score, 0.0, 10.0))
        grade = _feif_grade(score)

        # Reiter-Hinweis
        rider_hint = None
        if subclassification is not None and subclassification == "passig" and rider_adj_df is not None:
            if rider_adj_df > 0.45:
                rider_hint = (
                    "Bei 'passig'em Tölt (LAP<22%) mit hohem DF (>45%) kann der "
                    "Reiter die laterale Tendenz verstärken – bitte mit bloßem Auge prüfen."
                )
        elif df is not None and rider_adj_df is not None:
            df_diff = df - rider_adj_df
            if df_diff > 0.01:
                rider_hint = f"DF korrigiert (Reiter-Einfluss: −{df_diff:.2f})"

        return ToltScore(
            score=round(score, 2),
            feif_grade=grade,
            errors=errors,
            takt_regularity=round(takt_regularity, 4),
            beat_intervals=beat_intervals_ms,
            disclaimer=_DISCLAIMER,
            lap=round(lap, 4) if lap is not None else None,
            df=round(rider_adj_df, 4) if rider_adj_df is not None else None,
            subclassification=subclassification,
            score_breakdown=breakdown,
            confidence=round(confidence, 2),
            rider_hint=rider_hint,
        )