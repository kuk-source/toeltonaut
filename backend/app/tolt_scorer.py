"""
Tölt-Scorer – FEIF-orientierte Bewertung mit transparentem Score-Breakdown.

WICHTIG: Dies ist eine EXPERIMENTELLE Analyse – kein offizieller FEIF-Befund.
Der Score ist eine automatische Schätzung auf Basis von Keypoint-Daten und
deckt nur 3 von 8 FEIF-Kriterien ab (Takt, Trittbewegung, Schwung).

Sprint 1 „Ehrliche Zahlen“ (12/2026):
- Datenbasis ist die gemeinsame Huf-Zeitreihe (app.timeseries): echte Zeitstempel,
  Lücken als NaN, adaptive Bodenlinie, Sub-Frame-Foot-On.
- Fehler werden pro Schrittzyklus (HL→HL) über Phasenabstände erkannt – höchstens
  ein Fehler je Typ und Zyklus, unabhängig von der Framerate.
- Jede Metrik trägt ihre Messunsicherheit: Ist die Zeitauflösung gröber als das
  Toleranzband, wird die Schwelle aufgeweitet statt Scheingenauigkeit zu liefern.
"""
from dataclasses import dataclass, field

import numpy as np

from .timeseries import (
    LEGS, HoofSeries, Stride, build_hoof_series, circular_distance, lap_of, strides,
)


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
    """Score-Breakdown für UI-Transparenz: {'basis': 7.0, 'takt_bonus': +2.0, 'trabeinlagen_abzug': -1.5, ...}"""
    confidence: float = 0.0
    """Gesamtkonfidenz der Analyse (0-1): Datenabdeckung × Zyklenzahl × Zeitauflösung."""
    rider_hint: str | None = None
    """Hinweis auf möglichen Reiter-Einfluss auf die Analyse."""
    lap_uncertainty: float | None = None
    """± Unsicherheit der LAP (Anteil) aus Zeitauflösung / Schrittdauer."""
    subclassification_certain: bool | None = None
    stride_count: int = 0
    implausible_strides: int = 0
    """Verworfene Zyklen mit physikalisch unmöglicher Fußfolge (vermutlich Keypoint-Verwechslung)."""
    sample_interval_ms: float | None = None
    suspension_ratio: float | None = None
    lap_reference: str | None = None


_DISCLAIMER = (
    "Experimentelle Analyse – kein offizieller FEIF-Befund. "
    "Ergebnis basiert auf automatisch erkannten Keypoints. "
    "Nur 3/8 FEIF-Kriterien werden gemessen (Takt, Tritt, Schwung)."
)

LAP_REFERENCE = (
    "Reynisson 2017 (MSc, LBHÍ), zit. in Sätter et al. 2023 – Literaturwert, keine FEIF-Norm"
)
LAP_PASSIG_UPPER = 0.22
LAP_CORRECT_UPPER = 0.28

_MIN_STRIDES = 2
# Zwei Foot-Ons gelten als gleichzeitig, wenn ihr Phasenabstand < 10 % des Zyklus ist
# (korrekter Tölt: 25 % Abstand zwischen aufeinanderfolgenden Fußungen).
_SIMULTANEOUS_PHASE = 0.10
# Takt unregelmäßig, wenn ein Beat-Intervall um mehr als 5 % des Zyklus + Messauflösung
# vom Ideal (25 %) abweicht. Die 5 % decken die natürliche Streuung korrekten Tölts ab
# (LAP 22–28 %); die Auflösung (Sample-Intervall / Zyklusdauer) kommt ADDITIV dazu, weil
# jedes Beat-Intervall die Differenz zweier quantisierter Zeitpunkte ist. Vorher galt
# max(5 %, Auflösung) → bei 30 Hz wurde Messrauschen als Taktfehler gezählt.
_IRREGULAR_PHASE = 0.05
# Links/rechts arbeiten bei symmetrischen Gangarten (Tölt, Trab, Pass, Schritt) im Gegentakt:
# HR fußt ~½ Zyklus nach HL, VR ~½ Zyklus nach VL. Weicht ein Zyklus um mehr als diese
# Toleranz ab, ist die Fußfolge physikalisch unmöglich (z. B. HL→VL→VR→HR) – typisch für
# ein falsch zugeordnetes verdecktes Bein. Solche Zyklen werden verworfen, nicht als
# Pass-/Trabeinlage gewertet.
_ANTIPHASE_TOL = 0.20

_DIAGONAL_PAIRS = (("VL", "HR"), ("VR", "HL"))
_LATERAL_PAIRS = (("VL", "HL"), ("VR", "HR"))

# Abzüge je betroffenem Zyklus, gedeckelt – sonst bestimmt die Videolänge die Note.
_TRAB_PER_STRIDE, _TRAB_CAP = 1.5, 5.0
_PASS_PER_STRIDE, _PASS_CAP = 0.8, 3.0
_IRREGULAR_PER_STRIDE, _IRREGULAR_CAP = 0.3, 2.0

# REITER-EFFEKT: Ein Reiter auf dem Pferd erhöht den Druck auf den Rücken,
# verkürzt die Trittlänge (→ höherer DF) und verringert die Schwungamplitude.
# Wir ziehen 0.03 vom DF ab (empirisch, nicht durch Literatur belegt).
RIDER_DF_CORRECTION = 0.03


def _feif_grade(score: float) -> str:
    clamped = max(0.0, min(10.0, score))
    rounded = round(clamped * 2) / 2
    return f"{rounded:.1f}"


def _subclassify(lap: float) -> str:
    if lap < LAP_PASSIG_UPPER:
        return "passig"
    if lap <= LAP_CORRECT_UPPER:
        return "correct"
    return "trabig"


def _resolution_factor(dt_ms: float | None) -> float:
    """1.0 bei ≥40 fps, fällt mit gröberer Zeitauflösung (15 fps ≈ 0.375)."""
    if not dt_ms:
        return 0.0
    return float(np.clip(25.0 / dt_ms, 0.0, 1.0))


def _too_few(reason: str, series: HoofSeries | None = None, implausible: int = 0) -> ToltScore:
    return ToltScore(
        score=0.0,
        feif_grade="–",
        errors=[],
        takt_regularity=0.0,
        beat_intervals=[],
        disclaimer=f"{reason} {_DISCLAIMER}",
        confidence=0.0,
        sample_interval_ms=series.sample_interval_ms if series else None,
        lap_reference=LAP_REFERENCE,
        implausible_strides=implausible,
    )


class ToltScorer:
    def score(
        self,
        tracks: dict[str, list],
        fps: float = 25.0,
        frame_times: dict[int, float | None] | None = None,
        exclude_frames: set[int] | None = None,
    ) -> ToltScore:
        """Bewertet Tölt aus Huf-Trajektorien.

        tracks         : {leg: [{"frame", "y_norm"}]} mit Original-frame_nr
        fps            : Video-Framerate bezogen auf frame_nr (Fallback ohne frame_times)
        frame_times    : {frame_nr: timestamp_ms} aller gespeicherten Frames
        exclude_frames : nicht auswertbare Frames (keine Seitenansicht, andere Gangart)
        """
        series = build_hoof_series(tracks, frame_times=frame_times, fps=fps,
                                   exclude_frames=exclude_frames)
        return self.score_series(series)

    def score_series(self, series: HoofSeries) -> ToltScore:
        all_strides = strides(series)
        complete_all = [s for s in all_strides if s.complete]
        complete = [s for s in complete_all if is_plausible(s)]
        implausible = len(complete_all) - len(complete)
        if len(complete) < _MIN_STRIDES:
            extra = f", {implausible} mit unmöglicher Fußfolge verworfen" if implausible else ""
            return _too_few(
                f"Zu wenige auswertbare Schrittzyklen ({len(complete)} < {_MIN_STRIDES}{extra}).", series,
                implausible,
            )

        dt = series.sample_interval_ms or 0.0
        median_stride = float(np.median([s.duration_ms for s in complete]))
        # Eine Sample-Periode als Anteil des Zyklus = Auflösungsgrenze jeder Phasenmessung
        phase_resolution = dt / median_stride if median_stride > 0 else 1.0

        # ── LAP ──────────────────────────────────────────────────────
        laps = [v for v in (lap_of(s) for s in complete) if v is not None]
        lap = float(np.median(laps)) if laps else None
        lap_uncertainty: float | None = None
        subclassification = _subclassify(lap) if lap is not None else None
        subclassification_certain = None
        if lap is not None:
            # Sub-Frame-Interpolation halbiert mindestens den Quantisierungsfehler;
            # Streuung über die Zyklen geht als ~95%-Fehler des Medians ein.
            spread = 2.0 * 1.25 * float(np.std(laps)) / np.sqrt(len(laps))
            lap_uncertainty = round(max(phase_resolution / 2.0, spread), 4)
            lo, hi = lap - lap_uncertainty, lap + lap_uncertainty
            subclassification_certain = not any(
                lo < b < hi for b in (LAP_PASSIG_UPPER, LAP_CORRECT_UPPER)
            )

        # ── DF / Schwebephase ────────────────────────────────────────
        df_vals = [v for v in (series.duty_factor(leg) for leg in LEGS) if v is not None]
        df = float(np.mean(df_vals)) if df_vals else None
        rider_adj_df = (df - RIDER_DF_CORRECTION) if df is not None else None
        suspension_ratio = series.suspension_ratio()

        # ── Fehler pro Schrittzyklus ─────────────────────────────────
        sim = max(_SIMULTANEOUS_PHASE, phase_resolution)
        irr_tol = _IRREGULAR_PHASE + phase_resolution
        errors: list[ToltError] = []
        trab_strides = pass_strides = irregular_strides = 0
        beat_intervals_ms: list[float] = []

        for s in complete:
            fr = (s.frame_start, s.frame_end)
            diag = [p for p in _DIAGONAL_PAIRS
                    if circular_distance(s.phase[p[0]], s.phase[p[1]]) < sim]
            lat = [p for p in _LATERAL_PAIRS
                   if circular_distance(s.phase[p[0]], s.phase[p[1]]) < sim]
            if diag:
                trab_strides += 1
                a, b = diag[0]
                errors.append(ToltError(
                    type="trabeinlage", severity="schwer", frame_range=fr,
                    description=f"Trabeinlage: {a}+{b} fußen gleichzeitig (Frame {fr[0]}–{fr[1]})",
                ))
            if lat:
                pass_strides += 1
                a, b = lat[0]
                errors.append(ToltError(
                    type="pass_einlage", severity="mittel", frame_range=fr,
                    description=f"Pass-Einlage: {a}+{b} fußen gleichzeitig (Frame {fr[0]}–{fr[1]})",
                ))

            beats = _beat_intervals(s)
            beat_intervals_ms.extend(beats)
            dev = max(abs(b / s.duration_ms - 0.25) for b in beats)
            if not diag and not lat and dev > irr_tol:
                irregular_strides += 1
                errors.append(ToltError(
                    type="unregelmaessiger_takt", severity="leicht", frame_range=fr,
                    description=(
                        f"Unregelmäßiger Takt: Beat-Abstand weicht um {dev * 100:.0f} % des "
                        f"Schrittzyklus vom gleichmäßigen Viertakt ab (Frame {fr[0]}–{fr[1]})"
                    ),
                ))

        if len(beat_intervals_ms) >= 2:
            arr_iv = np.array(beat_intervals_ms)
            mean_iv = float(np.mean(arr_iv))
            cv = float(np.std(arr_iv)) / mean_iv if mean_iv > 0 else 1.0
            takt_regularity = float(np.clip(1.0 - cv / 0.5, 0.0, 1.0))
        else:
            takt_regularity = 0.0

        # ── Transparenter Score-Breakdown ────────────────────────────
        takt_bonus = takt_regularity * 2.0
        trab_abzug = min(trab_strides * _TRAB_PER_STRIDE, _TRAB_CAP)
        pass_abzug = min(pass_strides * _PASS_PER_STRIDE, _PASS_CAP)
        takt_abzug = min(irregular_strides * _IRREGULAR_PER_STRIDE, _IRREGULAR_CAP)
        breakdown: dict[str, float] = {
            "basis": 7.0,
            "takt_bonus": round(takt_bonus, 2),
            "trabeinlagen_abzug": -round(trab_abzug, 2),
            "passeinlagen_abzug": -round(pass_abzug, 2),
            "taktfehler_abzug": -round(takt_abzug, 2),
        }
        score = float(np.clip(7.0 + takt_bonus - trab_abzug - pass_abzug - takt_abzug, 0.0, 10.0))

        confidence = (
            series.coverage()
            * min(1.0, len(complete) / 6.0)
            * (0.4 + 0.6 * _resolution_factor(dt))
            * (len(complete) / len(complete_all))  # Anteil plausibler Zyklen
        )

        rider_hint = None
        if subclassification == "passig" and rider_adj_df is not None and rider_adj_df > 0.45:
            rider_hint = (
                "Bei 'passig'em Tölt (LAP<22%) mit hohem DF (>45%) kann der "
                "Reiter die laterale Tendenz verstärken – bitte mit bloßem Auge prüfen."
            )
        elif df is not None and rider_adj_df is not None:
            rider_hint = f"DF korrigiert (Reiter-Einfluss: −{df - rider_adj_df:.2f})"

        return ToltScore(
            score=round(score, 2),
            feif_grade=_feif_grade(score),
            errors=errors,
            takt_regularity=round(takt_regularity, 4),
            beat_intervals=beat_intervals_ms,
            disclaimer=_DISCLAIMER,
            lap=round(lap, 4) if lap is not None else None,
            df=round(rider_adj_df, 4) if rider_adj_df is not None else None,
            subclassification=subclassification,
            score_breakdown=breakdown,
            confidence=round(float(confidence), 2),
            rider_hint=rider_hint,
            lap_uncertainty=lap_uncertainty,
            subclassification_certain=subclassification_certain,
            stride_count=len(complete),
            implausible_strides=implausible,
            sample_interval_ms=round(dt, 2) if dt else None,
            suspension_ratio=round(suspension_ratio, 4) if suspension_ratio is not None else None,
            lap_reference=LAP_REFERENCE,
        )


def is_plausible(s: Stride) -> bool:
    """Links/rechts im Gegentakt (siehe _ANTIPHASE_TOL)? Nur für vollständige Zyklen."""
    hr, vl, vr = s.phase["HR"], s.phase["VL"], s.phase["VR"]
    return (
        circular_distance(hr, 0.5) <= _ANTIPHASE_TOL
        and circular_distance(vr - vl, 0.5) <= _ANTIPHASE_TOL
    )


def _beat_intervals(s: Stride) -> list[float]:
    """Die 4 Beat-Abstände eines Zyklus (ms): sortierte Foot-Ons + nächster HL."""
    times = sorted(t for t in s.on_times.values() if t is not None)
    times.append(s.t_end)
    return [b - a for a, b in zip(times, times[1:])]
