"""
Rennpass-Scorer – Analyse der Lateralsynchronizität und Schwebephase.

WICHTIG: Dies ist eine EXPERIMENTELLE Analyse – kein offizieller FEIF-Befund.
Der Score basiert auf automatisch erkannten Keypoints.

Sprint 1 „Ehrliche Zahlen“ (12/2026):
- Datenbasis ist die gemeinsame Huf-Zeitreihe (app.timeseries).
- Schwebephase wird direkt gemessen: Zeitpunkte, an denen kein Huf Bodenkontakt hat.
- Lateraler Versatz in ms wird nur bewertet, wenn die Zeitauflösung feiner als die
  Versatz-Schwelle ist – sonst Hinweis statt Scheingenauigkeit.

Sprint 5 / R5.1 (12/2026):
- Gangart-Prüfung: Laufen in weniger als MIN_PASS_SHARE der Zyklen beide lateralen Paare
  gemeinsam, wird KEINE Note vergeben („kein Rennpass erkannt“). Vorher startete jede
  Bewertung bei 7,0 – ein Tölt-Video (LAP 23 %) bekam so 7,5.
- Einzelne Zyklen ohne Pass im Pass-Abschnitt = „aus der Gangart gefallen“ (FEIF: 1–3 Punkte).
- Zyklen mit unmöglicher Fußfolge werden wie beim Tölt verworfen (timeseries.is_plausible).
"""
from dataclasses import dataclass, field

import numpy as np

from .timeseries import (
    HoofSeries, build_hoof_series, circular_distance, is_plausible, lap_of, strides,
)


@dataclass
class RennpassError:
    type: str
    severity: str
    frame_range: tuple[int, int]
    description: str


@dataclass
class RennpassScore:
    score: float
    feif_grade: str
    errors: list[RennpassError]
    lateral_sync: float
    suspension_detected: bool
    stride_count: int
    disclaimer: str
    score_breakdown: dict[str, float] | None = field(default_factory=dict)
    """Transparenter Score-Breakdown: {'basis': 7.0, 'sync_bonus': +2.0, ...}"""
    data_coverage: float = 0.0
    """Datenabdeckung (0-1): bekannte Samples × Zyklenzahl × Zeitauflösung × Anteil
    plausibler Zyklen. Kein Maß für die Messgüte der Keypoints (analog ToltScore)."""
    rider_hint: str | None = None
    """Hinweis auf möglichen Reiter-Einfluss."""
    offset_measurable: bool | None = None
    lateral_offset_ms_median: float | None = None
    suspension_ratio: float | None = None
    sample_interval_ms: float | None = None
    pass_detected: bool | None = None
    """False = Fußfolge ist kein Rennpass (z. B. Tölt/Trab) → keine Note."""
    pass_share: float | None = None
    """Anteil der Zyklen, in denen beide lateralen Paare gemeinsam fußen."""
    lap: float | None = None
    """Median-LAP (Rennpass ≈ 0, Tölt ≈ 0,25, Trab ≈ 0,5)."""
    implausible_strides: int = 0

    @property
    def confidence(self) -> float:
        """Veralteter Name für data_coverage (Rückwärtskompatibilität)."""
        return self.data_coverage


_DISCLAIMER = (
    "Experimentelle Analyse – kein offizieller FEIF-Befund. "
    "Ergebnis basiert auf automatisch erkannten Keypoints."
)

_MIN_STRIDES = 2
# Laterales Paar gilt als „gemeinsam fußend“, wenn der Phasenabstand < 15 % des Zyklus ist.
_LATERAL_PHASE = 0.15
# Diagonale Fußung innerhalb 10 % des Zyklus → Sequenzfehler (Trab-/Galopp-Anteil).
_DIAGONAL_PHASE = 0.10
# Sichtbarer lateraler Versatz – Schwelle in der Literatur NICHT belegt, daher konfigurierbar.
VERSATZ_THRESHOLD_MS = 20.0
VERSATZ_SEVERE_MS = 40.0

_LATERAL_PAIRS = (("VL", "HL"), ("VR", "HR"))
_DIAGONAL_PAIRS = (("VL", "HR"), ("VR", "HL"))

# Mindestens dieser Anteil der Zyklen muss lateral sein, sonst wird kein Rennpass bewertet.
MIN_PASS_SHARE = 0.5

_VERSATZ_PER_STRIDE, _VERSATZ_CAP = 0.8, 3.0
# FEIF: Aus der Gangart fallen kostet 1–3 Punkte.
_AUS_GANGART_PER_STRIDE, _AUS_GANGART_CAP = 1.0, 3.0
_SEQUENZ_PER_STRIDE, _SEQUENZ_CAP = 1.5, 5.0


def _feif_grade(score: float) -> str:
    clamped = max(0.0, min(10.0, score))
    rounded = round(clamped * 2) / 2
    return f"{rounded:.1f}"


class RennpassScorer:
    def score(
        self,
        tracks: dict[str, list],
        fps: float = 25.0,
        frame_times: dict[int, float | None] | None = None,
        exclude_frames: set[int] | None = None,
    ) -> RennpassScore:
        """Bewertet Rennpass aus Huf-Trajektorien (Parameter wie ToltScorer.score)."""
        series = build_hoof_series(tracks, frame_times=frame_times, fps=fps,
                                   exclude_frames=exclude_frames)
        return self.score_series(series)

    def score_series(self, series: HoofSeries) -> RennpassScore:
        dt = series.sample_interval_ms
        offset_measurable = dt is not None and dt <= VERSATZ_THRESHOLD_MS
        complete_all = [s for s in strides(series) if s.complete]
        complete = [s for s in complete_all if is_plausible(s)]
        implausible = len(complete_all) - len(complete)

        if len(complete) < _MIN_STRIDES:
            return RennpassScore(
                score=0.0,
                feif_grade="–",
                errors=[],
                lateral_sync=0.0,
                suspension_detected=False,
                stride_count=len(complete),
                disclaimer=(
                    f"Zu wenige auswertbare Schrittzyklen ({len(complete)} < {_MIN_STRIDES}). "
                    + _DISCLAIMER
                ),
                data_coverage=0.0,
                offset_measurable=offset_measurable,
                sample_interval_ms=round(dt, 2) if dt else None,
                implausible_strides=implausible,
            )

        def is_pass(s) -> bool:
            return all(circular_distance(s.phase[a], s.phase[b]) < _LATERAL_PHASE
                       for a, b in _LATERAL_PAIRS)

        pass_flags = [is_pass(s) for s in complete]
        pass_share = sum(pass_flags) / len(complete)
        laps = [v for v in (lap_of(s) for s in complete) if v is not None]
        lap = float(np.median(laps)) if laps else None

        if pass_share < MIN_PASS_SHARE:
            lap_txt = f"Median-LAP {lap * 100:.0f} %" if lap is not None else "LAP unbekannt"
            return RennpassScore(
                score=0.0,
                feif_grade="–",
                errors=[RennpassError(
                    type="kein_rennpass",
                    severity="schwer",
                    frame_range=(complete[0].frame_start, complete[-1].frame_end),
                    description=(
                        f"Kein Rennpass erkannt: nur {sum(pass_flags)} von {len(complete)} "
                        f"Zyklen mit gemeinsam fußenden lateralen Beinpaaren ({lap_txt}; "
                        f"Rennpass ≈ 0 %, Tölt ≈ 25 %, Trab ≈ 50 %)."
                    ),
                )],
                lateral_sync=round(pass_share, 4),
                suspension_detected=False,
                stride_count=len(complete),
                disclaimer="Keine Rennpass-Bewertung – die Fußfolge entspricht nicht dem Rennpass. "
                           + _DISCLAIMER,
                data_coverage=0.0,
                offset_measurable=offset_measurable,
                sample_interval_ms=round(dt, 2) if dt else None,
                pass_detected=False,
                pass_share=round(pass_share, 4),
                lap=round(lap, 4) if lap is not None else None,
                implausible_strides=implausible,
            )

        errors: list[RennpassError] = []
        pairs_total = pairs_matched = 0
        versatz_strides = sequenz_strides = aus_gangart_strides = 0
        offsets_ms: list[float] = []

        for s, passing in zip(complete, pass_flags):
            fr = (s.frame_start, s.frame_end)
            stride_offsets: list[tuple[str, str, float]] = []
            for a, b in _LATERAL_PAIRS:
                pairs_total += 1
                d = circular_distance(s.phase[a], s.phase[b])
                if d < _LATERAL_PHASE:
                    pairs_matched += 1
                    stride_offsets.append((a, b, d * s.duration_ms))
            offsets_ms.extend(o for _, _, o in stride_offsets)

            if offset_measurable and stride_offsets:
                a, b, worst = max(stride_offsets, key=lambda x: x[2])
                if worst > VERSATZ_THRESHOLD_MS:
                    versatz_strides += 1
                    errors.append(RennpassError(
                        type="lateraler_versatz",
                        severity="schwer" if worst > VERSATZ_SEVERE_MS else "mittel",
                        frame_range=fr,
                        description=(
                            f"Lateraler Versatz: {a}+{b} fußen {worst:.0f} ms "
                            f"auseinander (Frame {fr[0]}–{fr[1]})"
                        ),
                    ))

            diag = [p for p in _DIAGONAL_PAIRS
                    if circular_distance(s.phase[p[0]], s.phase[p[1]]) < _DIAGONAL_PHASE]
            if diag:
                sequenz_strides += 1
                a, b = diag[0]
                errors.append(RennpassError(
                    type="sequenz_fehler", severity="schwer", frame_range=fr,
                    description=(
                        f"Sequenz-Fehler: {a} fußt diagonal mit {b} statt lateral "
                        f"(Frame {fr[0]}–{fr[1]})"
                    ),
                ))
            elif not passing:
                aus_gangart_strides += 1
                errors.append(RennpassError(
                    type="aus_der_gangart", severity="mittel", frame_range=fr,
                    description=(
                        f"Aus der Gangart: laterale Beinpaare fußen nicht gemeinsam "
                        f"(LAP {lap_of(s) * 100:.0f} %, Frame {fr[0]}–{fr[1]})"
                    ),
                ))

        lateral_sync = pairs_matched / pairs_total if pairs_total else 0.0
        aus_gangart_abzug = min(aus_gangart_strides * _AUS_GANGART_PER_STRIDE, _AUS_GANGART_CAP)
        suspension_ratio = series.suspension_ratio()
        suspension_detected = bool(suspension_ratio and suspension_ratio > 0.0)

        if not suspension_detected:
            errors.append(RennpassError(
                type="keine_schwebephase",
                severity="mittel",
                frame_range=(int(series.frame_nr[0]), int(series.frame_nr[-1])),
                description="Keine Schwebephase erkannt – alle 4 Hufe waren in keinem "
                            "ausgewerteten Frame gleichzeitig in der Luft.",
            ))

        # ── Transparenter Score-Breakdown ────────────────────────────
        sync_bonus = lateral_sync * 2.5
        suspension_bonus = 0.5 if suspension_detected else -0.5
        versatz_abzug = min(versatz_strides * _VERSATZ_PER_STRIDE, _VERSATZ_CAP)
        sequenz_abzug = min(sequenz_strides * _SEQUENZ_PER_STRIDE, _SEQUENZ_CAP)
        breakdown: dict[str, float] = {
            "basis": 7.0,
            "sync_bonus": round(sync_bonus, 2),
            "suspension_bonus": suspension_bonus,
            "versatz_abzug": -round(versatz_abzug, 2),
            "sequenz_abzug": -round(sequenz_abzug, 2),
            "aus_der_gangart_abzug": -round(aus_gangart_abzug, 2),
        }
        score = float(np.clip(
            7.0 + sync_bonus + suspension_bonus - versatz_abzug - sequenz_abzug - aus_gangart_abzug,
            0.0, 10.0,
        ))

        res = float(np.clip(VERSATZ_THRESHOLD_MS / dt, 0.0, 1.0)) if dt else 0.0
        data_coverage = (
            series.coverage() * min(1.0, len(complete) / 6.0) * (0.4 + 0.6 * res)
            * (len(complete) / len(complete_all))
        )

        rider_hint = None
        if not suspension_detected:
            if dt and dt > 30.0:
                rider_hint = (
                    f"Keine Schwebephase erkannt – bei {dt:.0f} ms Zeitauflösung kann eine "
                    "kurze Flugphase zwischen zwei Frames liegen. Für Rennpass ≥120 fps empfohlen."
                )
            else:
                rider_hint = (
                    "Keine Schwebephase erkannt – das kann am Reitergewicht liegen, "
                    "das die Flugphase verkürzt. Bitte visuell prüfen."
                )

        return RennpassScore(
            score=round(score, 2),
            feif_grade=_feif_grade(score),
            errors=errors,
            lateral_sync=round(lateral_sync, 4),
            suspension_detected=suspension_detected,
            stride_count=len(complete),
            disclaimer=_DISCLAIMER,
            score_breakdown=breakdown,
            data_coverage=round(float(data_coverage), 2),
            rider_hint=rider_hint,
            offset_measurable=offset_measurable,
            lateral_offset_ms_median=round(float(np.median(offsets_ms)), 1) if offsets_ms else None,
            suspension_ratio=round(suspension_ratio, 4) if suspension_ratio is not None else None,
            sample_interval_ms=round(dt, 2) if dt else None,
            pass_detected=True,
            pass_share=round(pass_share, 4),
            lap=round(lap, 4) if lap is not None else None,
            implausible_strides=implausible,
        )
