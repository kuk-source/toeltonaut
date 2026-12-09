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

from .disciplines import OUT_OF_GAIT_CAP
from .timeseries import (
    GALOPP_DIAGONAL_PHASE, LEGS, HoofSeries, Stride, build_hoof_series, circular_distance,
    galopp_lead, is_plausible, lap_of, strides,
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
    out_of_gait: list[dict] = field(default_factory=list)
    """R4.1: Abschnitte mit ≥2 aufeinanderfolgenden Trab-/Pass-/Galopp-Zyklen.
    kind: 'trab' | 'pass' | 'galopp'; lead ('rechts'/'links') nur bei Galopp."""
    galopp_strides: int = 0
    """Zyklen in Galopp-Episoden (nicht mehr als unplausibel gezählt)."""
    score_cap: float | None = None
    """FEIF-Notenobergrenze, falls das Pferd aus der Gangart gefallen ist."""
    score_cap_reason: str | None = None
    lap_tempo: dict | None = None
    """R4.2: LAP je Zyklus über der Schrittfrequenz (Tempo-Näherung) + Trend."""
    stance: dict | None = None
    """R4.3: Standphase Hinterhand vs. Vorhand (Qualitätsmerkmal im langsamen Tölt)."""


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
# Takt unregelmäßig, wenn ein Beat-Intervall um mehr als 10 % des Zyklus vom Ideal (25 %)
# abweicht – fest, unabhängig von der Bildrate (Entscheidung Sprint 2, Dez 2026).
# Begründung: Korrekter Tölt (LAP 22–28 %) weicht schon bis 3 % ab, dazu kommt Keypoint-
# Rauschen. Gemessen am Kappi-Video ist die Beat-Abweichung bei 60 Hz und 30 Hz gleich
# (Median ≈ 8 %) – stammt also nicht aus der Abtastung. Die frühere Toleranz
# 5 % + Phasenauflösung wurde bei 60 Hz enger und senkte die Note nur wegen besserer Daten.
# Zu niedrige Bildraten meldet die Qualitätsampel im Frontend.
_IRREGULAR_PHASE = 0.10

_DIAGONAL_PAIRS = (("VL", "HR"), ("VR", "HL"))
_LATERAL_PAIRS = (("VL", "HL"), ("VR", "HR"))

# R4.1 – Aus der Gangart gefallen: ab so vielen direkt aufeinanderfolgenden Zyklen mit
# Trab- oder Pass-Fußfolge gilt es nicht mehr als einzelne „Einlage“.
OUT_OF_GAIT_MIN_STRIDES = 2

# R4.2 – Trend LAP über Tempo erst ab so vielen Zyklen und genug Tempo-Spreizung
# (Schrittfrequenz p90/p10).
LAP_TEMPO_MIN_STRIDES = 6
LAP_TEMPO_MIN_SPREAD = 1.08
# … und nur, wenn sich die LAP zwischen langsamstem und schnellstem Drittel um mindestens
# 2 Prozentpunkte unterscheidet (kleiner ist fachlich ohne Bedeutung, Klassenbreite 6 %).
LAP_TEMPO_MIN_EFFECT = 0.02

# Abzüge je EINZELNEM betroffenem Zyklus (Einlage außerhalb einer Aus-der-Gangart-
# Episode), gedeckelt – sonst bestimmt die Videolänge die Note. Höchstens 3 Punkte,
# damit eine Einlage nie schwerer wiegt als das Herausfallen aus der Gangart.
_TRAB_PER_STRIDE, _TRAB_CAP = 1.0, 3.0
_PASS_PER_STRIDE, _PASS_CAP = 0.8, 3.0
_IRREGULAR_PER_STRIDE, _IRREGULAR_CAP = 0.3, 2.0

# Aus der Gangart gefallen (FEIF SJG 2026: 1–3 Punkte Abzug, Note max. 6,5/7,5):
# je Episode 1 Punkt bei der Mindestlänge, +0,5 je weiterem Zyklus, höchstens 3 Punkte;
# alle Episoden zusammen ebenfalls höchstens 3 Punkte. Die Zyklen einer Episode zählen
# nicht zusätzlich als Einzel-Einlagen (keine Doppelbestrafung).
OUT_OF_GAIT_BASE, OUT_OF_GAIT_PER_EXTRA_STRIDE, OUT_OF_GAIT_MAX = 1.0, 0.5, 3.0


def out_of_gait_deduction(episodes: list[dict]) -> float:
    """FEIF 1–3 Punkte: nach Länge der Episoden, insgesamt höchstens OUT_OF_GAIT_MAX."""
    total = sum(
        min(OUT_OF_GAIT_MAX, OUT_OF_GAIT_BASE
            + OUT_OF_GAIT_PER_EXTRA_STRIDE * max(0, ep["strides"] - OUT_OF_GAIT_MIN_STRIDES))
        for ep in episodes
    )
    return min(OUT_OF_GAIT_MAX, total)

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
        competition_round: str | None = None,
    ) -> ToltScore:
        """Bewertet Tölt aus Huf-Trajektorien.

        tracks         : {leg: [{"frame", "y_norm"}]} mit Original-frame_nr
        fps            : Video-Framerate bezogen auf frame_nr (Fallback ohne frame_times)
        frame_times    : {frame_nr: timestamp_ms} aller gespeicherten Frames
        exclude_frames : nicht auswertbare Frames (keine Seitenansicht, andere Gangart)
        competition_round : 'vorlauf' | 'finale' – bestimmt die FEIF-Notenobergrenze (R4.1)
        """
        series = build_hoof_series(tracks, frame_times=frame_times, fps=fps,
                                   exclude_frames=exclude_frames)
        return self.score_series(series, competition_round=competition_round)

    def score_series(self, series: HoofSeries, competition_round: str | None = None) -> ToltScore:
        all_strides = strides(series)
        complete_all = [s for s in all_strides if s.complete]
        complete = [s for s in complete_all if is_plausible(s)]
        # Galoppsprünge sind keine Messfehler: Zyklen aus Galopp-Episoden zählen weder als
        # unplausibel noch drücken sie die Konfidenz.
        dt_all = series.sample_interval_ms or 0.0
        med_all = float(np.median([s.duration_ms for s in complete_all])) if complete_all else 0.0
        galopp_tol = max(GALOPP_DIAGONAL_PHASE, dt_all / med_all if med_all > 0 else 1.0)
        galopp_eps, galopp_in_eps = _galopp_episodes(
            [s for s in complete_all if not is_plausible(s)], galopp_tol)
        implausible = len(complete_all) - len(complete) - len(galopp_in_eps)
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
        irr_tol = _IRREGULAR_PHASE
        errors: list[ToltError] = []
        trab_strides = pass_strides = irregular_strides = 0
        beat_intervals_ms: list[float] = []
        tp_episodes = _out_of_gait_episodes(complete, sim)

        def in_episode(st: Stride) -> bool:
            return any(ep["frame_start"] <= st.frame_start and st.frame_end <= ep["frame_end"]
                       for ep in tp_episodes)

        for s in complete:
            fr = (s.frame_start, s.frame_end)
            diag = [p for p in _DIAGONAL_PAIRS
                    if circular_distance(s.phase[p[0]], s.phase[p[1]]) < sim]
            lat = [p for p in _LATERAL_PAIRS
                   if circular_distance(s.phase[p[0]], s.phase[p[1]]) < sim]
            single = not in_episode(s)
            if diag:
                trab_strides += single
                a, b = diag[0]
                errors.append(ToltError(
                    type="trabeinlage", severity="schwer", frame_range=fr,
                    description=f"Trabeinlage: {a}+{b} fußen gleichzeitig (Frame {fr[0]}–{fr[1]})",
                ))
            if lat:
                pass_strides += single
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
        out_of_gait = sorted(tp_episodes + galopp_eps, key=lambda e: e["t_start_ms"])
        ooG_abzug = out_of_gait_deduction(out_of_gait)
        breakdown: dict[str, float] = {
            "basis": 7.0,
            "takt_bonus": round(takt_bonus, 2),
            "trabeinlagen_abzug": -round(trab_abzug, 2),
            "passeinlagen_abzug": -round(pass_abzug, 2),
            "taktfehler_abzug": -round(takt_abzug, 2),
        }
        if out_of_gait:  # nur bei Befund – bestehende Antworten bleiben unverändert
            breakdown["aus_der_gangart_abzug"] = -round(ooG_abzug, 2)
        score = float(np.clip(
            7.0 + takt_bonus - trab_abzug - pass_abzug - takt_abzug - ooG_abzug, 0.0, 10.0))

        for s, lead in galopp_in_eps:
            fr = (s.frame_start, s.frame_end)
            errors.append(ToltError(
                type="galopp_einlage", severity="schwer", frame_range=fr,
                description=(
                    f"Galoppsprung ({_LEAD_LABEL[lead]}): Dreitakt, diagonales Paar fußt "
                    f"gemeinsam (Frame {fr[0]}–{fr[1]})"
                ),
            ))

        # ── R4.1 Aus der Gangart gefallen → FEIF-Notenobergrenze ─────
        score_cap = score_cap_reason = None
        if out_of_gait:
            rnd = competition_round if competition_round in OUT_OF_GAIT_CAP else None
            score_cap = OUT_OF_GAIT_CAP[rnd or "vorlauf"]
            label = {"vorlauf": "Vorlauf", "finale": "Finale"}[rnd or "vorlauf"]
            score_cap_reason = (
                f"Aus der Gangart gefallen ({len(out_of_gait)}×) – FEIF: Note höchstens "
                f"{score_cap:.1f} im {label}"
                + ("" if rnd else " (Runde unbekannt, Vorlauf-Grenze angenommen)")
            )
            for ep in out_of_gait:
                errors.append(ToltError(
                    type="aus_der_gangart", severity="schwer",
                    frame_range=(ep["frame_start"], ep["frame_end"]),
                    description=(
                        f"Aus der Gangart gefallen ({_kind_label(ep)}): "
                        f"{ep['strides']} Zyklen, {ep['duration_ms'] / 1000:.1f} s "
                        f"(Frame {ep['frame_start']}–{ep['frame_end']})"
                    ),
                ))
            if score > score_cap:
                breakdown["obergrenze_aus_der_gangart"] = -round(score - score_cap, 2)
                score = score_cap

        confidence = (
            series.coverage()
            * min(1.0, len(complete) / 6.0)
            * (0.4 + 0.6 * _resolution_factor(dt))
            # Anteil plausibler Zyklen (erkannte Galopp-Episoden sind kein Messfehler)
            * (len(complete) / (len(complete_all) - len(galopp_in_eps)))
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
            out_of_gait=out_of_gait,
            galopp_strides=len(galopp_in_eps),
            score_cap=score_cap,
            score_cap_reason=score_cap_reason,
            lap_tempo=_lap_tempo(complete, sim),
            stance=_stance_balance(series, complete),
        )


def _beat_intervals(s: Stride) -> list[float]:
    """Die 4 Beat-Abstände eines Zyklus (ms): sortierte Foot-Ons + nächster HL."""
    times = sorted(t for t in s.on_times.values() if t is not None)
    times.append(s.t_end)
    return [b - a for a, b in zip(times, times[1:])]


_LEAD_LABEL = {"rechts": "Rechtsgalopp", "links": "Linksgalopp"}


def _kind_label(ep: dict) -> str:
    if ep["kind"] == "galopp":
        return f"Galopp, {_LEAD_LABEL[ep['lead']]}" if ep.get("lead") else "Galopp"
    return "Trab" if ep["kind"] == "trab" else "Pass"


def _galopp_episodes(
    candidates: list[Stride], diagonal_tol: float,
) -> tuple[list[dict], list[tuple[Stride, str]]]:
    """R4.1: Läufe von ≥ OUT_OF_GAIT_MIN_STRIDES direkt aufeinanderfolgenden Zyklen mit
    Galopp-Fußfolge und GLEICHER Führung.

    Konservativ: Ein einzelner Galopp-Zyklus oder wechselnde Führung von Zyklus zu Zyklus
    ist eher ein Keypoint-Artefakt und bleibt ein verworfener (unplausibler) Zyklus.
    Liefert (Episoden, [(Zyklus, Führung)] aller Zyklen in Episoden).
    """
    episodes: list[dict] = []
    in_eps: list[tuple[Stride, str]] = []
    run: list[tuple[Stride, str]] = []

    def flush() -> None:
        if len(run) >= OUT_OF_GAIT_MIN_STRIDES:
            episodes.append({
                "kind": "galopp",
                "lead": run[0][1],
                "frame_start": run[0][0].frame_start,
                "frame_end": run[-1][0].frame_end,
                "t_start_ms": round(run[0][0].t_start, 1),
                "duration_ms": round(run[-1][0].t_end - run[0][0].t_start, 1),
                "strides": len(run),
            })
            in_eps.extend(run)
        run.clear()

    for s in sorted(candidates, key=lambda x: x.t_start):
        lead = galopp_lead(s, diagonal_tol)
        if run and (lead != run[-1][1] or abs(s.t_start - run[-1][0].t_end) > 1e-6):
            flush()
        if lead:
            run.append((s, lead))
    flush()
    return episodes, in_eps


def _is_faulty(s: Stride, sim: float) -> str | None:
    """'trab' / 'pass', wenn diagonale bzw. laterale Beine gleichzeitig fußen."""
    if any(circular_distance(s.phase[a], s.phase[b]) < sim for a, b in _DIAGONAL_PAIRS):
        return "trab"
    if any(circular_distance(s.phase[a], s.phase[b]) < sim for a, b in _LATERAL_PAIRS):
        return "pass"
    return None


def _out_of_gait_episodes(complete: list[Stride], sim: float) -> list[dict]:
    """R4.1: Läufe von ≥ OUT_OF_GAIT_MIN_STRIDES direkt aufeinanderfolgenden Trab-/Pass-Zyklen.

    „Direkt“ = der nächste Zyklus beginnt mit demselben HL-Foot-On, mit dem der vorige
    endet (kein verworfener Zyklus dazwischen). Einzelne Zyklen bleiben Einlagen.
    """
    episodes: list[dict] = []
    run: list[tuple[Stride, str]] = []

    def flush() -> None:
        if len(run) >= OUT_OF_GAIT_MIN_STRIDES:
            kinds = [k for _, k in run]
            episodes.append({
                "kind": max(set(kinds), key=kinds.count),
                "frame_start": run[0][0].frame_start,
                "frame_end": run[-1][0].frame_end,
                "t_start_ms": round(run[0][0].t_start, 1),
                "duration_ms": round(run[-1][0].t_end - run[0][0].t_start, 1),
                "strides": len(run),
            })
        run.clear()

    for s in sorted(complete, key=lambda x: x.t_start):
        kind = _is_faulty(s, sim)
        if kind and run and abs(s.t_start - run[-1][0].t_end) > 1e-6:
            flush()
        if kind:
            run.append((s, kind))
        else:
            flush()
    flush()
    return episodes


def _t95(dof: int) -> float:
    """Näherung des 97,5-%-Quantils der t-Verteilung (genau auf ~0,1 für dof ≥ 4)."""
    return 1.96 + 2.5 / max(dof, 1)


def _lap_tempo(complete: list[Stride], sim: float) -> dict | None:
    """R4.2: LAP je Zyklus über der Schrittfrequenz.

    Tempo-Näherung ist die Schrittfrequenz (1/Zyklusdauer) – ohne Kamerakalibrierung gibt
    es keine verlässliche Geschwindigkeit. Im Tölt steigt die Frequenz mit dem Tempo, aber
    nicht proportional (auch die Schrittlänge wächst).
    Trend nur, wenn das 95-%-Intervall der Steigung die Null nicht enthält.
    Zyklen mit Trab-/Pass-Fußfolge sind kein Tölt und bleiben draußen (sonst zieht ein
    Trab-Abschnitt mit LAP ≈ 50 % die Regression).
    """
    pts = [(s, lap_of(s)) for s in complete if _is_faulty(s, sim) is None]
    pts = [(s, v) for s, v in pts if v is not None]
    if not pts:
        return None
    freq = np.array([1000.0 / s.duration_ms for s, _ in pts])
    lap = np.array([v for _, v in pts])
    result: dict = {
        "points": [
            {"frame": s.frame_start, "t_ms": round(s.t_start, 1),
             "stride_ms": round(s.duration_ms, 1), "lap": round(float(v), 4)}
            for s, v in pts
        ],
        "trend": None,
        "reason": None,
    }
    if len(pts) < LAP_TEMPO_MIN_STRIDES:
        result["reason"] = "too_few_strides"
        return result
    spread = float(np.percentile(freq, 90) / np.percentile(freq, 10))
    result["tempo_spread"] = round(spread, 3)
    if spread < LAP_TEMPO_MIN_SPREAD:
        result["reason"] = "tempo_constant"
        return result

    slope, intercept = np.polyfit(freq, lap, 1)
    resid = lap - (slope * freq + intercept)
    dof = len(pts) - 2
    sxx = float(np.sum((freq - freq.mean()) ** 2))
    stderr = float(np.sqrt(np.sum(resid ** 2) / dof / sxx)) if dof > 0 and sxx > 0 else float("inf")
    ci = _t95(dof) * stderr
    order = np.argsort(freq)
    third = max(2, len(pts) // 3)
    result.update({
        "slope_per_hz": round(float(slope), 4),
        "slope_ci": round(ci, 4),
        "lap_slow": round(float(np.median(lap[order[:third]])), 4),
        "lap_fast": round(float(np.median(lap[order[-third:]])), 4),
        "freq_slow_hz": round(float(np.median(freq[order[:third]])), 3),
        "freq_fast_hz": round(float(np.median(freq[order[-third:]])), 3),
    })
    effect = abs(result["lap_fast"] - result["lap_slow"]) >= LAP_TEMPO_MIN_EFFECT
    if effect and slope + ci < 0:
        result["trend"] = "passiger"      # höheres Tempo → kleinere LAP
    elif effect and slope - ci > 0:
        result["trend"] = "trabiger"
    else:
        result["trend"] = "kein_trend"
    return result


def _stance_balance(series: HoofSeries, complete: list[Stride]) -> dict | None:
    """R4.3: Standphasenanteil Hinterhand vs. Vorhand je Zyklus.

    SJG 2026: Im langsamen Tölt ist eine längere Standphase der Hinterhand ein
    Qualitätsmerkmal. Ausgewertet wird das langsamste Drittel der Zyklen (längste
    Zyklusdauer), bei weniger als 6 Zyklen alle.

    NICHT VALIDIERT: Die Kontakt-Erkennung zählt das untere Viertel der Hubhöhe als Stand.
    Dieser Aufschlag hängt von der Hubform des Beins ab – Vorder- und Hinterbeine heben im
    Tölt unterschiedlich (Aktion vorn) –, hebt sich in der Differenz also nicht sicher auf.
    Am Kappi-Video (mittleres Tempo) ergibt sich Hinterhand 0,28 vs. Vorhand 0,46; ob das
    echt ist, ist ungeklärt. Bis zu einer Validierung (Video mit bekanntem Bodenkontakt)
    nur als Rohwert anzeigen, nicht bewerten.
    """
    if not complete:
        return None
    rows = []
    for s in complete:
        mask = (series.t_ms >= s.t_start) & (series.t_ms < s.t_end)
        if not mask.any():
            continue
        frac = {leg: float(np.nanmean(series.contact[leg][mask])) for leg in LEGS}
        rows.append((s.duration_ms, (frac["HL"] + frac["HR"]) / 2, (frac["VL"] + frac["VR"]) / 2))
    if not rows:
        return None
    rows.sort(key=lambda r: r[0])
    scope = "all"
    if len(rows) >= 6:
        rows = rows[-max(2, len(rows) // 3):]
        scope = "slow_third"
    dur = np.array([r[0] for r in rows])
    hind = np.array([r[1] for r in rows])
    front = np.array([r[2] for r in rows])
    diff = hind - front
    dt = series.sample_interval_ms or 0.0
    # Quantisierung: Stand-Beginn und -Ende je ±½ Sample → ~1 Sample pro Bein und Zyklus
    quant = dt / float(np.median(dur)) if dt else 0.0
    spread = _t95(len(diff) - 1) * float(np.std(diff, ddof=1)) / np.sqrt(len(diff)) if len(diff) > 1 else quant
    unc = max(quant, spread)
    d = float(np.median(diff))
    if d - unc > 0:
        marker = True
    elif d + unc < 0:
        marker = False
    else:
        marker = None
    return {
        "hind": round(float(np.median(hind)), 4),
        "front": round(float(np.median(front)), 4),
        "diff": round(d, 4),
        "uncertainty": round(unc, 4),
        "scope": scope,
        "strides": len(rows),
        "hind_longer": marker,
    }
