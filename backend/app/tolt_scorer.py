"""
Tölt-Scorer – Rohmetriken zum Tölt-Takt plus ein unkalibrierter Richtwert.

WICHTIG: Dies ist eine EXPERIMENTELLE Analyse – kein offizieller FEIF-Befund.
Leitprinzip: Lieber eine ehrliche, unsichere Zahl als eine präzise wirkende falsche.
Vorrang haben daher interpretierbare Rohmetriken (Beat-Abweichung in % des Zyklus, LAP,
Anteil Zyklen mit Einlage), jeweils mit Bootstrap-Bereich über die Schrittzyklen. Die Note
ist nur ein Richtwert: Ihre Konstanten sind NICHT an Richterurteilen kalibriert.

Sprint 1 „Ehrliche Zahlen“ (12/2026):
- Datenbasis ist die gemeinsame Huf-Zeitreihe (app.timeseries): echte Zeitstempel,
  Lücken als NaN, adaptive Bodenlinie, Sub-Frame-Foot-On.
- Fehler werden pro Schrittzyklus (HL→HL) über Phasenabstände erkannt – höchstens
  ein Fehler je Typ und Zyklus, unabhängig von der Framerate.
- Jede Metrik trägt ihre Messunsicherheit: Ist die Zeitauflösung gröber als das
  Toleranzband, wird die Schwelle aufgeweitet statt Scheingenauigkeit zu liefern.

Review 12/2026 (K2, K3, W1, W2, W8):
- Zyklen mit Diagonal-Fußfolge (LAP außerhalb 0–50 %) = mögliche Bein-Verwechslung →
  Fehlertyp „fussfolge_nicht_lateral“, nicht in LAP, Klasse und Note.
- Eine einzige Takt-Komponente aus dem Variationskoeffizienten der Beat-Abstände relativ
  zur Zyklusdauer (Tempowechsel zählen nicht als Taktfehler); kein zusätzlicher Abzug je
  „unregelmäßigem“ Zyklus mehr (zählte dieselbe Abweichung doppelt).
- Keine Reiter-Korrektur des Kontaktanteils (DF) mehr – sie war nicht belegt.
- `confidence` heißt ehrlich `data_coverage` (Alias bleibt); Messunsicherheit per Bootstrap.
- Kennzahlen je Durchgang (zusammenhängender ausgewerteter Abschnitt).
"""
from dataclasses import dataclass, field

import numpy as np

from .disciplines import OUT_OF_GAIT_CAP
from .timeseries import (
    GALOPP_DIAGONAL_PHASE, LEGS, HoofSeries, Stride, build_hoof_series, circular_distance,
    galopp_lead, is_lateral_sequence, is_plausible, lap_of, strides,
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
    """1 − CV/0,5 der Beat-Abstände relativ zur Zyklusdauer (0–1), nur Tölt-Zyklen."""
    beat_intervals: list[float]
    disclaimer: str
    lap: float | None = None
    df: float | None = None
    """Kontaktanteil: Huf im unteren Viertel seiner Hubhöhe (nicht validiert, überschätzt
    den echten Duty Factor vermutlich). Ohne Reiter-Korrektur."""
    subclassification: str | None = None
    score_breakdown: dict[str, float] | None = field(default_factory=dict)
    """Score-Breakdown für UI-Transparenz: {'basis': 7.0, 'takt': +1.2, 'trabeinlagen_abzug': -1.0, ...}"""
    data_coverage: float = 0.0
    """Datenabdeckung (0-1): bekannte Samples × Zyklenzahl × Zeitauflösung × Anteil
    auswertbarer Zyklen. KEIN Maß für die Messgüte der Keypoints."""
    rider_hint: str | None = None
    """Veraltet, immer None (früher: Reiter-Korrektur des DF)."""
    lap_uncertainty: float | None = None
    """± Unsicherheit der LAP (Anteil) aus Zeitauflösung / Schrittdauer."""
    subclassification_certain: bool | None = None
    subclassification_candidates: list[str] = field(default_factory=list)
    """Alle LAP-Klassen, die der LAP-Unsicherheitsbereich berührt (bei sicherer Klasse genau eine)."""
    stride_count: int = 0
    implausible_strides: int = 0
    """Verworfene Zyklen mit physikalisch unmöglicher Fußfolge (vermutlich Keypoint-Verwechslung)."""
    non_lateral_strides: int = 0
    """Zyklen mit Diagonal-Fußfolge (LAP außerhalb 0–50 %) – mögliche Bein-Verwechslung, nicht bewertet."""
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
    # ── Rohmetriken + Bootstrap (Review K2/K3) ─────────────────────────────
    beat_deviation_median: float | None = None
    """Median über die Tölt-Zyklen der größten Beat-Abweichung vom gleichmäßigen Viertakt
    (|Beat-Abstand/Zyklus − 25 %|), als Anteil des Zyklus."""
    beat_deviation_p90: float | None = None
    beat_deviation_range: list[float] | None = None
    """[p5, p95] des Medians aus dem Bootstrap über die Zyklen."""
    einlage_share: float | None = None
    """Anteil der Zyklen mit Trab-, Pass- oder Galopp-Fußfolge (einzeln oder in Episoden)."""
    score_range: list[float] | None = None
    """[p5, p95] der Note aus dem Bootstrap über die Zyklen (enthält stets den Punktwert)."""
    lap_range: list[float] | None = None
    """[p5, p95] der LAP (Median) aus dem Bootstrap über die Zyklen."""
    bootstrap_samples: int = 0
    passes: list[dict] = field(default_factory=list)
    """W8: Kennzahlen je Durchgang (zusammenhängender ausgewerteter Abschnitt)."""
    takt_systematic: dict | None = None
    """Systematische L/R-Asymmetrie eines Beat-Intervalls (evtl. Okklusions-Artefakt):
    {interval, median_share, asymmetry (Differenz zur Gegenseite, Anteil), consistent_strides,
    strides, removed_from_grade}.
    Der asymmetrische Anteil geht dann NICHT in Note und Takt-Hinweise ein."""

    @property
    def confidence(self) -> float:
        """Veralteter Name für data_coverage (Rückwärtskompatibilität)."""
        return self.data_coverage


_DISCLAIMER = (
    "Experimentelle Analyse – kein offizieller FEIF-Befund. "
    "Ergebnis basiert auf automatisch erkannten Keypoints. "
    "Nur 3/8 FEIF-Kriterien werden gemessen (Takt, Tritt, Schwung). "
    "Die Note ist ein Richtwert und nicht an Richterurteilen kalibriert."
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
# Ein Zyklus gilt als „unregelmäßig“ (Hinweis, KEIN Notenabzug), wenn ein Beat-Abstand um mehr
# als 10 % des Zyklus vom Ideal (25 %) abweicht – fest, unabhängig von der Bildrate.
# Achtung: Am Kappi-Video liegt der Median der Beat-Abweichung bei ≈ 8–9 %, synthetisches
# Keypoint-Rauschen von 1–2 % der Boxhöhe erzeugt 4–11 % → die Schwelle liegt im Rauschband.
# Deshalb nur Hinweis; bewertet wird die kontinuierliche Takt-Komponente (siehe unten).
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

# Richtwert-Note = BASIS + Takt-Komponente − Einlagen − aus der Gangart.
# NICHT KALIBRIERT (keine fachliche Quelle). Eine einzige Takt-Komponente (Review K3: früher
# Bonus UND Abzug aus derselben Beat-Abweichung): linear im Variationskoeffizienten CV der
# Beat-Abstände relativ zur Zyklusdauer, +2 bei CV = 0, 0 bei CV = 0,25, −2 ab CV = 0,5.
# Die Spanne ±2 entspricht dem früheren Bonus (bis +2) bzw. Takt-Abzug (bis −2).
_BASIS = 7.0
_TAKT_RANGE = 2.0
_TAKT_CV_ZERO = 0.25

# Messunsicherheit: Bootstrap über die Schrittzyklen, fester Seed → deterministisch.
BOOTSTRAP_N = 200
BOOTSTRAP_SEED = 0

# W8: Durchgänge trennen, wenn länger als so lange keine auswertbaren Samples vorliegen
# (keine Seitenansicht, schräg, Keypoints fehlen).
PASS_GAP_MS = 1000.0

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


def _classes_between(lo: float, hi: float) -> list[str]:
    """LAP-Klassen, die das Intervall [lo, hi] berührt (in Reihenfolge passig → trabig)."""
    return [c for c in ("passig", "correct", "trabig")
            if c in {_subclassify(lo), _subclassify(hi)}
            or (c == "correct" and lo < LAP_PASSIG_UPPER and hi > LAP_CORRECT_UPPER)]


def _resolution_factor(dt_ms: float | None) -> float:
    """1.0 bei ≥40 fps, fällt mit gröberer Zeitauflösung (15 fps ≈ 0.375)."""
    if not dt_ms:
        return 0.0
    return float(np.clip(25.0 / dt_ms, 0.0, 1.0))


def _too_few(reason: str, series: HoofSeries | None = None, implausible: int = 0,
             non_lateral: int = 0) -> ToltScore:
    return ToltScore(
        score=0.0,
        feif_grade="–",
        errors=[],
        takt_regularity=0.0,
        beat_intervals=[],
        disclaimer=f"{reason} {_DISCLAIMER}",
        data_coverage=0.0,
        sample_interval_ms=series.sample_interval_ms if series else None,
        lap_reference=LAP_REFERENCE,
        implausible_strides=implausible,
        non_lateral_strides=non_lateral,
    )


@dataclass
class _Rec:
    """Vorberechnete Kennzahlen eines bewerteten Zyklus (Basis für Note und Bootstrap)."""
    stride: Stride
    diag: list[tuple[str, str]]
    lat: list[tuple[str, str]]
    single: bool
    """Einlage außerhalb einer Aus-der-Gangart-Episode (zählt als Einzel-Einlage)."""
    lap: float | None
    fracs: np.ndarray
    """Die 4 Beat-Abstände als Anteil der Zyklusdauer."""
    dev: float
    """Größte Abweichung eines Beat-Abstands vom Ideal 25 % (Anteil des Zyklus) – nach
    Bereinigung einer systematischen L/R-Asymmetrie (siehe _systematic_asymmetry)."""
    raw_dev: float = 0.0
    """Wie dev, aber ohne Bereinigung (Rohmetrik)."""
    slots: bool = False
    """fracs in fester Reihenfolge HL→VL, VL→HR, HR→VR, VR→HL."""

    def __post_init__(self) -> None:
        self.raw_dev = self.dev

    @property
    def toelt(self) -> bool:
        return not self.diag and not self.lat


_SLOT_NAMES = ("HL→VL", "VL→HR", "HR→VR", "VR→HL")
# Systematische Links/Rechts-Asymmetrie: ein Beat-Intervall weicht im Median um ≥ 5 % des
# Zyklus vom gegenüberliegenden Intervall der anderen Körperseite ab, in ≥ 75 % der Zyklen
# in dieselbe Richtung, bei ≥ 6 Zyklen. Eine LAP-Verschiebung (passig/trabig) verändert
# beide Seiten gleich und fällt NICHT darunter.
_SYSTEMATIC_MIN_ASYM = 0.05
_SYSTEMATIC_MIN_CONSISTENT = 0.75
_SYSTEMATIC_MIN_STRIDES = 6


def _slot_fracs(s: Stride) -> np.ndarray | None:
    """Beat-Abstände in fester Bein-Reihenfolge HL→VL→HR→VR→HL (Anteil des Zyklus)."""
    p = s.phase
    fr = np.array([p["VL"], p["HR"] - p["VL"], p["VR"] - p["HR"], 1.0 - p["VR"]])
    return fr if np.all(fr > 0) else None


def _systematic_asymmetry(recs: list[_Rec]) -> dict | None:
    """Erkennt ein konstant verlängertes/verkürztes Beat-Intervall auf einer Körperseite.

    Kappi-Video (Audio-/Schwellen-Experiment 12/2026): VR→HL ≈ 32 % statt 25 %, stabil über
    CONTACT_RATIO 0,10–0,40 und in allen Durchgängen; VR/HR liegen dort stets auf der
    verdeckten Seite. Echte Taktunreinheit und Okklusions-Artefakt sind nicht trennbar.
    Dann wird der asymmetrische Anteil aus Takt-Komponente und „unregelmäßig“-Hinweisen
    herausgerechnet (kein Notenabzug), die Rohmetriken bleiben unverändert, und ein Hinweis
    wird ausgegeben. Zufällig verteilte Ausreißer bleiben unberührt.
    Ob die Intervalle wirklich die verdeckte Seite betreffen, prüft der Scorer nicht
    (Laufrichtung je Durchgang ist hier nicht bekannt).
    """
    rs = [r for r in recs if r.toelt and r.slots]
    if len(rs) < _SYSTEMATIC_MIN_STRIDES:
        return None
    m = np.array([r.fracs for r in rs])          # (n, 4)
    asym = (m - np.roll(m, -2, axis=1)) / 2.0     # Slot k gegen Slot k+2 (andere Seite)
    med = np.median(asym, axis=0)
    k = int(np.argmax(np.abs(med)))
    if abs(med[k]) < _SYSTEMATIC_MIN_ASYM / 2.0:
        return None
    consistent = int(np.sum(np.sign(asym[:, k]) == np.sign(med[k])))
    if consistent / len(rs) < _SYSTEMATIC_MIN_CONSISTENT:
        return None
    # Slot k und k+2 sind gegengleich – benannt wird der weiter von 25 % entfernte
    shown = max((k, (k + 2) % 4), key=lambda j: abs(float(np.median(m[:, j])) - 0.25))
    # Nur den L/R-asymmetrischen Anteil abziehen (symmetrische LAP-Effekte bleiben)
    corr = np.zeros(4)
    corr[k] = med[k]
    corr[(k + 2) % 4] = -med[k]
    for r in rs:
        r.fracs = r.fracs - corr
        r.dev = float(np.max(np.abs(r.fracs - 0.25)))
    return {
        "interval": _SLOT_NAMES[shown],
        "median_share": round(float(np.median(m[:, shown])), 4),
        "asymmetry": round(float(2 * abs(med[k])), 4),
        "consistent_strides": consistent,
        "strides": len(rs),
        "removed_from_grade": True,
    }


def _takt_cv(recs: list[_Rec]) -> float | None:
    """CV der Beat-Abstände relativ zur jeweiligen Zyklusdauer (Mittel ist stets 25 %)."""
    fr = [r.fracs for r in recs if r.toelt]
    if not fr:
        return None
    return float(np.std(np.concatenate(fr))) / 0.25


def _takt_component(cv: float | None) -> float:
    if cv is None:
        return -_TAKT_RANGE  # kein Tölt-Zyklus → kein Tölt-Takt
    return float(np.clip(_TAKT_RANGE * (1.0 - cv / _TAKT_CV_ZERO), -_TAKT_RANGE, _TAKT_RANGE))


def _note(recs: list[_Rec], ooG_abzug: float, cap: float | None) -> tuple[float, dict[str, float]]:
    """Richtwert-Note aus einer (ggf. resampelten) Zyklusmenge. Episoden-Abzug ist fest."""
    takt = _takt_component(_takt_cv(recs))
    trab = min(sum(1 for r in recs if r.diag and r.single) * _TRAB_PER_STRIDE, _TRAB_CAP)
    pas = min(sum(1 for r in recs if r.lat and r.single) * _PASS_PER_STRIDE, _PASS_CAP)
    raw = float(np.clip(_BASIS + takt - trab - pas - ooG_abzug, 0.0, 10.0))
    parts = {"takt": takt, "trab": trab, "pass": pas, "raw": raw}
    return (min(raw, cap) if cap is not None else raw), parts


def _pct_range(vals: list[float], point: float | None = None, nd: int = 4) -> list[float] | None:
    if not vals:
        return None
    lo, hi = float(np.percentile(vals, 5)), float(np.percentile(vals, 95))
    if point is not None:
        lo, hi = min(lo, point), max(hi, point)
    return [round(lo, nd), round(hi, nd)]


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
        # unplausibel noch drücken sie die Datenabdeckung.
        dt_all = series.sample_interval_ms or 0.0
        med_all = float(np.median([s.duration_ms for s in complete_all])) if complete_all else 0.0
        galopp_tol = max(GALOPP_DIAGONAL_PHASE, dt_all / med_all if med_all > 0 else 1.0)
        galopp_eps, galopp_in_eps = _galopp_episodes(
            [s for s in complete_all if not is_plausible(s)], galopp_tol)
        implausible = len(complete_all) - len(complete) - len(galopp_in_eps)

        dt = series.sample_interval_ms or 0.0
        median_stride = float(np.median([s.duration_ms for s in complete])) if complete else 0.0
        # Eine Sample-Periode als Anteil des Zyklus = Auflösungsgrenze jeder Phasenmessung
        phase_resolution = dt / median_stride if median_stride > 0 else 1.0
        sim = max(_SIMULTANEOUS_PHASE, phase_resolution)

        # ── W1: Fußfolge lateral? Diagonalfolge = mögliche Bein-Verwechslung ─────
        non_lateral = [s for s in complete
                       if _is_faulty(s, sim) is None and not is_lateral_sequence(s)]
        nl_ids = {id(s) for s in non_lateral}
        scored = [s for s in complete if id(s) not in nl_ids]

        if len(scored) < _MIN_STRIDES:
            extra = f", {implausible} mit unmöglicher Fußfolge verworfen" if implausible else ""
            if non_lateral:
                extra += (f", {len(non_lateral)} mit nicht-lateraler Fußfolge "
                          "(mögliche Bein-Verwechslung) nicht bewertet")
            return _too_few(
                f"Zu wenige auswertbare Schrittzyklen ({len(scored)} < {_MIN_STRIDES}{extra}).",
                series, implausible, len(non_lateral),
            )

        # ── Zyklen klassifizieren ────────────────────────────────────
        tp_episodes = _out_of_gait_episodes(scored, sim)

        def in_episode(st: Stride) -> bool:
            return any(ep["frame_start"] <= st.frame_start and st.frame_end <= ep["frame_end"]
                       for ep in tp_episodes)

        recs: list[_Rec] = []
        for s in scored:
            fracs = _slot_fracs(s)
            if fracs is None:  # Reihenfolge nicht HL→VL→HR→VR (z. B. Einlage) → sortiert
                fracs = np.array(_beat_intervals(s)) / s.duration_ms
            recs.append(_Rec(
                stride=s,
                diag=[p for p in _DIAGONAL_PAIRS
                      if circular_distance(s.phase[p[0]], s.phase[p[1]]) < sim],
                lat=[p for p in _LATERAL_PAIRS
                     if circular_distance(s.phase[p[0]], s.phase[p[1]]) < sim],
                single=not in_episode(s),
                lap=lap_of(s),
                fracs=fracs,
                slots=_slot_fracs(s) is not None,
                dev=float(np.max(np.abs(fracs - 0.25))),
            ))

        # Rohe Beat-Abweichung (vor einer Bereinigung systematischer L/R-Asymmetrie)
        raw_devs = [r.dev for r in recs if r.toelt]
        takt_systematic = _systematic_asymmetry(recs)

        # ── LAP ──────────────────────────────────────────────────────
        laps = [r.lap for r in recs if r.lap is not None]
        lap = float(np.median(laps)) if laps else None

        # ── DF (Kontaktanteil) / Schwebephase – ohne Reiter-Korrektur ─
        df_vals = [v for v in (series.duty_factor(leg) for leg in LEGS) if v is not None]
        df = float(np.mean(df_vals)) if df_vals else None
        suspension_ratio = series.suspension_ratio()

        # ── Fehlerliste ──────────────────────────────────────────────
        errors: list[ToltError] = []
        beat_intervals_ms: list[float] = []
        for r in recs:
            s = r.stride
            fr = (s.frame_start, s.frame_end)
            if r.diag:
                a, b = r.diag[0]
                errors.append(ToltError(
                    type="trabeinlage", severity="schwer", frame_range=fr,
                    description=f"Trabeinlage: {a}+{b} fußen gleichzeitig (Frame {fr[0]}–{fr[1]})",
                ))
            if r.lat:
                a, b = r.lat[0]
                errors.append(ToltError(
                    type="pass_einlage", severity="mittel", frame_range=fr,
                    description=f"Pass-Einlage: {a}+{b} fußen gleichzeitig (Frame {fr[0]}–{fr[1]})",
                ))
            beat_intervals_ms.extend(_beat_intervals(s))
            if r.toelt and r.dev > _IRREGULAR_PHASE:
                errors.append(ToltError(
                    type="unregelmaessiger_takt", severity="leicht", frame_range=fr,
                    description=(
                        f"Unregelmäßiger Takt: Beat-Abstand weicht um {r.dev * 100:.0f} % des "
                        f"Schrittzyklus vom gleichmäßigen Viertakt ab (Frame {fr[0]}–{fr[1]}) "
                        "– Hinweis, kein Notenabzug"
                    ),
                ))
        if takt_systematic:
            ts = takt_systematic
            fr = (recs[0].stride.frame_start, recs[-1].stride.frame_end)
            errors.append(ToltError(
                type="takt_systematisch", severity="leicht", frame_range=fr,
                description=(
                    f"Systematische Abweichung {ts['interval']}: im Median "
                    f"{ts['median_share'] * 100:.0f} % statt 25 % des Zyklus in "
                    f"{ts['consistent_strides']}/{ts['strides']} Zyklen – evtl. Messartefakt der "
                    "verdeckten Seite (echte Taktunreinheit nicht unterscheidbar). Kein Notenabzug; "
                    "zur Klärung Video in Gegenrichtung aufnehmen."
                ),
            ))
        for s in non_lateral:
            fr = (s.frame_start, s.frame_end)
            errors.append(ToltError(
                type="fussfolge_nicht_lateral", severity="mittel", frame_range=fr,
                description=(
                    f"Fußfolge nicht lateral (LAP {lap_of(s) * 100:.0f} %) – mögliche "
                    f"Bein-Verwechslung, Zyklus nicht bewertet (Frame {fr[0]}–{fr[1]})"
                ),
            ))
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
        out_of_gait = sorted(tp_episodes + galopp_eps, key=lambda e: e["t_start_ms"])
        ooG_abzug = out_of_gait_deduction(out_of_gait)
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

        # ── Richtwert-Note (transparent) ─────────────────────────────
        cv = _takt_cv(recs)
        takt_regularity = float(np.clip(1.0 - cv / 0.5, 0.0, 1.0)) if cv is not None else 0.0
        score, parts = _note(recs, ooG_abzug, score_cap)
        breakdown: dict[str, float] = {
            "basis": _BASIS,
            "takt": round(parts["takt"], 2),
            "trabeinlagen_abzug": -round(parts["trab"], 2),
            "passeinlagen_abzug": -round(parts["pass"], 2),
        }
        if out_of_gait:  # nur bei Befund
            breakdown["aus_der_gangart_abzug"] = -round(ooG_abzug, 2)
            if parts["raw"] > score:
                breakdown["obergrenze_aus_der_gangart"] = -round(parts["raw"] - score, 2)

        # ── Rohmetriken ──────────────────────────────────────────────
        toelt_devs = raw_devs  # Rohmetrik: OHNE Bereinigung der systematischen Abweichung
        dev_med = float(np.median(toelt_devs)) if toelt_devs else None
        dev_p90 = float(np.percentile(toelt_devs, 90)) if toelt_devs else None
        n_einlage = sum(1 for r in recs if not r.toelt) + len(galopp_in_eps)
        einlage_share = n_einlage / (len(recs) + len(galopp_in_eps))

        # ── Bootstrap über die Zyklen (K2) ───────────────────────────
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        bs_score: list[float] = []
        bs_lap: list[float] = []
        bs_dev: list[float] = []
        n = len(recs)
        for _ in range(BOOTSTRAP_N):
            sample = [recs[i] for i in rng.integers(0, n, n)]
            bs_score.append(_note(sample, ooG_abzug, score_cap)[0])
            sl = [r.lap for r in sample if r.lap is not None]
            if sl:
                bs_lap.append(float(np.median(sl)))
            sd = [r.raw_dev for r in sample if r.toelt]
            if sd:
                bs_dev.append(float(np.median(sd)))
        score_range = _pct_range(bs_score, score, nd=2)
        lap_range = _pct_range(bs_lap, lap)
        dev_range = _pct_range(bs_dev, dev_med)

        # ── LAP-Klasse + Unsicherheit ────────────────────────────────
        lap_uncertainty: float | None = None
        subclassification = _subclassify(lap) if lap is not None else None
        subclassification_certain = None
        candidates: list[str] = []
        if lap is not None:
            # Sub-Frame-Interpolation halbiert mindestens den Quantisierungsfehler;
            # Streuung über die Zyklen geht als ~95%-Fehler des Medians ein.
            spread = 2.0 * 1.25 * float(np.std(laps)) / np.sqrt(len(laps))
            lap_uncertainty = round(max(phase_resolution / 2.0, spread), 4)
            lo, hi = lap - lap_uncertainty, lap + lap_uncertainty
            if lap_range:
                lo, hi = min(lo, lap_range[0]), max(hi, lap_range[1])
            candidates = _classes_between(lo, hi)
            subclassification_certain = len(candidates) == 1

        data_coverage = (
            series.coverage()
            * min(1.0, len(scored) / 6.0)
            * (0.4 + 0.6 * _resolution_factor(dt))
            # Anteil bewerteter Zyklen (Galopp-Episoden sind kein Messfehler)
            * (len(scored) / (len(complete_all) - len(galopp_in_eps)))
        )

        return ToltScore(
            score=round(score, 2),
            feif_grade=_feif_grade(score),
            errors=errors,
            takt_regularity=round(takt_regularity, 4),
            beat_intervals=beat_intervals_ms,
            disclaimer=_DISCLAIMER,
            lap=round(lap, 4) if lap is not None else None,
            df=round(df, 2) if df is not None else None,
            subclassification=subclassification,
            score_breakdown=breakdown,
            data_coverage=round(float(data_coverage), 2),
            rider_hint=None,
            lap_uncertainty=lap_uncertainty,
            subclassification_certain=subclassification_certain,
            subclassification_candidates=candidates,
            stride_count=len(scored),
            implausible_strides=implausible,
            non_lateral_strides=len(non_lateral),
            sample_interval_ms=round(dt, 2) if dt else None,
            suspension_ratio=round(suspension_ratio, 4) if suspension_ratio is not None else None,
            lap_reference=LAP_REFERENCE,
            out_of_gait=out_of_gait,
            galopp_strides=len(galopp_in_eps),
            score_cap=score_cap,
            score_cap_reason=score_cap_reason,
            lap_tempo=_lap_tempo(scored, sim),
            stance=_stance_balance(series, scored),
            beat_deviation_median=round(dev_med, 4) if dev_med is not None else None,
            beat_deviation_p90=round(dev_p90, 4) if dev_p90 is not None else None,
            beat_deviation_range=dev_range,
            einlage_share=round(einlage_share, 4),
            score_range=score_range,
            lap_range=lap_range,
            bootstrap_samples=BOOTSTRAP_N,
            passes=_passes(series, recs, non_lateral, galopp_in_eps),
            takt_systematic=takt_systematic,
        )


def _passes(series: HoofSeries, recs: list[_Rec], non_lateral: list[Stride],
            galopp_in_eps: list[tuple[Stride, str]]) -> list[dict]:
    """W8: Kennzahlen je Durchgang.

    Durchgang = zusammenhängender Abschnitt mit auswertbaren Samples (nicht ausgeschlossen,
    alle 4 Hufe bekannt); länger als PASS_GAP_MS ohne solche Samples trennt Durchgänge.
    Nur Durchgänge mit mindestens einem Zyklus werden gelistet.
    """
    if series.n == 0:
        return []
    known = np.all([~np.isnan(series.contact[leg]) for leg in LEGS], axis=0)
    if series.excluded is not None:
        known &= ~series.excluded
    idx = np.flatnonzero(known)
    if not len(idx):
        return []
    segments: list[tuple[int, int]] = []
    start = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if series.t_ms[i] - series.t_ms[prev] > PASS_GAP_MS:
            segments.append((start, prev))
            start = i
        prev = i
    segments.append((start, prev))

    result: list[dict] = []
    for a, b in segments:
        t0, t1 = float(series.t_ms[a]), float(series.t_ms[b])

        def inside(s: Stride) -> bool:
            return t0 <= s.t_start <= t1

        rs = [r for r in recs if inside(r.stride)]
        nl = sum(1 for s in non_lateral if inside(s))
        gal = sum(1 for s, _ in galopp_in_eps if inside(s))
        if not rs and not nl and not gal:
            continue
        laps = [r.lap for r in rs if r.lap is not None]
        devs = [r.raw_dev for r in rs if r.toelt]
        einl = sum(1 for r in rs if not r.toelt) + gal
        result.append({
            "frame_start": int(series.frame_nr[a]),
            "frame_end": int(series.frame_nr[b]),
            "t_start_ms": round(t0, 1),
            "duration_ms": round(t1 - t0, 1),
            "strides": len(rs),
            "lap": round(float(np.median(laps)), 4) if laps else None,
            "beat_deviation_median": round(float(np.median(devs)), 4) if devs else None,
            "einlagen": einl,
            "einlage_share": round(einl / (len(rs) + gal), 4) if (rs or gal) else None,
            "non_lateral": nl,
        })
    return result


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
