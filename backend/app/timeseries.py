"""
Huf-Zeitreihen – gemeinsame Datenbasis für ToltScorer, RennpassScorer und Takt-Timeline.

Probleme der alten Scorer, die diese Schicht behebt:
- Arrays wurden über Original-frame_nr (0, 2, 4, … bei vid_stride=2) indexiert und
  Lücken mit 0 gefüllt → jede Lücke galt als „Huf in der Luft“.
- fps wurde aus der Sample-Anzahl geschätzt, Frame-Indizes waren aber Original-Frames
  → alle ms-Werte um Faktor vid_stride falsch.
- Feste Kontakt-Schwelle auf bildnormiertem y (0.78) → abhängig von Kameraposition.

Hier gilt:
- Ein Sample pro gespeichertem Frame, Zeit aus timestamp_ms (Fallback frame_nr / fps).
- Fehlende/ausgeschlossene Werte sind NaN; kurze Lücken werden linear überbrückt.
- Bodenkontakt über adaptive Bodenlinie je Bein (gleitendes Perzentil).
- Foot-On-Zeitpunkte mit Sub-Frame-Interpolation des Schwellenübergangs.
"""
from dataclasses import dataclass, field

import numpy as np

LEGS = ("HL", "VL", "HR", "VR")

# Rolling-Fenster für die Bodenlinie: lang genug für ≥2 Schrittzyklen, kurz genug,
# um Zoom/Perspektivwechsel zu folgen.
GROUND_WINDOW_MS = 2000.0
# Huf gilt als am Boden, wenn er im unteren Viertel seiner Hubhöhe liegt.
CONTACT_RATIO = 0.25
# Unter dieser Hubhöhe (bildnormiert) bewegt sich das Bein praktisch nicht → Dauerkontakt.
MIN_LIFT_AMPLITUDE = 0.005
# Kürzere Stand-/Schwungphasen gelten als Rauschen.
MIN_PHASE_MS = 40.0
# Längere NaN-Lücken (in Samples) werden nicht interpoliert.
MAX_GAP_SAMPLES = 2
# Schrittzyklen außerhalb dieses Bereichs sind Mess-Artefakte (Lücken, Doppel-Events).
MIN_STRIDE_MS = 250.0
MAX_STRIDE_MS = 1500.0


@dataclass
class FootOn:
    leg: str
    t_ms: float
    frame: int
    """Nächstgelegene Original-Frame-Nummer (für UI-Sprungmarken)."""


@dataclass
class Stride:
    """Ein Schrittzyklus von HL-Foot-On zu HL-Foot-On."""
    t_start: float
    t_end: float
    frame_start: int
    frame_end: int
    phase: dict[str, float | None]
    """Phase des ersten Foot-On je Bein im Zyklus, relativ zu HL (0…1). HL = 0."""
    on_times: dict[str, float | None]

    @property
    def duration_ms(self) -> float:
        return self.t_end - self.t_start

    @property
    def complete(self) -> bool:
        return all(self.phase.get(leg) is not None for leg in LEGS)


@dataclass
class HoofSeries:
    frame_nr: np.ndarray
    t_ms: np.ndarray
    y: dict[str, np.ndarray]
    contact: dict[str, np.ndarray]
    """1.0 = Bodenkontakt, 0.0 = in der Luft, NaN = unbekannt."""
    threshold: dict[str, np.ndarray]
    events: list[FootOn] = field(default_factory=list)
    excluded: np.ndarray | None = None
    """True = bewusst ausgeschlossener Frame (keine Seitenansicht, schräg, andere Gangart).
    Zählt nicht als fehlende Messung."""

    @property
    def n(self) -> int:
        return len(self.t_ms)

    @property
    def sample_interval_ms(self) -> float | None:
        if self.n < 2:
            return None
        d = np.diff(self.t_ms)
        d = d[d > 0]
        return float(np.median(d)) if len(d) else None

    def on_times(self, leg: str) -> np.ndarray:
        return np.array([e.t_ms for e in self.events if e.leg == leg])

    def frame_at(self, t: float) -> int:
        if self.n == 0:
            return 0
        return int(self.frame_nr[int(np.argmin(np.abs(self.t_ms - t)))])

    def coverage(self) -> float:
        """Anteil der Samples mit bekanntem Kontaktzustand, gemittelt über die 4 Beine.

        Nur über die analysierten Frames: Bewusst ausgeschlossene Frames sind keine
        Datenlücke – sonst sinkt die Konfidenz, je mehr Nicht-Tölt im Video ist.
        """
        if self.n == 0:
            return 0.0
        analysed = ~self.excluded if self.excluded is not None else np.ones(self.n, bool)
        if not analysed.any():
            return 0.0
        return float(np.mean([np.mean(~np.isnan(self.contact[leg][analysed])) for leg in LEGS]))

    def duty_factor(self, leg: str) -> float | None:
        c = self.contact[leg]
        known = c[~np.isnan(c)]
        return float(np.mean(known)) if len(known) else None

    def suspension_ratio(self) -> float | None:
        """Zeitanteil, in dem kein Huf Bodenkontakt hat (nur Samples mit 4 bekannten Beinen)."""
        stack = np.vstack([self.contact[leg] for leg in LEGS])
        known = ~np.isnan(stack).any(axis=0)
        if not known.any():
            return None
        airborne = (stack[:, known] == 0.0).all(axis=0)
        return float(np.mean(airborne))


def _point(p) -> tuple[int, float]:
    if hasattr(p, "frame"):
        return int(p.frame), float(p.y_norm)
    return int(p["frame"]), float(p["y_norm"])


def _fill_short_gaps(a: np.ndarray, max_gap: int) -> np.ndarray:
    out = a.copy()
    isnan = np.isnan(out)
    i = 0
    n = len(out)
    while i < n:
        if not isnan[i]:
            i += 1
            continue
        j = i
        while j < n and isnan[j]:
            j += 1
        if i > 0 and j < n and (j - i) <= max_gap:
            out[i:j] = np.linspace(out[i - 1], out[j], j - i + 2)[1:-1]
        i = j
    return out


def _rolling_threshold(t: np.ndarray, y: np.ndarray, window_ms: float) -> np.ndarray:
    """Kontakt-Schwelle je Sample: Bodenlinie (p90) minus CONTACT_RATIO × Hubhöhe (p90−p10)."""
    thr = np.full(len(y), np.nan)
    valid = ~np.isnan(y)
    half = window_ms / 2.0
    lo = 0
    hi = 0
    n = len(y)
    for i in range(n):
        while t[lo] < t[i] - half:
            lo += 1
        while hi < n and t[hi] <= t[i] + half:
            hi += 1
        w = y[lo:hi][valid[lo:hi]]
        if len(w) < 3:
            continue
        ground = np.percentile(w, 90)
        top = np.percentile(w, 10)
        amp = ground - top
        if amp < MIN_LIFT_AMPLITUDE:
            thr[i] = -np.inf  # keine Bewegung → Dauerkontakt
        else:
            thr[i] = ground - CONTACT_RATIO * amp
    return thr


def _debounce(contact: np.ndarray, t: np.ndarray, min_ms: float) -> np.ndarray:
    """Entfernt Stand-/Schwungphasen kürzer als min_ms (Rauschen um die Schwelle)."""
    c = contact.copy()
    if len(c) < 3:
        return c
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    for target in (0.0, 1.0):  # zuerst kurze Schwungphasen schließen, dann kurze Standphasen
        i = 0
        n = len(c)
        while i < n:
            if c[i] != target:
                i += 1
                continue
            j = i
            while j < n and c[j] == target:
                j += 1
            bounded = i > 0 and j < n and not np.isnan(c[i - 1]) and not np.isnan(c[j])
            if bounded and (j - i) * dt < min_ms:
                c[i:j] = 1.0 - target
            i = j
    return c


def build_hoof_series(
    tracks: dict[str, list],
    frame_times: dict[int, float | None] | None = None,
    fps: float = 25.0,
    exclude_frames: set[int] | None = None,
) -> HoofSeries:
    """Baut die Huf-Zeitreihe.

    tracks        : {leg: [TaktTrackPoint | {"frame", "y_norm"}]} mit Original-frame_nr
    frame_times   : {frame_nr: timestamp_ms} aller gespeicherten Frames (definiert das Sample-Raster)
    fps           : Video-Framerate bezogen auf frame_nr (nur Fallback ohne timestamp_ms)
    exclude_frames: Frames ohne Seitenansicht oder außerhalb des Analyse-Abschnitts → NaN
    """
    exclude_frames = exclude_frames or set()
    per_leg: dict[str, dict[int, float]] = {leg: {} for leg in LEGS}
    for leg in LEGS:
        for p in tracks.get(leg, []):
            f, y = _point(p)
            per_leg[leg][f] = y

    if frame_times:
        frames = sorted(frame_times)
    else:
        frames = sorted({f for d in per_leg.values() for f in d})
    frame_nr = np.array(frames, dtype=int)

    ms_per_frame = 1000.0 / fps if fps > 0 else 40.0
    t_ms = np.array([
        float(frame_times[f]) if frame_times and frame_times.get(f) is not None else f * ms_per_frame
        for f in frames
    ], dtype=float)

    y: dict[str, np.ndarray] = {}
    contact: dict[str, np.ndarray] = {}
    threshold: dict[str, np.ndarray] = {}
    events: list[FootOn] = []

    for leg in LEGS:
        arr = np.array([
            np.nan if f in exclude_frames else per_leg[leg].get(f, np.nan) for f in frames
        ], dtype=float)
        arr = _fill_short_gaps(arr, MAX_GAP_SAMPLES)
        thr = _rolling_threshold(t_ms, arr, GROUND_WINDOW_MS) if len(arr) else arr
        known = ~np.isnan(arr) & ~np.isnan(thr)
        c = np.full(len(arr), np.nan)
        c[known] = (arr[known] >= thr[known]).astype(float)
        c = _debounce(c, t_ms, MIN_PHASE_MS)

        y[leg] = arr
        contact[leg] = c
        threshold[leg] = thr

        for i in range(1, len(c)):
            if c[i - 1] == 0.0 and c[i] == 1.0:
                t_on = float(t_ms[i])
                y0, y1, th = arr[i - 1], arr[i], thr[i]
                if np.isfinite(th) and y1 != y0:
                    frac = float(np.clip((th - y0) / (y1 - y0), 0.0, 1.0))
                    t_on = float(t_ms[i - 1] + frac * (t_ms[i] - t_ms[i - 1]))
                events.append(FootOn(leg=leg, t_ms=t_on, frame=int(frame_nr[i])))

    events.sort(key=lambda e: e.t_ms)
    excluded = np.array([f in exclude_frames for f in frames], dtype=bool)
    return HoofSeries(frame_nr=frame_nr, t_ms=t_ms, y=y, contact=contact,
                      threshold=threshold, events=events, excluded=excluded)


def strides(series: HoofSeries) -> list[Stride]:
    """Schrittzyklen HL→HL mit Phase des ersten Foot-On jedes Beins."""
    hl = series.on_times("HL")
    on = {leg: series.on_times(leg) for leg in LEGS}
    result: list[Stride] = []
    for k in range(len(hl) - 1):
        t0, t1 = float(hl[k]), float(hl[k + 1])
        dur = t1 - t0
        if not (MIN_STRIDE_MS <= dur <= MAX_STRIDE_MS):
            continue
        # Zyklus mit unbekannten Samples (Lücke, Nicht-Seitenansicht) ist nicht auswertbar
        mask = (series.t_ms >= t0) & (series.t_ms <= t1)
        if any(np.isnan(series.contact[leg][mask]).any() for leg in LEGS):
            continue
        phase: dict[str, float | None] = {"HL": 0.0}
        times: dict[str, float | None] = {"HL": t0}
        for leg in ("VL", "HR", "VR"):
            cand = on[leg][(on[leg] >= t0) & (on[leg] < t1)]
            if len(cand):
                times[leg] = float(cand[0])
                phase[leg] = (float(cand[0]) - t0) / dur
            else:
                times[leg] = None
                phase[leg] = None
        result.append(Stride(
            t_start=t0, t_end=t1,
            frame_start=series.frame_at(t0), frame_end=series.frame_at(t1),
            phase=phase, on_times=times,
        ))
    return result


def circular_distance(a: float, b: float) -> float:
    """Abstand zweier Phasen auf dem Einheitskreis (0…0.5)."""
    d = abs(a - b) % 1.0
    return min(d, 1.0 - d)


def lap_of(stride: Stride) -> float | None:
    """LAP = Phase VL relativ zu HL; Werte nahe 1 (VL kurz vor HL) werden negativ."""
    p = stride.phase.get("VL")
    if p is None:
        return None
    return p - 1.0 if p > 0.75 else p


def is_lateral_sequence(stride: Stride) -> bool:
    """Lateral-Fußfolge HL → VL → HR → VR (Hildebrand: LAP zwischen 0 und 50 %)?

    VL fußt nach HL und vor HR. Liegt die LAP außerhalb 0–50 % (z. B. −25 % bei HL→VR→HR→VL),
    ist es eine Diagonalfolge – im Tölt praktisch immer eine Links/Rechts-Verwechslung der
    Vorderbeine durch das Pose-Modell. Gleichzeitig fußende Paare (Pass/Trab, LAP ≈ 0/50 %)
    prüft der Aufrufer vorher.
    """
    lap = lap_of(stride)
    return lap is not None and 0.0 <= lap <= 0.5


# Links/rechts arbeiten bei symmetrischen Gangarten (Tölt, Trab, Pass, Schritt) im Gegentakt:
# HR fußt ~½ Zyklus nach HL, VR ~½ Zyklus nach VL. Weicht ein Zyklus um mehr als diese
# Toleranz ab, ist die Fußfolge physikalisch unmöglich (z. B. HL→VL→VR→HR) – typisch für
# ein falsch zugeordnetes verdecktes Bein. Solche Zyklen werden verworfen, nicht als
# Pass-/Trabeinlage gewertet.
_ANTIPHASE_TOL = 0.20


def is_plausible(s: Stride) -> bool:
    """Links/rechts im Gegentakt (siehe _ANTIPHASE_TOL)? Nur für vollständige Zyklen."""
    hr, vl, vr = s.phase["HR"], s.phase["VL"], s.phase["VR"]
    return (
        circular_distance(hr, 0.5) <= _ANTIPHASE_TOL
        and circular_distance(vr - vl, 0.5) <= _ANTIPHASE_TOL
    )


# ── Galopp-Fußfolge (R4.1: Galoppsprünge im Tölt) ──────────────────────────────
# Galopp ist ein Dreitakt mit Schwebephase (Clayton, USDF „Canter Oddities & Illusions“;
# Back & Clayton, Equine Locomotion, 2. Aufl. 2013). Rechtsgalopp:
#   1. HL (äußeres Hinterbein) → 2. HR + VL (diagonales Paar) → 3. VR (Führbein) → Schwebe.
# Linksgalopp spiegelbildlich: HR → HL + VR → VL → Schwebe.
# Das diagonale Paar fußt oft leicht dissoziiert (Hinterbein etwas vor dem Vorderbein).
#
# Unterscheidung von Messartefakten: Im Galopp liegen BEIDE Beinpaare – Hinter- und
# Vorderbeine – deutlich unter ½ Zyklus auseinander. Ein einzelnes falsch zugeordnetes
# oder verrauschtes Bein bricht im Tölt/Trab/Pass nur EIN Paar aus dem Gegentakt; das
# andere bleibt bei ~½. Ein Galopp-Muster entsteht aus einem Bein-Fehler also nicht.
# Abstand innerhalb eines Paars (Anteil des Zyklus): unter GALOPP_MIN_GAP wäre es ein
# gleichzeitiges Fußen (eher Doppel-Zuordnung), ab 0.5 − _ANTIPHASE_TOL gilt das Paar
# bereits als Gegentakt (plausibel symmetrisch).
GALOPP_MIN_GAP = 0.08
GALOPP_MAX_GAP = 0.5 - _ANTIPHASE_TOL
# Diagonales Paar gilt als gemeinsam fußend bis zu diesem Phasenabstand (etwas weiter
# als _SIMULTANEOUS_PHASE im Tölt-Scorer wegen der typischen diagonalen Dissoziation).
GALOPP_DIAGONAL_PHASE = 0.12

# Führung → (äußeres Hinterbein, inneres Hinterbein, diagonales Vorderbein, Führbein)
_GALOPP_LEGS = {
    "rechts": ("HL", "HR", "VL", "VR"),
    "links": ("HR", "HL", "VR", "VL"),
}


def galopp_lead(s: Stride, diagonal_tol: float = GALOPP_DIAGONAL_PHASE) -> str | None:
    """'rechts' / 'links', wenn ein vollständiger, nicht-symmetrischer Zyklus die
    Galopp-Fußfolge zeigt (siehe oben), sonst None."""
    if not s.complete or is_plausible(s):
        return None
    p = s.phase
    for lead, (h_out, h_in, v_diag, v_lead) in _GALOPP_LEGS.items():
        d_hind = (p[h_in] - p[h_out]) % 1.0
        d_front = (p[v_lead] - p[v_diag]) % 1.0
        d_susp = (p[h_out] - p[v_lead]) % 1.0  # Führbein → nächstes äußeres Hinterbein
        if (
            GALOPP_MIN_GAP <= d_hind < GALOPP_MAX_GAP
            and GALOPP_MIN_GAP <= d_front < GALOPP_MAX_GAP
            and circular_distance(p[h_in], p[v_diag]) < diagonal_tol
            and d_susp >= GALOPP_MIN_GAP
        ):
            return lead
    return None
