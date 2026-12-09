"""Huf-Validierung (Sprint 5, R5.3 „erst messen“; Review W3).

Ein Mensch korrigiert in mehreren Abschnitten (je ~2 s) die vier Fesselgelenke Frame
für Frame. Verglichen wird gegen die **Produktions-Zeitreihe**:

- Modell: Huf-Zeitreihe des gesamten bewerteten Videos – exakt wie ToltScorer
  (``build_hoof_series`` mit denselben Frames, Zeiten und Ausschlüssen) – und erst danach
  auf die Abschnitte eingeschränkt. Die rollende Bodenlinie (2 s) hat so dieselben
  Randbedingungen wie im Score.
- Mensch: dieselbe Zeitreihe, nur dass in den Abschnitten die Modellwerte durch die
  Korrekturen ersetzt werden (verdeckt / nicht korrigiert = Lücke). Gleiche Parameter,
  gleiche Kontakt-Heuristik (unteres Viertel der Hubhöhe).

Wichtig: Die Kontakt-Heuristik ist für beide gleich. Die Validierung misst also den
Keypoint-Fehler und dessen Wirkung auf Foot-On, Takt und Standphase – **nicht** den
echten Bodenkontakt (dafür bräuchte es Kraftmessplatte/Hochgeschwindigkeitsvideo).

Ausgewertet werden:
- Positionsfehler je Bein, auch relativ zur Hubhöhe (Fehler > ~25 % der Hubhöhe →
  Kontakt-Erkennung vom Rauschen bestimmt)
- Foot-On-Versatz als Verteilung (Median, p90) bei 1:1-Zuordnung innerhalb MATCH_MS,
  dazu unzugeordnete Ereignisse je Seite
- Taktabweichung und LAP je Zyklus, Standphasenanteil je Bein (R4.3)

Abschnitte (``choose_segments``): (a) meiste gemeldete Taktfehler, (b) einer ohne
gemeldete Fehler, (c) einer aus einem anderen Durchgang/einer anderen Lage
(Anfang/Mitte/Ende) – überlappungsfrei, jeweils vollständig analysiert.
"""
from __future__ import annotations

import bisect

import numpy as np

from .timeseries import LEGS, HoofSeries, build_hoof_series, is_plausible, lap_of, strides

SEGMENT_MS = 2000.0
# Anzahl automatisch gewählter Abschnitte
N_SEGMENTS = 3
# Ab diesem Anteil geprüfter Frames wird ein Abschnitt ausgewertet
MIN_DONE_RATIO = 0.8
# Foot-On-Ereignisse gelten als dasselbe, wenn sie höchstens so weit auseinanderliegen
# (≈ 2,5 Samples bei 60 Hz, < 1/10 eines Tölt-Zyklus)
MATCH_MS = 40.0
# Zyklen (Start = HL-Foot-On) werden gepaart, wenn ihre Starts so nah liegen – hier geht es
# um denselben Zyklus, nicht um die Fußungsgenauigkeit (die misst MATCH_MS)
STRIDE_PAIR_MS = 100.0

KIND_MOST_ERRORS = "most_errors"
KIND_NO_ERRORS = "no_errors"
KIND_OTHER = "other_pass"
KIND_MANUAL = "manual"


# ── Abschnittswahl ───────────────────────────────────────────────────────────

def analysed_runs(frame_times: dict[int, float | None], analysed: set[int]) -> list[list[int]]:
    """Durchgänge: zusammenhängende Folgen analysierter Frames (ohne Zeitlücke)."""
    frames = sorted(f for f, t in frame_times.items() if t is not None)
    if not frames:
        return []
    dts = np.diff([frame_times[f] for f in frames])
    dts = dts[dts > 0]
    max_gap = 3.0 * (float(np.median(dts)) if len(dts) else 40.0)
    runs: list[list[int]] = []
    cur: list[int] = []
    for f in frames:
        if f in analysed and cur and frame_times[f] - frame_times[cur[-1]] <= max_gap:
            cur.append(f)
            continue
        if cur:
            runs.append(cur)
        cur = [f] if f in analysed else []
    if cur:
        runs.append(cur)
    return runs


def _windows(runs: list[list[int]], frame_times: dict) -> list[dict]:
    """Alle Fenster von SEGMENT_MS (≥ 90 %), die ganz in einem Durchgang liegen."""
    out = []
    for r, run in enumerate(runs):
        times = [frame_times[f] for f in run]
        t_lo, t_hi = times[0], times[-1]
        for i, t0 in enumerate(times):
            j = bisect.bisect_right(times, t0 + SEGMENT_MS) - 1
            if times[j] - t0 < 0.9 * SEGMENT_MS:
                break
            center = (t0 + times[j]) / 2
            rel = (center - t_lo) / (t_hi - t_lo) if t_hi > t_lo else 0.5
            out.append({"run": r, "a": run[i], "b": run[j], "t0": t0, "t1": times[j],
                        "bucket": min(2, int(rel * 3)), "rel": rel})
    return out


def _overlaps(w: dict, chosen: list[dict]) -> bool:
    return any(not (w["b"] < c["a"] or c["b"] < w["a"]) for c in chosen)


def choose_segments(
    irregular_ranges: list[tuple[int, int]],
    frame_times: dict[int, float | None],
    analysed: set[int],
    n: int = N_SEGMENTS,
) -> list[dict]:
    """Bis zu ``n`` überlappungsfreie Abschnitte à SEGMENT_MS, vollständig analysiert.

    (a) ``most_errors``: meiste ganz enthaltene, als unregelmäßig gemeldete Zyklen
    (b) ``no_errors``: kein gemeldeter Taktfehler berührt den Abschnitt – möglichst
        in einem anderen Durchgang, sonst nahe der Mitte eines Durchgangs
    (c) ``other_pass``: möglichst ein noch nicht genutzter Durchgang und eine noch
        nicht genutzte Lage (Anfang/Mitte/Ende); füllt auch fehlende (a)/(b) auf.

    Ergebnis: ``[{"start_frame", "end_frame", "kind"}]`` in zeitlicher Reihenfolge.
    """
    runs = analysed_runs(frame_times, analysed)
    wins = _windows(runs, frame_times)
    if not wins:
        return []
    for w in wins:
        w["inside"] = sum(1 for a, b in irregular_ranges if a >= w["a"] and b <= w["b"])
        w["touch"] = sum(1 for a, b in irregular_ranges if not (b < w["a"] or a > w["b"]))
    chosen: list[dict] = []

    def take(w: dict | None, kind: str) -> None:
        if w is not None:
            chosen.append({**w, "kind": kind})

    most = [w for w in wins if w["inside"] > 0]
    take(max(most, key=lambda w: (w["inside"], w["touch"], -w["t0"])) if most else None,
         KIND_MOST_ERRORS)

    used_runs = {c["run"] for c in chosen}
    clean = [w for w in wins if w["touch"] == 0 and not _overlaps(w, chosen)]
    take(min(clean, key=lambda w: (w["run"] in used_runs, abs(w["rel"] - 0.5), w["t0"]))
         if clean else None, KIND_NO_ERRORS)

    while len(chosen) < n:
        used_runs = {c["run"] for c in chosen}
        used_buckets = {c["bucket"] for c in chosen}
        # Kandidaten je Durchgang: erstes, mittleres und letztes Fenster
        cands = []
        for r in range(len(runs)):
            rw = [w for w in wins if w["run"] == r and not _overlaps(w, chosen)]
            if not rw:
                continue
            for target in (0.0, 0.5, 1.0):
                cands.append(min(rw, key=lambda w, t=target: abs(w["rel"] - t)))
        if not cands:
            break
        take(min(cands, key=lambda w: (w["run"] in used_runs, w["bucket"] in used_buckets,
                                       -len(runs[w["run"]]), w["t0"])), KIND_OTHER)

    chosen.sort(key=lambda c: c["t0"])
    return [{"start_frame": int(c["a"]), "end_frame": int(c["b"]), "kind": c["kind"]}
            for c in chosen[:n]]


def normalize_segments(raw) -> list[dict]:
    """Gespeichertes ``videos.validation_segment`` lesen: neue Form ``{"segments": [...]}``
    oder alte Einzelform ``{"start_frame", "end_frame"}`` (→ ein Abschnitt ``manual``)."""
    if not isinstance(raw, dict):
        return []
    items = raw.get("segments") if isinstance(raw.get("segments"), list) else [raw]
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        try:
            a, b = int(it["start_frame"]), int(it["end_frame"])
        except (KeyError, TypeError, ValueError):
            continue
        if b > a:
            out.append({"start_frame": a, "end_frame": b, "kind": str(it.get("kind") or KIND_MANUAL)})
    out.sort(key=lambda s: s["start_frame"])
    return out


# ── Vergleich ────────────────────────────────────────────────────────────────

def _tracks(ys: dict[str, dict[int, float]]) -> dict[str, list]:
    return {leg: [{"frame": f, "y_norm": y} for f, y in sorted(ys.get(leg, {}).items())] for leg in LEGS}


def hybrid_tracks(
    model_tracks: dict[str, list],
    human_y: dict[str, dict[int, float]],
    ranges: list[tuple[int, int]],
) -> dict[str, list]:
    """Modellspuren des ganzen Videos; in den Abschnitten nur die Korrekturen (sonst Lücke)."""
    def inside(f: int) -> bool:
        return any(a <= f <= b for a, b in ranges)

    out: dict[str, list] = {}
    for leg in LEGS:
        pts = {}
        for p in model_tracks.get(leg, []):
            f = int(p.frame) if hasattr(p, "frame") else int(p["frame"])
            if not inside(f):
                pts[f] = float(p.y_norm) if hasattr(p, "y_norm") else float(p["y_norm"])
        for f, y in human_y.get(leg, {}).items():
            if inside(f):
                pts[f] = y
        out[leg] = [{"frame": f, "y_norm": y} for f, y in sorted(pts.items())]
    return out


def _beat_dev(s) -> float:
    times = sorted(t for t in s.on_times.values() if t is not None) + [s.t_end]
    beats = [b - a for a, b in zip(times, times[1:])]
    return max(abs(b / s.duration_ms - 0.25) for b in beats)


def _match(ev_h: list[float], ev_m: list[float]) -> list[tuple[float, float]]:
    """1:1-Zuordnung, kleinste Abstände zuerst, höchstens MATCH_MS."""
    pairs = sorted(((abs(m - h), i, j) for i, h in enumerate(ev_h) for j, m in enumerate(ev_m)
                    if abs(m - h) <= MATCH_MS))
    used_h: set[int] = set()
    used_m: set[int] = set()
    out = []
    for _, i, j in pairs:
        if i in used_h or j in used_m:
            continue
        used_h.add(i)
        used_m.add(j)
        out.append((ev_h[i], ev_m[j]))
    return out


def _offset_stats(diffs: list[float]) -> dict:
    a = np.abs(np.array(diffs)) if diffs else np.array([])
    return {
        "offset_ms_median": round(float(np.median(diffs)), 1) if diffs else None,
        "offset_ms_abs_median": round(float(np.median(a)), 1) if diffs else None,
        "offset_ms_p90": round(float(np.percentile(a, 90)), 1) if diffs else None,
        "offset_ms_max": round(float(np.max(a)), 1) if diffs else None,
    }


def compare_series(
    sm: HoofSeries,
    sh: HoofSeries,
    ranges: list[tuple[int, int]],
    model_y: dict[str, dict[int, float]],
    human_y: dict[str, dict[int, float]],
    frame_times: dict[int, float | None],
    irregular_phase: float = 0.10,
) -> dict:
    """Vergleicht Modell- (``sm``) und Menschen-Zeitreihe (``sh``) in den Abschnitten ``ranges``
    (Frame-Bereiche, inklusive). ``model_y``/``human_y``: Rohwerte der geprüften Frames für
    den Positionsfehler."""
    def in_ranges(f: int) -> bool:
        return any(a <= f <= b for a, b in ranges)

    def t_of(f: int) -> float:
        t = frame_times.get(f)
        if t is not None:
            return float(t)
        return float(sm.t_ms[int(np.argmin(np.abs(sm.frame_nr - f)))])

    t_ranges = [(t_of(a), t_of(b)) for a, b in ranges]

    def in_t(t: float, pad: float = 0.0) -> bool:
        return any(ta - pad <= t <= tb + pad for ta, tb in t_ranges)

    mask_m = np.array([in_ranges(int(f)) for f in sm.frame_nr], dtype=bool)
    mask_h = np.array([in_ranges(int(f)) for f in sh.frame_nr], dtype=bool)

    def stance(series: HoofSeries, mask: np.ndarray, leg: str):
        c = series.contact[leg][mask]
        c = c[~np.isnan(c)]
        return float(np.mean(c)) if len(c) else None

    legs: dict[str, dict] = {}
    all_diffs: list[float] = []
    tot = {"human": 0, "model": 0, "matched": 0}
    for leg in LEGS:
        common = sorted(f for f in set(model_y.get(leg, {})) & set(human_y.get(leg, {})) if in_ranges(f))
        hy = np.array([human_y[leg][f] for f in common])
        err = np.abs(np.array([model_y[leg][f] for f in common]) - hy)
        lift = float(np.percentile(hy, 90) - np.percentile(hy, 10)) if len(hy) >= 3 else None
        ev_h = [e.t_ms for e in sh.events if e.leg == leg and in_t(e.t_ms)]
        # Modell-Ereignisse knapp außerhalb dürfen Partner sein, zählen aber nicht als „überzählig“
        ev_m_all = [e.t_ms for e in sm.events if e.leg == leg and in_t(e.t_ms, MATCH_MS)]
        ev_m = [t for t in ev_m_all if in_t(t)]
        pairs = _match(ev_h, ev_m_all)
        diffs = [m - h for h, m in pairs]
        matched_m_inside = sum(1 for _, m in pairs if in_t(m))
        all_diffs += diffs
        tot["human"] += len(ev_h)
        tot["model"] += len(ev_m)
        tot["matched"] += len(pairs)
        st = _offset_stats(diffs)
        legs[leg] = {
            "frames": len(common),
            "error_median": round(float(np.median(err)), 4) if len(err) else None,
            "error_p90": round(float(np.percentile(err, 90)), 4) if len(err) else None,
            "lift": round(lift, 4) if lift is not None else None,
            "error_of_lift": round(float(np.median(err)) / lift, 3) if len(err) and lift else None,
            "foot_on_human": len(ev_h),
            "foot_on_model": len(ev_m),
            "foot_on_matched": len(pairs),
            "foot_on_unmatched_human": len(ev_h) - len(pairs),
            "foot_on_unmatched_model": len(ev_m) - matched_m_inside,
            "foot_on_offset_ms_median": st["offset_ms_median"],
            "foot_on_offset_ms_p90": st["offset_ms_p90"],
            "foot_on_offset_ms_max": st["offset_ms_max"],
            "stance_human": _r(stance(sh, mask_h, leg)),
            "stance_model": _r(stance(sm, mask_m, leg)),
        }

    def stride_rows(series):
        rows = []
        for s in strides(series):
            if not any(ta <= s.t_start and s.t_end <= tb for ta, tb in t_ranges):
                continue
            if s.complete and is_plausible(s):
                rows.append({"t_start": s.t_start, "frame_start": s.frame_start,
                             "beat_dev": _beat_dev(s), "lap": lap_of(s)})
        return rows

    rh, rm = stride_rows(sh), stride_rows(sm)
    paired = []
    for h in rh:
        m = min(rm, key=lambda r: abs(r["t_start"] - h["t_start"]), default=None)
        if m is None or abs(m["t_start"] - h["t_start"]) > STRIDE_PAIR_MS:
            m = None
        paired.append({
            "frame_start": h["frame_start"],
            "beat_dev_human": round(h["beat_dev"], 3),
            "beat_dev_model": round(m["beat_dev"], 3) if m else None,
            "irregular_human": h["beat_dev"] > irregular_phase,
            "irregular_model": (m["beat_dev"] > irregular_phase) if m else None,
            "lap_human": _r(h["lap"]),
            "lap_model": _r(m["lap"]) if m else None,
        })

    def mean2(a, b):
        return None if a is None or b is None else (a + b) / 2

    stance_sum = {
        who: {
            "hind": _r(mean2(stance(s, mk, "HL"), stance(s, mk, "HR"))),
            "front": _r(mean2(stance(s, mk, "VL"), stance(s, mk, "VR"))),
        }
        for who, s, mk in (("human", sh, mask_h), ("model", sm, mask_m))
    }
    foot_on = {
        "match_ms": MATCH_MS,
        "human": tot["human"],
        "model": tot["model"],
        "matched": tot["matched"],
        "unmatched_human": sum(v["foot_on_unmatched_human"] for v in legs.values()),
        "unmatched_model": sum(v["foot_on_unmatched_model"] for v in legs.values()),
        **_offset_stats(all_diffs),
    }
    human_frames = sorted({f for leg in LEGS for f in human_y.get(leg, {}) if in_ranges(f)})
    ht = np.diff([t_of(f) for f in human_frames]) if len(human_frames) > 1 else np.array([])
    ht = ht[ht > 0]
    model_dt = np.diff(sm.t_ms[mask_m]) if mask_m.sum() > 1 else np.array([])
    model_dt = model_dt[model_dt > 0]
    items = _verdict_items(legs, paired, stance_sum, foot_on)
    return {
        "legs": legs,
        "foot_on": foot_on,
        "strides": paired,
        "strides_human": len(rh),
        "strides_model": len(rm),
        "stance": stance_sum,
        "sample_interval_ms": _r(float(np.median(model_dt)), 2) if len(model_dt) else None,
        "human_interval_ms": _r(float(np.median(ht)), 2) if len(ht) else None,
        "verdict": [_verdict_text(i) for i in items],
        "verdict_items": items,
    }


def compare(
    frame_times: dict[int, float],
    model_y: dict[str, dict[int, float]],
    human_y: dict[str, dict[int, float]],
    irregular_phase: float = 0.10,
) -> dict:
    """Vergleich ohne Kontext (nur der Abschnitt selbst) – für Tests und Einzelabschnitte.

    Die Produktion nutzt ``compare_series`` mit der Zeitreihe des ganzen Videos.
    """
    sm = build_hoof_series(_tracks(model_y), frame_times=frame_times)
    sh = build_hoof_series(_tracks(human_y), frame_times=frame_times)
    frames = sorted(frame_times)
    return compare_series(sm, sh, [(frames[0], frames[-1])], model_y, human_y, frame_times,
                          irregular_phase)


def _r(v, nd: int = 4):
    return None if v is None else round(float(v), nd)


# Kontaktband: Huf gilt im unteren Viertel seiner Hubhöhe als am Boden (timeseries.CONTACT_RATIO)
_CONTACT_BAND = 0.25


def _verdict_items(legs: dict, paired: list[dict], stance: dict, foot_on: dict | None = None) -> list[dict]:
    """Strukturierte Schlussfolgerungen ``{code, params}`` – das Frontend übersetzt sie.

    Codes:
    - ``keypoint_error_high`` / ``keypoint_error_ok``: params ``pct`` (größter Fehler in %
      der Hubhöhe), ``leg`` (Bein mit dem größten Fehler), ``band_pct`` (Kontaktband in %)
    - ``takt_agreement``: params ``model_irregular``, ``human_irregular``, ``agree``, ``total``
    - ``stance_compare``: params ``model_hind``, ``model_front``, ``human_hind``,
      ``human_front`` (Standphase in %, gerundet)
    - ``foot_on_offset``: params ``matched``, ``human``, ``model``, ``unmatched_human``,
      ``unmatched_model``, ``median``/``p90`` (Versatz Modell − Korrektur in ms, p90 betragsmäßig),
      ``match_ms``
    """
    out: list[dict] = []
    rel = [v["error_of_lift"] for v in legs.values() if v["error_of_lift"] is not None]
    if rel:
        worst = max(legs, key=lambda k: legs[k]["error_of_lift"] or 0)
        out.append({
            "code": "keypoint_error_high" if max(rel) > _CONTACT_BAND else "keypoint_error_ok",
            "params": {"pct": round(max(rel) * 100), "leg": worst,
                       "band_pct": round(_CONTACT_BAND * 100)},
        })
    if foot_on and foot_on["human"]:
        out.append({"code": "foot_on_offset", "params": {
            "matched": foot_on["matched"], "human": foot_on["human"], "model": foot_on["model"],
            "unmatched_human": foot_on["unmatched_human"],
            "unmatched_model": foot_on["unmatched_model"],
            "median": round(foot_on["offset_ms_median"]) if foot_on["offset_ms_median"] is not None else "–",
            "p90": round(foot_on["offset_ms_p90"]) if foot_on["offset_ms_p90"] is not None else "–",
            "match_ms": round(foot_on["match_ms"]),
        }})
    both = [p for p in paired if p["irregular_model"] is not None]
    if both:
        out.append({"code": "takt_agreement", "params": {
            "model_irregular": sum(p["irregular_model"] for p in both),
            "human_irregular": sum(p["irregular_human"] for p in both),
            "agree": sum(p["irregular_model"] == p["irregular_human"] for p in both),
            "total": len(both),
        }})
    h, m = stance["human"], stance["model"]
    if None not in (h["hind"], h["front"], m["hind"], m["front"]):
        out.append({"code": "stance_compare", "params": {
            "model_hind": round(m["hind"] * 100), "model_front": round(m["front"] * 100),
            "human_hind": round(h["hind"] * 100), "human_front": round(h["front"] * 100),
        }})
    return out


def _verdict_text(item: dict) -> str:
    """Deutscher Satz zu einem Eintrag (Rückwärtskompatibilität des Felds ``verdict``)."""
    c, p = item["code"], item["params"]
    if c == "keypoint_error_high":
        return (
            f"Keypoint-Fehler bis {p['pct']} % der Hubhöhe ({p['leg']}) – größer als das "
            f"Kontaktband ({p['band_pct']} %); Bodenkontakt-Erkennung ist dort vom Modellfehler bestimmt."
        )
    if c == "keypoint_error_ok":
        return (
            f"Keypoint-Fehler höchstens {p['pct']} % der Hubhöhe – kleiner als das "
            f"Kontaktband ({p['band_pct']} %); Modell reicht für die Kontakt-Erkennung."
        )
    if c == "takt_agreement":
        n = p["total"]
        return (
            f"Takt: Modell meldet {p['model_irregular']}/{n} Zyklen unregelmäßig, nach den "
            f"Korrekturen {p['human_irregular']}/{n} (Übereinstimmung {p['agree']}/{n})."
        )
    if c == "foot_on_offset":
        return (
            f"Fußungen: {p['matched']}/{p['human']} korrigierte Foot-Ons haben ein Modell-Gegenstück "
            f"innerhalb ±{p['match_ms']} ms (Versatz Median {p['median']} ms, p90 {p['p90']} ms); "
            f"ohne Gegenstück: {p['unmatched_human']} korrigiert, {p['unmatched_model']} Modell."
        )
    if c == "stance_compare":
        return (
            f"Standphase hinten/vorn: Modell {p['model_hind']} %/{p['model_front']} %, "
            f"korrigiert {p['human_hind']} %/{p['human_front']} %."
        )
    raise ValueError(c)


def _verdict(legs: dict, paired: list[dict], stance: dict, foot_on: dict | None = None) -> list[str]:
    """Kurze, vorsichtige Schlussfolgerungen (deutsch) – keine Wertung über die Daten hinaus."""
    return [_verdict_text(i) for i in _verdict_items(legs, paired, stance, foot_on)]
