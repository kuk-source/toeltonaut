"""Huf-Validierung (Sprint 5, R5.3 „erst messen“).

Ein Mensch korrigiert in einem zusammenhängenden Abschnitt (~2 s) die vier
Fesselgelenke Frame für Frame. Aus beiden Datensätzen – Modell und Mensch – wird
dieselbe Huf-Zeitreihe gebaut und verglichen:

- Positionsfehler je Bein, auch relativ zur Hubhöhe (Bodenkontakt = unteres Viertel
  der Hubhöhe → ist der Fehler größer als ~25 % der Hubhöhe, ist die Kontakt-
  Erkennung vom Rauschen bestimmt)
- Foot-On-Zeitpunkte (ms), Beat-Abweichung je Zyklus (Takt), LAP je Zyklus
- Standphasenanteil je Bein (prüft R4.3 Hinterhand vs. Vorhand)

Damit lässt sich klären, ob z. B. Kappis „unregelmäßiger Takt“ echt ist oder aus
Keypoint-Fehlern kommt – und ob sich Fine-Tuning lohnt.
"""
from __future__ import annotations

import numpy as np

from .timeseries import LEGS, build_hoof_series, is_plausible, lap_of, strides

SEGMENT_MS = 2000.0
# Ab diesem Anteil geprüfter Frames wird ausgewertet
MIN_DONE_RATIO = 0.8
# Foot-On-Ereignisse gelten als dasselbe, wenn sie höchstens so weit auseinanderliegen
MATCH_MS = 120.0


def choose_segment(
    irregular_ranges: list[tuple[int, int]],
    frame_times: dict[int, float | None],
    analysed: set[int],
    fallback_start: int | None,
) -> tuple[int, int] | None:
    """Abschnitt von SEGMENT_MS mit möglichst vielen als unregelmäßig gemeldeten Zyklen.

    Kandidaten beginnen am Start eines solchen Zyklus; der Abschnitt muss vollständig
    aus analysierten Frames bestehen. Ohne Taktfehler: ab ``fallback_start``.
    """
    frames = sorted(f for f, t in frame_times.items() if t is not None)
    if not frames:
        return None

    def window(start: int) -> tuple[int, int] | None:
        t0 = frame_times[start]
        inside = [f for f in frames if t0 <= frame_times[f] <= t0 + SEGMENT_MS]
        if len(inside) < 2 or not all(f in analysed for f in inside):
            return None
        if frame_times[inside[-1]] - t0 < 0.9 * SEGMENT_MS:
            return None
        return inside[0], inside[-1]

    best: tuple[int, tuple[int, int]] | None = None
    for start, _ in sorted(irregular_ranges):
        if start not in frame_times or frame_times[start] is None:
            continue
        w = window(start)
        if w is None:
            continue
        n = sum(1 for a, b in irregular_ranges if a >= w[0] and b <= w[1])
        if best is None or n > best[0]:
            best = (n, w)
    if best:
        return best[1]
    if fallback_start is not None and fallback_start in frame_times:
        return window(fallback_start)
    return None


def _beat_dev(s) -> float:
    times = sorted(t for t in s.on_times.values() if t is not None) + [s.t_end]
    beats = [b - a for a, b in zip(times, times[1:])]
    return max(abs(b / s.duration_ms - 0.25) for b in beats)


def compare(
    frame_times: dict[int, float],
    model_y: dict[str, dict[int, float]],
    human_y: dict[str, dict[int, float]],
    irregular_phase: float = 0.10,
) -> dict:
    """Vergleicht Modell- und Menschen-Hufhöhen im Abschnitt (gleiche y-Normierung)."""
    tracks_m = {leg: [{"frame": f, "y_norm": y} for f, y in sorted(model_y[leg].items())] for leg in LEGS}
    tracks_h = {leg: [{"frame": f, "y_norm": y} for f, y in sorted(human_y[leg].items())] for leg in LEGS}
    sm = build_hoof_series(tracks_m, frame_times=frame_times)
    sh = build_hoof_series(tracks_h, frame_times=frame_times)

    legs: dict[str, dict] = {}
    for leg in LEGS:
        common = sorted(set(model_y[leg]) & set(human_y[leg]))
        hy = np.array([human_y[leg][f] for f in common])
        err = np.abs(np.array([model_y[leg][f] for f in common]) - hy)
        lift = float(np.percentile(hy, 90) - np.percentile(hy, 10)) if len(hy) >= 3 else None
        ev_m = [e.t_ms for e in sm.events if e.leg == leg]
        ev_h = [e.t_ms for e in sh.events if e.leg == leg]
        diffs = []
        for t in ev_h:
            if ev_m:
                d = min(ev_m, key=lambda x: abs(x - t)) - t
                if abs(d) <= MATCH_MS:
                    diffs.append(d)
        legs[leg] = {
            "frames": len(common),
            "error_median": round(float(np.median(err)), 4) if len(err) else None,
            "error_p90": round(float(np.percentile(err, 90)), 4) if len(err) else None,
            "lift": round(lift, 4) if lift is not None else None,
            "error_of_lift": round(float(np.median(err)) / lift, 3) if len(err) and lift else None,
            "foot_on_human": len(ev_h),
            "foot_on_model": len(ev_m),
            "foot_on_matched": len(diffs),
            "foot_on_offset_ms_median": round(float(np.median(diffs)), 1) if diffs else None,
            "foot_on_offset_ms_max": round(float(np.max(np.abs(diffs))), 1) if diffs else None,
            "stance_human": _r(sh.duty_factor(leg)),
            "stance_model": _r(sm.duty_factor(leg)),
        }

    def stride_rows(series):
        rows = []
        for s in strides(series):
            if s.complete and is_plausible(s):
                rows.append({"t_start": s.t_start, "frame_start": s.frame_start,
                             "beat_dev": _beat_dev(s), "lap": lap_of(s)})
        return rows

    rh, rm = stride_rows(sh), stride_rows(sm)
    paired = []
    for h in rh:
        m = min(rm, key=lambda r: abs(r["t_start"] - h["t_start"]), default=None)
        if m is None or abs(m["t_start"] - h["t_start"]) > MATCH_MS:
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

    stance = {
        who: {
            "hind": _r(mean2(s.duty_factor("HL"), s.duty_factor("HR"))),
            "front": _r(mean2(s.duty_factor("VL"), s.duty_factor("VR"))),
        }
        for who, s in (("human", sh), ("model", sm))
    }
    items = _verdict_items(legs, paired, stance)
    return {
        "legs": legs,
        "strides": paired,
        "strides_human": len(rh),
        "strides_model": len(rm),
        "stance": stance,
        "sample_interval_ms": _r(sh.sample_interval_ms, 2),
        "verdict": [_verdict_text(i) for i in items],
        "verdict_items": items,
    }


def _r(v, nd: int = 4):
    return None if v is None else round(float(v), nd)


# Kontaktband: Huf gilt im unteren Viertel seiner Hubhöhe als am Boden (timeseries.CONTACT_RATIO)
_CONTACT_BAND = 0.25


def _verdict_items(legs: dict, paired: list[dict], stance: dict) -> list[dict]:
    """Strukturierte Schlussfolgerungen ``{code, params}`` – das Frontend übersetzt sie.

    Codes:
    - ``keypoint_error_high`` / ``keypoint_error_ok``: params ``pct`` (größter Fehler in %
      der Hubhöhe), ``leg`` (Bein mit dem größten Fehler), ``band_pct`` (Kontaktband in %)
    - ``takt_agreement``: params ``model_irregular``, ``human_irregular``, ``agree``, ``total``
    - ``stance_compare``: params ``model_hind``, ``model_front``, ``human_hind``,
      ``human_front`` (Standphase in %, gerundet)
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
    if c == "stance_compare":
        return (
            f"Standphase hinten/vorn: Modell {p['model_hind']} %/{p['model_front']} %, "
            f"korrigiert {p['human_hind']} %/{p['human_front']} %."
        )
    raise ValueError(c)


def _verdict(legs: dict, paired: list[dict], stance: dict) -> list[str]:
    """Kurze, vorsichtige Schlussfolgerungen (deutsch) – keine Wertung über die Daten hinaus."""
    return [_verdict_text(i) for i in _verdict_items(legs, paired, stance)]
