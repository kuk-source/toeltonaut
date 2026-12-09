"""
Seitenansicht-Erkennung aus Keypoints – ergänzt den Bbox-Test im VideoProcessor.

Problem: Der Bbox-Test (Box breiter als hoch) lässt schräge Ansichten durch, wenn das
Pferd z. B. diagonal auf die Kamera zukommt. Dort ordnet das Pose-Modell das verdeckte
Bein auf der abgewandten Seite oft falsch zu → Phantom-Pass-/Trabeinlagen
(Kappi-Testvideo, Dez 2026: alle 7 „Pass-Einlagen“ lagen in schrägen Abschnitten).

Maß: waagerechte Rumpflänge (Oberarm/Ellbogen ↔ Oberschenkel/Stifle) geteilt durch die
Höhe des Hüfthöckers über dem tiefsten Huf. Perspektivische Verkürzung der Rumpflänge
macht das Verhältnis bei schrägem Blick kleiner; Abstand zur Kamera kürzt sich heraus.

Kalibrierung (nur 1 Video, Islandpferd mit Reiterin, SuperAnimal-Keypoints):
  echte Seitenansicht   Median 0,84–0,90 (p10 0,74)
  schräg (≈30–45°)      Median 0,58–0,69
Einzelbilder streuen (Beinschwung verschiebt die Oberschenkelpunkte) → gleitender
Median über ~0,5 s, Schwelle dazwischen.
"""
from __future__ import annotations

import numpy as np

MIN_TRUNK_RATIO = 0.72
"""Unter diesem (geglätteten) Verhältnis gilt ein Frame als schräg/nicht auswertbar."""
SMOOTH_WINDOW_MS = 500.0
MIN_CONFIDENCE = 0.3

_HOOVES = ("Nearfrontfetlock", "Offfrontfetlock", "Nearhindfetlock", "Offhindfetlock")


def trunk_ratio(kps: list[dict], aspect: float = 16 / 9) -> float | None:
    """Rumpflänge / Hüfthöhe eines Frames; None, wenn die Punkte unsicher sind.

    kps    : [{name, x, y, confidence}] mit bildnormierten Koordinaten
    aspect : Bildbreite / Bildhöhe (x und y sind getrennt normiert)
    """
    k = {e.get("name"): e for e in kps}
    need = ("Elbow", "Stifle", "Hip", *_HOOVES)
    if any(n not in k for n in need):
        return None
    if min(k[n].get("confidence", 0.0) for n in ("Elbow", "Stifle", "Hip")) < MIN_CONFIDENCE:
        return None
    ground = max(k[h]["y"] for h in _HOOVES)
    height = ground - k["Hip"]["y"]
    if height <= 0.01:
        return None
    return abs(k["Stifle"]["x"] - k["Elbow"]["x"]) * aspect / height


def oblique_frames(
    samples: list[tuple[int, float, list[dict]]],
    aspect: float = 16 / 9,
    threshold: float = MIN_TRUNK_RATIO,
    window_ms: float = SMOOTH_WINDOW_MS,
) -> set[int]:
    """Frames, deren geglättetes Rumpf-Verhältnis unter der Schwelle liegt.

    samples: [(frame_nr, timestamp_ms, keypoints)] – Frames ohne verwertbare Punkte
    werden nicht markiert (Entscheidung bleibt beim Bbox-Test).
    """
    pts = [(f, t, r) for f, t, kps in samples
           if t is not None and (r := trunk_ratio(kps, aspect)) is not None]
    if not pts:
        return set()
    t = np.array([p[1] for p in pts], dtype=float)
    r = np.array([p[2] for p in pts], dtype=float)
    half = window_ms / 2.0
    lo = np.searchsorted(t, t - half, side="left")
    hi = np.searchsorted(t, t + half, side="right")
    smooth = np.array([np.median(r[a:b]) for a, b in zip(lo, hi)])
    return {pts[i][0] for i in np.nonzero(smooth < threshold)[0]}
