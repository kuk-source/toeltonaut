"""Wahl von Analyse- und Ausgabe-Takt pro Video (Sprint 2, R2.1).

Analyse-Stride: jedes n-te Quellbild geht durch Detektion + Pose-Estimation.
Ziel ≥ ~50 Hz, weil die Phasenauflösung (Sample-Intervall / Schrittdauer) sonst
für LAP-Unterklassen und Takt-Fehler zu grob ist.

Ausgabe-Stride: jedes m-te Quellbild landet im Ausgabevideo (~30 fps reichen zum
Ansehen und halten die Datei klein). m ist immer ein Vielfaches von n, damit jedes
Ausgabebild auch ein analysiertes Bild ist.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StridePlan:
    source_fps: float
    analysis_stride: int
    output_stride: int

    @property
    def analysis_hz(self) -> float:
        return self.source_fps / self.analysis_stride

    @property
    def output_fps(self) -> float:
        return self.source_fps / self.output_stride

    @property
    def output_every(self) -> int:
        """Jedes wievielte analysierte Bild ins Ausgabevideo geschrieben wird."""
        return self.output_stride // self.analysis_stride


def choose_strides(
    fps: float,
    fixed_stride: int | None = None,
    target_analysis_hz: float = 50.0,
    target_output_fps: float = 30.0,
) -> StridePlan:
    """Bestimmt Analyse- und Ausgabe-Stride.

    fixed_stride: fester Analyse-Stride (alte Konfiguration ``vid_stride: 2``);
    None = automatisch aus target_analysis_hz.
    Die Analyse-Rate fällt nie unter target_analysis_hz, solange die Quelle das hergibt
    (60 fps → 1, 120 fps → 2, 240 fps → 4, 30 fps → 1).
    """
    fps = fps if fps and fps > 0 else 25.0
    if fixed_stride is not None and fixed_stride >= 1:
        a = int(fixed_stride)
    else:
        a = max(1, int(fps // target_analysis_hz))
    analysed = fps / a
    k = max(1, round(analysed / target_output_fps)) if target_output_fps > 0 else 1
    return StridePlan(source_fps=fps, analysis_stride=a, output_stride=a * k)
