"""Automatischer Analyse-/Ausgabe-Takt (app/strides.py, Sprint 2 R2.1)."""
import pytest

from app.gait_detector import GaitDetector
from app.strides import choose_strides


@pytest.mark.parametrize("fps, analysis, output", [
    (60.0, 1, 2),      # jedes Bild analysieren, jedes 2. ausgeben (30 fps)
    (59.94, 1, 2),
    (120.0, 2, 4),     # 60 Hz Analyse, 30 fps Ausgabe
    (240.0, 4, 8),
    (30.0, 1, 1),
    (25.0, 1, 1),
    (50.0, 1, 2),      # 25 fps Ausgabe
])
def test_auto_strides(fps, analysis, output):
    plan = choose_strides(fps)
    assert (plan.analysis_stride, plan.output_stride) == (analysis, output)
    assert plan.analysis_hz >= min(fps, 50.0) - 1e-9
    assert plan.output_stride % plan.analysis_stride == 0


def test_fixed_stride_keeps_old_behaviour():
    plan = choose_strides(60.0, fixed_stride=2)
    assert (plan.analysis_stride, plan.output_stride, plan.output_every) == (2, 2, 1)
    assert plan.output_fps == pytest.approx(30.0)


def test_invalid_fps_falls_back():
    plan = choose_strides(0.0)
    assert plan.source_fps == 25.0 and plan.analysis_stride == 1


def test_gait_detector_windows_scale_with_rate():
    ref = GaitDetector(fps=60.0, vid_stride=2)    # 30 Hz – Referenz, unverändert
    fast = GaitDetector(fps=60.0, vid_stride=1)   # 60 Hz – gleiche Dauer, doppelt so viele Bilder
    assert (ref.WINDOW, ref.MIN_FRAMES, ref.MIN_STANCE_FRAMES, ref.smooth_window) == (30, 10, 3, 5)
    assert (fast.WINDOW, fast.MIN_FRAMES, fast.MIN_STANCE_FRAMES) == (60, 20, 6)
    assert fast.smooth_window % 2 == 1 and fast.smooth_window >= 9
    assert GaitDetector.WINDOW == 30   # Klassenwert bleibt Referenz
