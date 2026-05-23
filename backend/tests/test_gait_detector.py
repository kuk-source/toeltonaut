import math
import pytest
from app.gait_detector import GaitDetector


BBOX = (0, 0, 200, 300)  # x1, y1, x2, y2 — bbox height = 300


def _make_keypoints(lf_y: int, rf_y: int, lh_y: int, rh_y: int) -> list[tuple[int, int, float]]:
    """Build a minimal 17-keypoint list with the four fetlock positions set.
    Returns (x, y, confidence) tuples.
    v0.1 schema: indices 11=LF, 13=RF, 15=LH, 16=RH (old 31KP).
    v0.2 schema would use 3,6,14,19 – not tested here."""
    kpts = [(100, 100, 1.0)] * 17
    kpts[11] = (100, lf_y, 0.95)
    kpts[13] = (100, rf_y, 0.95)
    kpts[15] = (100, lh_y, 0.95)
    kpts[16] = (100, rh_y, 0.95)
    return kpts


def test_too_few_frames_returns_unknown():
    detector = GaitDetector()
    for _ in range(5):  # less than MIN_FRAMES=10
        kpts = _make_keypoints(250, 250, 250, 250)
        detector.update(kpts, BBOX)
    result = detector.detect()
    assert result.name == "---"
    assert result.confidence == 0.0


def test_stationary_horse_returns_unknown_or_schritt():
    """Very small variance → v0.1-Pfad: 'Nicht erkannt' (keine Bbox-Bewegung).
    Mit LAP-fähigen Keypoints (v0.2+) und Bodenlinie könnte 'Schritt' kommen.
    """
    detector = GaitDetector()
    for _ in range(30):
        kpts = _make_keypoints(250, 251, 250, 251)
        detector.update(kpts, BBOX)
    result = detector.detect()
    # Stationäres Pferd ohne Bbox-Bewegung → v0.1-Pfad: 'Nicht erkannt'
    # Bei v0.2-Keypoints mit mean_var > 0.0003 könnte es 'Schritt' werden
    assert result.name in ("Nicht erkannt", "Schritt", "---")


def test_lateral_sync_returns_toelt():
    """LF in phase with LH, RF in phase with RH, but LF/RF offset by π/2 → high lat_sync, low diag_sync → Tölt."""
    detector = GaitDetector()
    for i in range(60):  # 2 full cycles for reliable correlation
        t = i / 30.0
        h = BBOX[3]  # 300
        # Lateral left pair in phase (phase 0); lateral right pair offset by π/2
        lf_y = int(h * (0.7 + 0.18 * math.sin(2 * math.pi * t)))
        lh_y = int(h * (0.7 + 0.18 * math.sin(2 * math.pi * t)))              # same as LF
        rf_y = int(h * (0.7 + 0.18 * math.sin(2 * math.pi * t + math.pi / 2)))
        rh_y = int(h * (0.7 + 0.18 * math.sin(2 * math.pi * t + math.pi / 2)))  # same as RF
        kpts = _make_keypoints(lf_y, rf_y, lh_y, rh_y)
        detector.update(kpts, BBOX)
    result = detector.detect()
    assert result.name in ("Tölt", "Rennpass"), f"Expected Tölt/Rennpass, got {result}"


def test_diagonal_sync_returns_trab():
    """LF in phase with RH, RF in phase with LH, offset by π/2 → high diag_sync, low lat_sync → Trab."""
    detector = GaitDetector()
    for i in range(60):  # 2 full cycles
        t = i / 30.0
        h = BBOX[3]
        # Diagonal pair 1 (LF + RH) in phase (phase 0)
        # Diagonal pair 2 (RF + LH) in phase (phase π/2)
        lf_y = int(h * (0.7 + 0.18 * math.sin(2 * math.pi * t)))
        rh_y = int(h * (0.7 + 0.18 * math.sin(2 * math.pi * t)))              # same as LF
        rf_y = int(h * (0.7 + 0.18 * math.sin(2 * math.pi * t + math.pi / 2)))
        lh_y = int(h * (0.7 + 0.18 * math.sin(2 * math.pi * t + math.pi / 2)))  # same as RF
        kpts = _make_keypoints(lf_y, rf_y, lh_y, rh_y)
        detector.update(kpts, BBOX)
    result = detector.detect()
    assert result.name == "Trab", f"Expected Trab, got {result}"


def test_reset_via_new_instance():
    """Two independent instances don't share state."""
    d1 = GaitDetector()
    d2 = GaitDetector()
    for _ in range(30):
        kpts = _make_keypoints(250, 250, 250, 250)
        d1.update(kpts, BBOX)
    # d2 has no frames
    assert d2.detect().name == "---"
    # v0.1-Pfad ohne Bbox-Bewegung → 'Nicht erkannt'
    assert d1.detect().name in ("Nicht erkannt", "---")
