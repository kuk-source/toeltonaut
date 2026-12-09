"""Seitenansicht-Erkennung aus Keypoints (app/side_view.py)."""
from app.side_view import oblique_frames, trunk_ratio

ASPECT = 16 / 9


def _kps(trunk_px: float, height_px: float = 200.0, conf: float = 0.9) -> list[dict]:
    """Frame 1920×1080: Ellbogen/Stifle waagerecht trunk_px auseinander, Hüfte height_px über Boden."""
    ground_y = 0.8
    hip_y = ground_y - height_px / 1080
    e = lambda n, x, y, c=conf: {"name": n, "x": x, "y": y, "confidence": c}
    return [
        e("Elbow", 0.4, 0.6), e("Stifle", 0.4 + trunk_px / 1920, 0.6), e("Hip", 0.5, hip_y),
        e("Nearfrontfetlock", 0.4, ground_y), e("Offfrontfetlock", 0.41, ground_y - 0.02),
        e("Nearhindfetlock", 0.6, ground_y - 0.01), e("Offhindfetlock", 0.61, ground_y),
    ]


def test_trunk_ratio_ignores_frame_aspect_distortion():
    assert trunk_ratio(_kps(180), ASPECT) == __import__("pytest").approx(0.9, abs=1e-6)


def test_trunk_ratio_none_for_unsure_points():
    assert trunk_ratio(_kps(180, conf=0.1), ASPECT) is None
    assert trunk_ratio([], ASPECT) is None


def test_oblique_section_detected_and_single_outlier_smoothed():
    samples = []
    for i in range(60):  # 2 s bei 30 Hz
        t = i * 33.3
        if i < 30:
            trunk = 60 if i == 10 else 180   # Seitenansicht, ein Ausreißer-Frame
        else:
            trunk = 120                      # schräg: Verhältnis 0,6
        samples.append((i * 2, t, _kps(trunk)))
    obl = oblique_frames(samples, ASPECT)
    assert 20 not in obl                     # Ausreißer wird weggeglättet
    assert all(f not in obl for f in range(0, 40, 2))
    assert all(f in obl for f in range(70, 120, 2))


def test_frames_without_keypoints_are_not_marked():
    assert oblique_frames([(0, 0.0, []), (2, 33.3, [])], ASPECT) == set()
