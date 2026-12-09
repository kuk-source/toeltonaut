"""Tests für SuperAnimal Vor-/Nachverarbeitung (ohne ONNX-Modell)."""
import numpy as np
import pytest

from app.onnx_pose_estimator import HORSE10_KEYPOINTS
from app.superanimal_estimator import (
    HORSE10_FROM_SUPERANIMAL,
    INPUT_SIZE,
    SUPERANIMAL_KEYPOINTS,
    crop_canvas,
    crop_params,
    decode,
    to_horse10,
)


def test_mapping_covers_all_horse10_names():
    assert set(HORSE10_FROM_SUPERANIMAL) == set(HORSE10_KEYPOINTS)
    for sources in HORSE10_FROM_SUPERANIMAL.values():
        assert all(s in SUPERANIMAL_KEYPOINTS for s in sources)
    assert len(SUPERANIMAL_KEYPOINTS) == 39


def test_crop_is_square_around_box_center():
    x0, y0, scale = crop_params((100, 200, 500, 400))  # 400×200 → Seite 400
    assert (x0, y0) == (100, 100)
    assert scale == pytest.approx(INPUT_SIZE / 400)


def test_crop_pads_outside_image_with_zero():
    frame = np.full((100, 100, 3), 255, np.uint8)
    x0, y0, scale = crop_params((-20, 0, 60, 100))  # 80×100 → Seite 100, ragt links hinaus
    assert (x0, y0) == (-30, 0)
    c = crop_canvas(frame, x0, y0, int(round(INPUT_SIZE / scale)))
    assert c.shape == (100, 100, 3)
    assert (c[:, :30] == 0).all() and (c[:, 30:] == 255).all()


def test_decode_maps_heatmap_peak_back_to_frame():
    heat = np.zeros((39, 64, 64), np.float32)
    heat[:, 10, 20] = 0.8
    heat[0, 10, 20] = 1.7  # Score wird auf 1 geclippt
    pts = decode(heat, (100, 50, 0.5))
    assert pts[1, 0] == pytest.approx(100 + (20 * 4 + 2) / 0.5)
    assert pts[1, 1] == pytest.approx(50 + (10 * 4 + 2) / 0.5)
    assert pts[1, 2] == pytest.approx(0.8)
    assert pts[0, 2] == pytest.approx(1.0)


def test_to_horse10_uses_paw_for_fetlock_and_picks_confident_source():
    sa = np.zeros((39, 3), np.float32)
    i = SUPERANIMAL_KEYPOINTS.index
    sa[i("back_right_paw")] = (300, 400, 0.9)
    sa[i("left_eye")] = (10, 10, 0.2)
    sa[i("right_eye")] = (12, 11, 0.7)
    out = dict(zip(HORSE10_KEYPOINTS, to_horse10(sa)))
    assert out["Offhindfetlock"] == (300, 400, pytest.approx(0.9))
    assert out["Offhindfoot"] == out["Offhindfetlock"]
    assert out["Eye"][:2] == (12, 11)
    assert out["Midshoulder"][2] == 0.0


def test_hoof_y_relative_to_box_only_when_enabled():
    from types import SimpleNamespace

    from app.routers.analysis import _has_box, _hoof_y

    f = SimpleNamespace(bbox_y1=0.4, bbox_y2=0.8)
    assert _has_box(f)
    assert _hoof_y(0.7, f, use_box=True) == pytest.approx(0.75)
    assert _hoof_y(0.7, f, use_box=False) == 0.7
    assert not _has_box(SimpleNamespace(bbox_y1=None, bbox_y2=None))
