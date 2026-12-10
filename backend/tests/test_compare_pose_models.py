"""Vergleichsskript der Pose-Modelle (scripts/compare_pose_models.py) – ohne DB/ONNX."""
import numpy as np
import pytest

from scripts import compare_pose_models as cpm

W, H = 1000, 500
SEG = {"segments": [{"start_frame": 0, "end_frame": 9, "kind": "manual"}]}


def _kp(legs, conf=0.9):
    names = {v: k for k, v in cpm.HOOF_MAP.items()}
    return [{"name": names[leg], "x": x, "y": y, "confidence": conf} for leg, (x, y) in legs.items()]


def _human(nr):
    # Hufe heben sich periodisch: y zwischen 0.80 und 0.90 (Box 0.2…1.0 → Hub ≈ 0.12 Box-Höhen)
    lift = 0.05 * (1 + np.sin(nr))
    return {"VL": (0.30, 0.90 - lift), "VR": (0.35, 0.90 - lift), "HL": (0.60, 0.90 - lift),
            "HR": (0.65, 0.90 - lift)}


def _frames(annotated=range(10)):
    return [{"frame_nr": nr, "bbox_y1": 0.2, "bbox_y2": 1.0,
             "keypoints": _kp(_human(nr)),
             "annotation": _kp(_human(nr), conf=1.0) if nr in annotated else None}
            for nr in range(12)]


@pytest.fixture
def original(tmp_path):
    p = tmp_path / "orig.mov"
    p.write_bytes(b"x")
    return {"input_path": str(p), "keep_original": True, "validation_segment": SEG}


def test_aborts_without_corrected_frames(original):
    with pytest.raises(cpm.CompareAbort, match=r"Noch keine korrigierten Huf-Frames.*0 von 10"):
        cpm.build_task("job", original, _frames(annotated=()))


def test_aborts_without_segments_or_original(original):
    with pytest.raises(cpm.CompareAbort, match="keine Huf-Validierung"):
        cpm.build_task("job", {**original, "validation_segment": None}, _frames())
    with pytest.raises(cpm.CompareAbort, match="kein angehängtes Original"):
        cpm.build_task("job", {**original, "keep_original": False}, _frames())


def test_occluded_hooves_are_ignored(original):
    frames = _frames(annotated=(0,))
    frames[0]["annotation"][0]["confidence"] = 0.0   # VL als verdeckt markiert
    task = cpm.build_task("job", original, frames)
    assert set(task.frames[0].human) == {"VR", "HL", "HR"}


class _Est:
    """Liefert die Korrektur um ``dx_px`` Pixel nach rechts und ``dy_px`` nach unten versetzt."""
    def __init__(self, task, dx_px=0.0, dy_px=0.0, conf=0.8):
        self.by_nr = {f.frame_nr: f.human for f in task.frames}
        self.dx, self.dy, self.conf = dx_px, dy_px, conf
        self.nr = None

    def keypoint_names(self):
        return list(cpm.HOOF_MAP)

    def estimate(self, img, box):
        legs = self.by_nr[int(img[0, 0, 0])]
        return [(legs[leg][0] * W + self.dx, legs[leg][1] * H + self.dy, self.conf)
                for leg in cpm.HOOF_MAP.values()]


def test_run_reports_pixel_error_lift_ratio_and_timing(original):
    task = cpm.build_task("job", original, _frames())
    boxes_seen = []

    def read(path, nr):
        img = np.zeros((H, W, 3), np.uint8)
        img[0, 0, 0] = nr
        return img

    def detect(img):
        return [(0, 0, 50, 50), (200, 100, 800, 500)]   # zweite passt zur gespeicherten Box

    ests = {"exakt": _Est(task), "versetzt": _Est(task, dx_px=3.0, dy_px=4.0)}
    orig_estimate = _Est.estimate

    def spy(self, img, box):
        boxes_seen.append(box)
        return orig_estimate(self, img, box)

    _Est.estimate = spy
    try:
        res = cpm.run(task, ests, read, detect)
    finally:
        _Est.estimate = orig_estimate
    assert set(boxes_seen) == {(200, 100, 800, 500)}           # gleiche Box für alle Modelle
    assert res["frames"] == 10 and res["skipped_frames"] == 0
    m = res["models"]
    assert m["exakt"]["px"]["median"] == 0.0
    assert m["versetzt"]["px"]["median"] == pytest.approx(5.0)   # hypot(3, 4)
    assert m["versetzt"]["legs"]["HL"]["px"]["p90"] == pytest.approx(5.0)
    # vertikaler Fehler 4 px = 0.008 Bild = 0.01 Box-Höhen; Hub (p90−p10) aus den Korrekturen
    lift = res["lift"]["HL"]
    assert m["versetzt"]["legs"]["HL"]["of_lift_median"] == pytest.approx(0.01 / lift, rel=1e-2)
    assert m["versetzt"]["legs"]["HL"]["confidence_median"] == pytest.approx(0.8)
    assert m["exakt"]["cpu_ms_per_frame"] is not None
    assert m[cpm.STORED]["px"]["median"] == pytest.approx(0.0, abs=0.01)   # DB-Keypoints = Korrektur
    text = cpm.format_result(res)
    assert "versetzt" in text and "gespeichert" in text


def test_lift_limit_flag(original):
    task = cpm.build_task("job", original, _frames())
    preds = {"schlecht": {f.frame_nr: {leg: (x, y + 0.05, 0.5) for leg, (x, y) in f.human.items()}
                          for f in task.frames}}
    res = cpm.evaluate(task, preds, (W, H))
    assert res["models"]["schlecht"]["above_limit"] is True
