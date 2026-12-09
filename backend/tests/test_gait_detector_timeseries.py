"""Live-Gangart aus der gemeinsamen Huf-Zeitreihe (Sprint 2, R2.0)."""
import pytest

from app.gait_detector import GaitDetector
from app.onnx_pose_estimator import HORSE10_KEYPOINTS, OnnxPoseEstimator
from app.superanimal_estimator import SuperAnimalPoseEstimator
from tests.gait_synth import PASS, TOELT, TRAB, make_tracks

W, H = 1920, 1000
FI = OnnxPoseEstimator.FETLOCK_INDICES
LEG_IDX = {"VL": FI["l_front"], "VR": FI["r_front"], "HL": FI["l_hind"], "HR": FI["r_hind"]}


def _run(phases, fps=60.0, vid_stride=1, **kw):
    tracks, times = make_tracks(phases, fps=fps, vid_stride=vid_stride, duration_ms=6000.0, **kw)
    by_frame = {leg: {p["frame"]: p["y_norm"] for p in pts} for leg, pts in tracks.items()}
    det = GaitDetector(fps=fps, vid_stride=vid_stride, fetlock_indices=FI)
    results = []
    for f in sorted(times):
        # Rumpf/Gelenke oberhalb der Hufe, damit der Anatomie-Prior nichts verwirft
        kpts = [(900.0, 0.45 * H, 0.9)] * len(HORSE10_KEYPOINTS)
        for leg, idx in LEG_IDX.items():
            kpts[idx] = (900.0, by_frame[leg][f] * H, 0.9)
        det.update(kpts, (600, 0, 1300, H), is_side_view=True)
        results.append(det.detect())
    return results[len(results) // 2:]   # zweite Hälfte: Fenster gefüllt


def _share(results, name):
    return sum(r.name == name for r in results) / len(results)


@pytest.mark.parametrize("phases, gait", [(TOELT, "Tölt"), (TRAB, "Trab"), (PASS, "Rennpass")])
@pytest.mark.parametrize("fps, stride", [(60.0, 1), (60.0, 2)])
def test_gait_from_timeseries(phases, gait, fps, stride):
    duty = 0.25 if gait == "Rennpass" else 0.42
    res = _run(phases, fps=fps, vid_stride=stride, duty=duty, noise=0.002)
    assert _share(res, gait) > 0.9, {r.name for r in res}
    assert any("Zeitreihe" in r.note for r in res)


def test_superanimal_has_horse10_fetlock_indices():
    """Regression R5.1: ohne FETLOCK_INDICES las der GaitDetector den Widerrist als Huf."""
    fi = SuperAnimalPoseEstimator.FETLOCK_INDICES
    names = SuperAnimalPoseEstimator.KEYPOINT_NAMES
    assert [names[fi[k]] for k in ("l_front", "r_front", "l_hind", "r_hind")] == [
        "Nearfrontfetlock", "Offfrontfetlock", "Nearhindfetlock", "Offhindfetlock"]
