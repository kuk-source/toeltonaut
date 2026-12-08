import pytest

from app.rennpass_scorer import RennpassScorer
from tests.gait_synth import PASS, TRAB, make_tracks


def _score(phases, **kw):
    tracks, times = make_tracks(phases, **kw)
    return RennpassScorer().score(tracks, fps=kw.get("fps", 60.0), frame_times=times)


def test_too_few_frames_returns_zero():
    tiny = {leg: [{"frame": f, "y_norm": 0.5} for f in range(5)] for leg in ("VL", "VR", "HL", "HR")}
    r = RennpassScorer().score(tiny, fps=25.0)
    assert r.score == 0.0
    assert r.feif_grade == "–"


def test_clean_pass_120fps():
    r = _score(PASS, fps=120.0, duty=0.25, stride_ms=400.0)
    assert r.offset_measurable is True
    assert r.lateral_sync == pytest.approx(1.0)
    assert r.suspension_detected is True
    assert r.suspension_ratio > 0.2
    assert not [e for e in r.errors if e.type in ("lateraler_versatz", "sequenz_fehler")]
    assert r.score >= 9.0


def test_lateral_offset_detected_at_120fps():
    r = _score(PASS, fps=120.0, duty=0.25, stride_ms=400.0,
               leg_offset_ms={"VL": 35.0, "VR": 35.0})
    versatz = [e for e in r.errors if e.type == "lateraler_versatz"]
    assert len(versatz) == r.stride_count
    assert r.lateral_offset_ms_median == pytest.approx(35.0, abs=6.0)


def test_offset_not_measurable_at_30fps_stride_2():
    """Bei 67 ms Auflösung darf kein Versatz in ms behauptet werden."""
    r = _score(PASS, fps=30.0, vid_stride=2, duty=0.25, stride_ms=400.0,
               leg_offset_ms={"VL": 35.0, "VR": 35.0})
    assert r.offset_measurable is False
    assert not [e for e in r.errors if e.type == "lateraler_versatz"]


def test_no_false_suspension_with_gaps():
    """Regression: Lücken wurden früher als Schwebephase erkannt."""
    tracks, times = make_tracks(PASS, fps=60.0, vid_stride=2, duty=0.60, stride_ms=400.0)
    r = RennpassScorer().score(tracks, fps=60.0, frame_times=times)
    assert r.suspension_detected is False


def test_trot_is_sequence_error():
    r = _score(TRAB, fps=60.0, duty=0.30)
    seq = [e for e in r.errors if e.type == "sequenz_fehler"]
    assert len(seq) == r.stride_count
    assert r.lateral_sync == pytest.approx(0.0)
