import pytest

from app.rennpass_scorer import RennpassScorer
from tests.gait_synth import PASS, TOELT, TRAB, make_tracks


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


def test_trot_is_not_scored_as_pace():
    """R5.1: Trab (diagonal) ist kein Rennpass → keine Note statt Sequenzfehler-Abzügen."""
    r = _score(TRAB, fps=60.0, duty=0.30)
    assert r.pass_detected is False
    assert r.feif_grade == "–" and r.score == 0.0
    assert [e.type for e in r.errors] == ["kein_rennpass"]
    assert r.lap == pytest.approx(0.5, abs=0.05)


def test_toelt_is_not_scored_as_pace():
    """Regression: Kappi-Tölt (LAP 23 %) bekam 7,5 Rennpass-Punkte, weil jede Bewertung bei 7,0 startete."""
    r = _score(TOELT, fps=60.0, duty=0.36)
    assert r.pass_detected is False
    assert r.feif_grade == "–"
    assert "Kein Rennpass" in r.errors[0].description
    assert r.lap == pytest.approx(0.25, abs=0.05)


def test_clean_pass_is_detected():
    r = _score(PASS, fps=120.0, duty=0.25, stride_ms=400.0)
    assert r.pass_detected is True
    assert r.pass_share == pytest.approx(1.0)
    assert r.lap == pytest.approx(0.0, abs=0.03)


def test_pass_with_toelt_strides_falls_out_of_gait():
    """Überwiegend Pass, einzelne Tölt-Zyklen → Note mit Abzug „aus der Gangart“ (FEIF 1–3 Punkte)."""
    t_pass, times = make_tracks(PASS, fps=60.0, duty=0.30, stride_ms=400.0, duration_ms=8000.0)
    t_toelt, _ = make_tracks(TOELT, fps=60.0, duty=0.30, stride_ms=400.0, duration_ms=8000.0)
    # 6,4–8 s Tölt (≈ 4 Zyklen), davor Pass
    mixed = {leg: [p if p["frame"] < 384 else q for p, q in zip(t_pass[leg], t_toelt[leg])] for leg in t_pass}
    r = RennpassScorer().score(mixed, fps=60.0, frame_times=times)
    assert r.pass_detected is True
    aus = [e for e in r.errors if e.type == "aus_der_gangart"]
    assert 1 <= len(aus) <= 5
    assert r.score_breakdown["aus_der_gangart_abzug"] == pytest.approx(-min(len(aus) * 1.0, 3.0))


def test_data_coverage_and_deprecated_confidence_alias():
    """Analog Tölt: data_coverage ist der ehrliche Name, confidence bleibt als Alias."""
    r = _score(PASS, fps=120.0, duty=0.25, stride_ms=400.0)
    assert 0.0 < r.data_coverage <= 1.0
    assert r.confidence == r.data_coverage
    assert RennpassScorer().score({}, fps=25.0).data_coverage == 0.0


def test_response_model_carries_both_fields():
    from app.models import RennpassScoreResponse
    fields = RennpassScoreResponse.model_fields
    assert "data_coverage" in fields and "confidence" in fields
