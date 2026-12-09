import pytest

from app.timeseries import build_hoof_series
from app.tolt_scorer import ToltScorer
from tests.gait_synth import PASS, TOELT, TRAB, make_tracks


def _score(phases, **kw):
    tracks, times = make_tracks(phases, **kw)
    fps = kw.get("fps", 60.0)
    return ToltScorer().score(tracks, fps=fps, frame_times=times)


def test_too_few_frames_returns_zero():
    tiny = {leg: [{"frame": f, "y_norm": 0.5} for f in range(5)] for leg in ("VL", "VR", "HL", "HR")}
    result = ToltScorer().score(tiny, fps=25.0)
    assert result.score == 0.0
    assert result.feif_grade == "–"


def test_perfect_toelt_60fps():
    r = _score(TOELT, fps=60.0)
    assert r.lap == pytest.approx(0.25, abs=0.03)
    assert r.subclassification == "correct"
    assert r.subclassification_certain is True
    assert not [e for e in r.errors if e.type in ("trabeinlage", "pass_einlage")]
    assert r.score >= 8.0
    assert r.takt_regularity > 0.8
    assert r.suspension_ratio == 0.0
    assert r.stride_count >= 8


def test_toelt_with_stride_2_has_no_phantom_errors():
    """Regression: Lücken (ungerade frame_nr) wurden früher als „Huf in der Luft“ gewertet."""
    r = _score(TOELT, fps=30.0, vid_stride=2)
    assert r.sample_interval_ms == pytest.approx(66.67, abs=0.1)
    assert r.lap == pytest.approx(0.25, abs=0.07)
    assert not [e for e in r.errors if e.type in ("trabeinlage", "pass_einlage")]
    assert r.score >= 7.0


def test_coarse_resolution_marks_subclassification_uncertain():
    r = _score(TOELT, fps=30.0, vid_stride=2)
    assert r.lap_uncertainty >= 66.67 / 500.0 / 2 - 0.001
    assert r.subclassification_certain is False


def test_beat_intervals_in_real_milliseconds():
    """Regression: fps aus Sample-Anzahl verdoppelte bei Stride 2 alle ms-Werte."""
    r = _score(TOELT, fps=30.0, vid_stride=2, stride_ms=500.0)
    mean_beat = sum(r.beat_intervals) / len(r.beat_intervals)
    assert mean_beat == pytest.approx(125.0, rel=0.15)


def test_trab_counts_trabeinlage_per_stride():
    """Regression: seen_pairs zählte pro Fehlertyp nur EINEN Fehler im ganzen Video."""
    r = _score(TRAB, fps=60.0, duty=0.40)
    trab = [e for e in r.errors if e.type == "trabeinlage"]
    assert len(trab) == r.stride_count
    assert r.stride_count >= 8
    assert r.lap == pytest.approx(0.5, abs=0.03)
    assert r.score < 6.0


def test_pass_in_toelt_is_detected():
    r = _score(PASS, fps=60.0, duty=0.40)
    assert len([e for e in r.errors if e.type == "pass_einlage"]) == r.stride_count


def test_passiger_toelt():
    phases = {"HL": 0.0, "VL": 0.17, "HR": 0.5, "VR": 0.67}
    r = _score(phases, fps=60.0)
    assert r.subclassification == "passig"
    assert r.subclassification_certain is True


def test_trabiger_toelt():
    phases = {"HL": 0.0, "VL": 0.34, "HR": 0.5, "VR": 0.84}
    r = _score(phases, fps=60.0)
    assert r.subclassification == "trabig"


def test_noise_does_not_create_errors():
    r = _score(TOELT, fps=60.0, noise=0.003, seed=1)
    assert not [e for e in r.errors if e.type in ("trabeinlage", "pass_einlage")]
    assert r.lap == pytest.approx(0.25, abs=0.04)


def test_gap_skips_strides_without_errors():
    r_full = _score(TOELT, fps=60.0)
    r_gap = _score(TOELT, fps=60.0, gap_frames=range(150, 200))
    assert r_gap.stride_count < r_full.stride_count
    assert not [e for e in r_gap.errors if e.type in ("trabeinlage", "pass_einlage")]


def test_excluded_frames_are_not_scored():
    tracks, times = make_tracks(TOELT, fps=60.0)
    exclude = {f for f in times if f < 180}
    r = ToltScorer().score(tracks, fps=60.0, frame_times=times, exclude_frames=exclude)
    full = ToltScorer().score(tracks, fps=60.0, frame_times=times)
    assert r.stride_count < full.stride_count


def test_series_events_once_per_cycle():
    tracks, times = make_tracks(TOELT, fps=30.0, vid_stride=2, duration_ms=5000.0)
    s = build_hoof_series(tracks, frame_times=times, fps=30.0)
    for leg in TOELT:
        assert len(s.on_times(leg)) in (9, 10, 11)  # 10 Zyklen à 500 ms


def test_feif_grade_rounds_to_half():
    r = _score(TOELT, fps=60.0)
    grade_val = float(r.feif_grade)
    assert grade_val % 0.5 == 0.0
    assert 0.0 <= grade_val <= 10.0


# ── R5.1: Plausibilität + auflösungsabhängige Takt-Toleranz ─────────────────

def test_impossible_footfall_order_is_discarded_not_scored_as_pass():
    """Kappi-Testvideo: verdecktes VR falsch zugeordnet → HL→VL→VR→HR (VR vor HR).
    Das ist kein Pass, sondern ein Messfehler – Zyklus verwerfen statt Pass-Abzug."""
    swapped = {"HL": 0.0, "VL": 0.22, "HR": 0.45, "VR": 0.38}
    r = _score(swapped, fps=60.0)
    assert not [e for e in r.errors if e.type in ("pass_einlage", "trabeinlage")]
    assert r.stride_count == 0
    assert r.implausible_strides >= 8
    assert "unmöglicher Fußfolge" in r.disclaimer


def test_real_pass_and_trab_stay_plausible():
    for phases in (PASS, TRAB, TOELT):
        r = _score(phases, fps=60.0, duty=0.40)
        assert r.implausible_strides == 0


def test_slightly_uneven_beat_within_resolution_is_no_error():
    """Regression: Toleranz war max(5 %, Auflösung) → bei 30 Hz Analyse wurde jede Abweichung
    knapp über der Sample-Periode (≈7 % bei 480 ms) als Taktfehler gezählt.
    (15 Hz Analyse wird nicht mehr unterstützt – Qualitätsampel „unzureichend“.)"""
    uneven = {"HL": 0.0, "VL": 0.22, "HR": 0.46, "VR": 0.67}  # Kappi-Median, max. Abw. 8 %
    r = _score(uneven, fps=60.0, vid_stride=2, stride_ms=480.0)
    assert not [e for e in r.errors if e.type == "unregelmaessiger_takt"]
    assert r.implausible_strides == 0


def test_irregular_tolerance_independent_of_rate():
    """Gleiche Bewegung (max. Abw. 8 %) → bei 60 Hz kein Fehler, genau wie bei 30 Hz."""
    uneven = {"HL": 0.0, "VL": 0.22, "HR": 0.46, "VR": 0.67}
    for fps, stride in ((60.0, 1), (60.0, 2), (120.0, 2)):
        r = _score(uneven, fps=fps, vid_stride=stride, stride_ms=480.0)
        assert not [e for e in r.errors if e.type == "unregelmaessiger_takt"], (fps, stride)


def test_clearly_uneven_beat_is_still_an_error():
    very_uneven = {"HL": 0.0, "VL": 0.12, "HR": 0.50, "VR": 0.68}  # Beats 12/38/18/32 % → Abw. 13 %
    r = _score(very_uneven, fps=60.0)
    assert len([e for e in r.errors if e.type == "unregelmaessiger_takt"]) == r.stride_count
    assert r.stride_count >= 8


def test_excluded_frames_do_not_lower_coverage_or_confidence():
    """Regression: ausgeschlossene Frames zählten als Datenlücke → Kappi-Konfidenz 0,19."""
    tracks, times = make_tracks(TOELT, fps=60.0, duration_ms=12000.0)  # beide Hälften ≥ 6 Zyklen
    frames = sorted(times)
    excl = set(frames[: len(frames) // 2])          # erste Hälfte z. B. keine Seitenansicht
    series = build_hoof_series(tracks, frame_times=times, fps=60.0, exclude_frames=excl)
    assert series.coverage() == pytest.approx(1.0, abs=0.02)
    full = ToltScorer().score(tracks, fps=60.0, frame_times=times)
    half = ToltScorer().score(tracks, fps=60.0, frame_times=times, exclude_frames=excl)
    assert half.data_coverage == pytest.approx(full.data_coverage, abs=0.05)
    assert half.data_coverage > 0.8
    assert half.confidence == half.data_coverage  # veralteter Alias


def test_real_gaps_still_lower_coverage():
    tracks, times = make_tracks(TOELT, fps=60.0, gap_frames=range(100, 160))
    series = build_hoof_series(tracks, frame_times=times, fps=60.0)
    assert series.coverage() < 0.9
