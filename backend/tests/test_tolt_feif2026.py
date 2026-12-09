"""Sprint 4: Aus der Gangart gefallen (R4.1), LAP über Tempo (R4.2), Standphase HH/VH (R4.3)."""
from app.tolt_scorer import ToltScorer
from tests.gait_synth import TOELT, TRAB, make_tracks, make_tracks_var


def _score(tracks, times, **kw):
    return ToltScorer().score(tracks, fps=60.0, frame_times=times, **kw)


def _toelt_trab_toelt(t):
    return TRAB if 4000 <= t < 7000 else TOELT


def test_pure_toelt_has_no_out_of_gait():
    r = _score(*make_tracks(TOELT, duration_ms=8000))
    assert r.out_of_gait == []
    assert r.score_cap is None
    assert "obergrenze_aus_der_gangart" not in r.score_breakdown


def test_trab_section_is_out_of_gait_with_vorlauf_cap():
    r = _score(*make_tracks_var(_toelt_trab_toelt, duration_ms=10000))
    assert len(r.out_of_gait) == 1
    ep = r.out_of_gait[0]
    assert ep["kind"] == "trab"
    assert ep["strides"] >= 4
    assert 2000 <= ep["duration_ms"] <= 3500
    assert r.score_cap == 6.5
    assert "Runde unbekannt" in r.score_cap_reason
    assert r.score <= 6.5
    assert any(e.type == "aus_der_gangart" for e in r.errors)


def test_finale_cap_is_higher():
    tracks, times = make_tracks_var(_toelt_trab_toelt, duration_ms=10000)
    r = _score(tracks, times, competition_round="finale")
    assert r.score_cap == 7.5
    assert "Finale" in r.score_cap_reason and "unbekannt" not in r.score_cap_reason


def _passig_when_fast(t):
    # Tempo steigt über 12 s; LAP sinkt von 25 % auf 17 %
    lap = 0.25 - 0.08 * t / 12000
    return {"HL": 0.0, "VL": lap, "HR": 0.5, "VR": lap + 0.5}


def test_lap_tempo_trend_passiger():
    r = _score(*make_tracks_var(_passig_when_fast, stride_fn=lambda t: 620 - 220 * t / 12000,
                                duration_ms=12000))
    lt = r.lap_tempo
    assert lt["trend"] == "passiger", lt
    assert lt["lap_fast"] < lt["lap_slow"]
    assert len(lt["points"]) == r.stride_count


def test_lap_tempo_no_trend_when_lap_constant():
    r = _score(*make_tracks_var(lambda t: TOELT, stride_fn=lambda t: 620 - 220 * t / 12000,
                                duration_ms=12000))
    assert r.lap_tempo["trend"] == "kein_trend", r.lap_tempo


def test_lap_tempo_needs_tempo_variation():
    r = _score(*make_tracks(TOELT, duration_ms=8000))
    assert r.lap_tempo["trend"] is None
    assert r.lap_tempo["reason"] == "tempo_constant"


def test_stance_hind_longer_detected():
    duty = {"HL": 0.50, "HR": 0.50, "VL": 0.40, "VR": 0.40}
    r = _score(*make_tracks_var(lambda t: TOELT, duty=duty, duration_ms=8000))
    st = r.stance
    assert st["hind_longer"] is True, st
    assert 0.06 <= st["diff"] <= 0.14
    assert st["scope"] == "slow_third"


def test_stance_equal_is_not_a_marker():
    r = _score(*make_tracks_var(lambda t: TOELT, duty=0.42, duration_ms=8000))
    assert r.stance["hind_longer"] is not True
    assert abs(r.stance["diff"]) < 0.03


def test_lap_tempo_ignores_trab_strides():
    def ph(t):
        if 5000 <= t < 7500:
            return TRAB
        lap = 0.26 - 0.07 * t / 14000
        return {"HL": 0.0, "VL": lap, "HR": 0.5, "VR": lap + 0.5}
    r = _score(*make_tracks_var(ph, stride_fn=lambda t: 640 - 230 * t / 14000, duration_ms=14000))
    assert r.out_of_gait
    assert all(p["lap"] < 0.35 for p in r.lap_tempo["points"])
    assert r.lap_tempo["trend"] == "passiger", r.lap_tempo


# ── FEIF-Abzug „aus der Gangart“: 1–3 Punkte statt Abzug je Zyklus ───────────

def test_out_of_gait_deduction_scales_1_to_3():
    from app.tolt_scorer import out_of_gait_deduction
    assert out_of_gait_deduction([]) == 0.0
    assert out_of_gait_deduction([{"strides": 2}]) == 1.0
    assert out_of_gait_deduction([{"strides": 4}]) == 2.0
    assert out_of_gait_deduction([{"strides": 20}]) == 3.0
    # mehrere Episoden zusammen höchstens 3 Punkte
    assert out_of_gait_deduction([{"strides": 4}, {"strides": 4}]) == 3.0


def test_trab_episode_strides_are_not_counted_twice():
    r = _score(*make_tracks_var(_toelt_trab_toelt, duration_ms=10000), competition_round="finale")
    b = r.score_breakdown
    assert b["trabeinlagen_abzug"] == 0  # Zyklen der Episode zählen nicht als Einzel-Einlagen
    assert -3.0 <= b["aus_der_gangart_abzug"] <= -1.0
    # Abzug insgesamt (ohne Takt) im FEIF-Rahmen 1–3 Punkte
    total = -(b["trabeinlagen_abzug"] + b["passeinlagen_abzug"] + b["aus_der_gangart_abzug"])
    assert 1.0 <= total <= 3.0 + 1e-9


def test_single_trab_stride_stays_einlage():
    def one_trab(t):
        return TRAB if 4000 <= t < 4700 else TOELT
    r = _score(*make_tracks_var(one_trab, duration_ms=10000))
    assert r.out_of_gait == []
    assert "aus_der_gangart_abzug" not in r.score_breakdown
    assert -3.0 <= r.score_breakdown["trabeinlagen_abzug"] < 0
