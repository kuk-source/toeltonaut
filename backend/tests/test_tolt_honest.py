"""Review 12/2026 „Ehrliche Ausgabe“: W1 (Fußfolge), W2 (keine Reiter-Korrektur),
K3 (eine Takt-Komponente, zyklusnormiert), K2 (Datenabdeckung + Bootstrap), W8 (Durchgänge),
N3 (Golden-Tests mit realistischem Rauschen und Hubformen)."""
import numpy as np
import pytest

from app.timeseries import build_hoof_series
from app.tolt_scorer import ToltScorer
from tests.gait_synth import (
    REAL_LIFT, REAL_SKEW, TOELT, TOELT_FRONT_SWAPPED, make_tracks, make_tracks_var,
)


def _score(tracks, times, **kw):
    return ToltScorer().score(tracks, fps=60.0, frame_times=times, **kw)


# ── W1: Fußfolge nicht lateral ──────────────────────────────────────────────

def test_swapped_front_legs_give_no_grade_and_no_class():
    """Golden-Test: Vorderbeine L/R vertauscht → HL→VR→HR→VL, LAP −25 %.
    Früher: Note 8,99, Klasse „passig (sicher)“, keine Fehler."""
    r = _score(*make_tracks(TOELT_FRONT_SWAPPED, duration_ms=6000))
    assert r.feif_grade == "–"
    assert r.score == 0.0
    assert r.subclassification is None
    assert r.subclassification_certain is not True
    assert r.non_lateral_strides >= 8
    assert "Bein-Verwechslung" in r.disclaimer


def test_partly_swapped_strides_are_flagged_and_excluded():
    def phases(t):
        return TOELT_FRONT_SWAPPED if 3000 <= t < 6000 else TOELT
    r = _score(*make_tracks_var(phases, duration_ms=10000))
    flagged = [e for e in r.errors if e.type == "fussfolge_nicht_lateral"]
    assert len(flagged) == r.non_lateral_strides >= 4
    assert "Bein-Verwechslung" in flagged[0].description
    # LAP, Klasse und Note nur aus den lateralen Zyklen
    assert r.lap == pytest.approx(0.25, abs=0.02)
    assert r.subclassification == "correct"
    assert all(p["lap"] >= 0 for p in r.lap_tempo["points"])
    assert r.score >= 8.0
    assert r.data_coverage < 1.0          # nicht bewertete Zyklen senken die Abdeckung


# ── W2: keine Reiter-Korrektur ──────────────────────────────────────────────

def test_df_is_raw_contact_share_without_rider_correction():
    tracks, times = make_tracks(TOELT, duration_ms=6000)
    r = _score(tracks, times)
    s = build_hoof_series(tracks, frame_times=times, fps=60.0)
    raw = np.mean([s.duty_factor(leg) for leg in TOELT])
    assert r.df == pytest.approx(round(raw, 2), abs=1e-9)
    assert r.rider_hint is None


# ── K3: eine Takt-Komponente, normiert je Zyklus ────────────────────────────

def test_single_takt_component_no_double_count():
    very_uneven = {"HL": 0.0, "VL": 0.12, "HR": 0.50, "VR": 0.68}  # Beats 12/38/18/32 %
    r = _score(*make_tracks(very_uneven, duration_ms=6000))
    assert set(r.score_breakdown) == {"basis", "takt", "trabeinlagen_abzug", "passeinlagen_abzug"}
    assert r.score_breakdown["takt"] < 0
    # Hinweise bleiben, kosten aber nichts zusätzlich
    assert len([e for e in r.errors if e.type == "unregelmaessiger_takt"]) == r.stride_count
    assert r.score == pytest.approx(7.0 + r.score_breakdown["takt"], abs=0.01)
    assert r.beat_deviation_median == pytest.approx(0.13, abs=0.01)


def test_tempo_change_is_not_a_takt_error():
    """Schrittdauer 620 → 400 ms bei gleichmäßigem Viertakt: CV in ms wäre ≈ 0,15,
    relativ zum Zyklus ≈ 0 → kein Taktverlust."""
    r = _score(*make_tracks_var(lambda t: TOELT, stride_fn=lambda t: 620 - 220 * t / 12000,
                                duration_ms=12000))
    assert r.takt_regularity > 0.95
    assert r.beat_deviation_median < 0.02
    assert r.score_breakdown["takt"] > 1.8


# ── K2: Datenabdeckung + Bootstrap ──────────────────────────────────────────

def test_data_coverage_alias_and_deterministic_bootstrap():
    args = make_tracks(TOELT, noise=0.01, seed=3, duration_ms=8000)
    a, b = _score(*args), _score(*args)
    assert a.confidence == a.data_coverage
    assert a.score_range == b.score_range and a.lap_range == b.lap_range
    assert a.bootstrap_samples == 200
    lo, hi = a.score_range
    assert lo <= a.score <= hi
    assert a.lap_range[0] <= a.lap <= a.lap_range[1]
    assert a.beat_deviation_range[0] <= a.beat_deviation_median <= a.beat_deviation_range[1]
    assert a.beat_deviation_p90 >= a.beat_deviation_median
    assert a.einlage_share == 0.0


def test_uncertain_class_lists_candidates():
    near_border = {"HL": 0.0, "VL": 0.22, "HR": 0.5, "VR": 0.72}
    r = _score(*make_tracks(near_border, fps=30.0, duration_ms=6000))
    assert r.subclassification_certain is False
    assert r.subclassification_candidates == ["passig", "correct"]
    sure = _score(*make_tracks(TOELT, duration_ms=6000))
    assert sure.subclassification_candidates == ["correct"]


# ── W8: Durchgänge ──────────────────────────────────────────────────────────

def test_passes_split_on_gaps_longer_than_one_second():
    tracks, times = make_tracks(TOELT, duration_ms=14000)
    excl = {f for f, t in times.items() if 5000 <= t < 7000}      # 2 s ohne Seitenansicht
    r = _score(tracks, times, exclude_frames=excl)
    assert len(r.passes) == 2
    p1, p2 = r.passes
    assert p1["frame_start"] == 0 and p1["frame_end"] < 300 < p2["frame_start"]
    assert p1["strides"] + p2["strides"] == r.stride_count
    for p in r.passes:
        assert p["lap"] == pytest.approx(0.25, abs=0.02)
        assert p["einlagen"] == 0 and p["non_lateral"] == 0

    short = {f for f, t in times.items() if 5000 <= t < 5500}       # 0,5 s → ein Durchgang
    assert len(_score(tracks, times, exclude_frames=short).passes) == 1


# ── N3: realistisches Rauschen + unterschiedliche Hubformen vorn/hinten ─────
# Hubhöhe vorn 0,20 / hinten 0,10 der Boxhöhe (Kappi p90−p10), Hubmaximum vorn früher
# (Exponent 0,7), hinten später (1,4). Gemessen (12/2026, Seeds 0–3, 12 s, 60 fps):
#   σ      Note            Bootstrap-Breite   LAP
#   0      7,98            0,00               21,8 %  ← systematische Verschiebung aus
#                                                       der Hubform (wahr: 25 %), K1
#   0,005  7,94–7,99       0,09–0,12          21,7–22,1 %
#   0,010  7,72–7,94       0,18–0,26          21,4–22,4 %
#   0,015  6,93–7,53       0,36–2,48          20,5–22,4 %  (vereinzelte Schein-Pass-Einlagen)
#   0,020  4,88–6,82       2,2–3,1            19,8–21,9 %
# Der Bootstrap-Bereich wird mit dem Rauschen breiter; er enthält aber nur die Streuung
# über die Zyklen, nicht die systematische LAP-Verschiebung durch die Hubform.

def _real(sigma, seed):
    return _score(*make_tracks(TOELT, noise=sigma, seed=seed, duration_ms=12000,
                               swing_skew=REAL_SKEW, lift=REAL_LIFT))


def test_realistic_noise_widens_bootstrap_range():
    def mean_width(sigma):
        return np.mean([np.diff(_real(sigma, seed).score_range)[0] for seed in range(4)])
    w005, w01, w02 = mean_width(0.005), mean_width(0.01), mean_width(0.02)
    assert w005 < w01 < w02
    assert w02 > 1.0


@pytest.mark.parametrize("seed", range(4))
def test_pure_toelt_with_sigma_001_stays_above_7(seed):
    r = _real(0.01, seed)
    assert r.score >= 7.0, (r.score, r.score_breakdown)
    assert r.non_lateral_strides == 0
    assert not [e for e in r.errors if e.type in ("trabeinlage", "pass_einlage")]


def test_hub_shape_bias_is_inside_lap_classes_but_visible():
    """Dokumentiert K1: unterschiedliche Hubformen verschieben die LAP systematisch."""
    r = _real(0.0, 0)
    assert 0.20 < r.lap < 0.235


# ── Systematische L/R-Asymmetrie (Kappi: VR→HL ≈ 32 %, verdeckte Seite) ────

def test_systematic_one_sided_interval_is_hint_not_deduction():
    kappi_like = {"HL": 0.0, "VL": 0.23, "HR": 0.46, "VR": 0.68}   # Beats 23/23/22/32 %
    r = _score(*make_tracks(kappi_like, noise=0.003, seed=2, duration_ms=8000))
    ts = r.takt_systematic
    assert ts is not None and ts["interval"] == "VR→HL"
    assert ts["median_share"] == pytest.approx(0.32, abs=0.015)
    assert ts["removed_from_grade"] is True
    assert any(e.type == "takt_systematisch" for e in r.errors)
    assert not any(e.type == "unregelmaessiger_takt" for e in r.errors)
    assert r.score_breakdown["takt"] > 1.0          # Asymmetrie kostet keine Note …
    assert r.beat_deviation_median == pytest.approx(0.07, abs=0.01)  # … bleibt aber Rohwert


def test_random_outliers_are_not_systematic():
    rng = np.random.default_rng(5)
    jitter = {k: rng.uniform(-0.08, 0.08, 4) for k in range(40)}

    def phases(t):
        j = jitter[int(t // 500)]
        return {"HL": 0.0, "VL": 0.25 + j[0], "HR": 0.5 + j[1] / 2, "VR": 0.75 + j[2]}
    r = _score(*make_tracks_var(phases, duration_ms=12000))
    assert r.takt_systematic is None
    assert r.score_breakdown["takt"] < 1.5


def test_lap_shift_is_not_treated_as_asymmetry():
    """Passiger Tölt verkürzt HL→VL UND HR→VR gleich – keine L/R-Asymmetrie."""
    r = _score(*make_tracks({"HL": 0.0, "VL": 0.17, "HR": 0.5, "VR": 0.67}, duration_ms=8000))
    assert r.takt_systematic is None
