"""R4.1-Rest: Galoppsprünge im Tölt als „aus der Gangart gefallen“.

Galopp-Fußfolge (Clayton, USDF; Back & Clayton 2013): Rechtsgalopp HL → HR+VL → VR → Schwebe,
Linksgalopp HR → HL+VR → VL → Schwebe. Ein einzelnes falsch zugeordnetes Bein darf
kein Galopp-Muster erzeugen.
"""
import numpy as np

from app.timeseries import Stride, galopp_lead
from app.tolt_scorer import ToltScorer
from tests.gait_synth import TOELT, make_tracks, make_tracks_var

GALOPP_RECHTS = {"HL": 0.0, "HR": 0.25, "VL": 0.29, "VR": 0.45}
GALOPP_LINKS = {"HR": 0.0, "HL": 0.25, "VR": 0.29, "VL": 0.45}


def _score(tracks, times, **kw):
    return ToltScorer().score(tracks, fps=60.0, frame_times=times, **kw)


def _with_section(section, start=3000, end=4800):
    return lambda t: section if start <= t < end else TOELT


def _stride(phase):
    return Stride(t_start=0, t_end=500, frame_start=0, frame_end=30, phase=phase,
                  on_times={k: v * 500 for k, v in phase.items()})


def test_galopp_lead_classifies_both_leads():
    assert galopp_lead(_stride(GALOPP_RECHTS)) == "rechts"
    # Linksgalopp relativ zu HL: HR fußt ¾ Zyklus nach HL, VR ≈ mit HL
    links = {"HL": 0.0, "HR": 0.75, "VR": 0.04, "VL": 0.2}
    assert galopp_lead(_stride(links)) == "links"
    assert galopp_lead(_stride(dict(TOELT))) is None


def test_single_wrong_leg_never_looks_like_galopp():
    # Ein Bein kann nur EIN Paar aus dem Gegentakt bringen – das andere bleibt bei ~½
    for leg in ("HR", "VL", "VR"):
        for ph in np.linspace(0.0, 0.95, 20):
            assert galopp_lead(_stride({**TOELT, leg: float(ph)})) is None, (leg, ph)


def test_galopp_section_is_out_of_gait_with_cap():
    r = _score(*make_tracks_var(_with_section(GALOPP_RECHTS), duty=0.35, duration_ms=9000))
    assert len(r.out_of_gait) == 1, r.out_of_gait
    ep = r.out_of_gait[0]
    assert ep["kind"] == "galopp" and ep["lead"] == "rechts"
    assert ep["strides"] >= 3
    assert r.galopp_strides == ep["strides"]
    assert r.implausible_strides == 0          # Galoppsprünge sind keine Messfehler
    assert r.score_cap == 6.5 and r.score <= 6.5
    assert any(e.type == "galopp_einlage" for e in r.errors)
    assert any(e.type == "aus_der_gangart" and "Rechtsgalopp" in e.description for e in r.errors)
    assert r.score_breakdown["aus_der_gangart_abzug"] < 0
    assert r.stride_count >= 10                 # Tölt davor/danach wird weiter bewertet


def test_linksgalopp_detected():
    r = _score(*make_tracks_var(_with_section(GALOPP_LINKS), duty=0.35, duration_ms=9000))
    kinds = [(e["kind"], e.get("lead")) for e in r.out_of_gait]
    assert kinds == [("galopp", "links")], r.out_of_gait


def test_single_galopp_stride_is_not_an_episode():
    # Nur ein Zyklus Galopp → bleibt verworfener Zyklus, keine Obergrenze
    r = _score(*make_tracks_var(_with_section(GALOPP_RECHTS, 3000, 3500), duty=0.35,
                                duration_ms=9000))
    assert not any(e["kind"] == "galopp" for e in r.out_of_gait), r.out_of_gait
    assert r.score_cap is None
    assert r.galopp_strides == 0
    assert "aus_der_gangart_abzug" not in r.score_breakdown


def test_alternating_lead_is_not_an_episode():
    # Führung wechselt jeden Zyklus → inkonsistent, eher Artefakt
    def phases(t):
        if 3000 <= t < 5000:
            return GALOPP_RECHTS if int(t // 500) % 2 == 0 else GALOPP_LINKS
        return TOELT
    r = _score(*make_tracks_var(phases, duty=0.35, duration_ms=9000))
    assert not any(e["kind"] == "galopp" for e in r.out_of_gait), r.out_of_gait


def test_hind_leg_copying_diagonal_fore_is_no_galopp():
    # Verdecktes inneres Hinterbein wird dem diagonalen Vorderbein zugeordnet:
    # HR fußt mit VL – Hinterbeine aus dem Gegentakt, Vorderbeine aber bei ½.
    r = _score(*make_tracks_var(_with_section({**TOELT, "HR": 0.25}), duration_ms=9000))
    assert r.out_of_gait == []
    assert r.galopp_strides == 0
    assert r.implausible_strides >= 3


def test_noisy_leg_is_no_galopp():
    rng = np.random.default_rng(3)
    jitter = {k: float(rng.uniform(0, 1)) for k in range(40)}

    def phases(t):
        if 2000 <= t < 6000:
            return {**TOELT, "VR": jitter[int(t // 500)]}
        return TOELT
    r = _score(*make_tracks_var(phases, duration_ms=9000))
    assert not any(e["kind"] == "galopp" for e in r.out_of_gait), r.out_of_gait
    assert r.galopp_strides == 0
    assert r.implausible_strides >= 3          # Zyklen bleiben verworfen


def test_pure_toelt_unchanged():
    r = _score(*make_tracks(TOELT, duration_ms=8000))
    assert r.out_of_gait == []
    assert r.galopp_strides == 0
    assert "aus_der_gangart_abzug" not in r.score_breakdown
    assert set(r.score_breakdown) == {
        "basis", "takt_bonus", "trabeinlagen_abzug", "passeinlagen_abzug", "taktfehler_abzug"}
    assert not any(e.type == "galopp_einlage" for e in r.errors)
