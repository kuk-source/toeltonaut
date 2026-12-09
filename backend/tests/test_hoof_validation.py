"""Huf-Validierung (R5.3): Abschnittswahl und Vergleich Modell vs. Mensch."""
import numpy as np

from app.hoof_validation import choose_segment, compare
from tests.gait_synth import TOELT, make_tracks


def _ys(tracks):
    return {leg: {p["frame"]: p["y_norm"] for p in pts} for leg, pts in tracks.items()}


def _segment_30hz(noise=0.0, seed=0):
    tracks, times = make_tracks(TOELT, duration_ms=2000, fps=30.0, noise=noise, seed=seed)
    return tracks, times


def test_identical_data_agrees():
    tracks, times = _segment_30hz()
    r = compare(times, _ys(tracks), _ys(tracks))
    for leg in r["legs"].values():
        assert leg["error_median"] == 0.0
        assert leg["foot_on_matched"] == leg["foot_on_human"]
    assert r["strides_human"] >= 2
    assert all(p["irregular_model"] == p["irregular_human"] for p in r["strides"])
    assert any("kleiner als das Kontaktband" in v for v in r["verdict"])


def test_noisy_model_is_flagged():
    human, times = _segment_30hz()
    model, _ = _segment_30hz(noise=0.03, seed=3)
    r = compare(times, _ys(model), _ys(human))
    rel = [v["error_of_lift"] for v in r["legs"].values()]
    assert max(rel) > 0.25
    assert any("größer als das Kontaktband" in v for v in r["verdict"])


def test_occluded_human_points_are_gaps():
    tracks, times = _segment_30hz()
    human = _ys(tracks)
    for f in list(human["HR"])[::3]:
        del human["HR"][f]          # verdeckt → fehlt
    r = compare(times, _ys(tracks), human)
    assert r["legs"]["HR"]["frames"] < r["legs"]["HL"]["frames"]


def test_choose_segment_prefers_irregular_cluster():
    times = {f: f * 1000 / 60 for f in range(0, 600)}       # 10 s @ 60 Hz
    analysed = set(times)
    irregular = [(30, 58), (300, 328), (328, 356), (356, 384)]
    a, b = choose_segment(irregular, times, analysed, fallback_start=0)
    assert a == 300 and (b - a) >= 0.9 * 120


def test_choose_segment_skips_excluded_frames_and_falls_back():
    times = {f: f * 1000 / 60 for f in range(0, 600)}
    analysed = set(times) - set(range(310, 320))             # Lücke im Cluster
    seg = choose_segment([(300, 328)], times, analysed, fallback_start=0)
    assert seg[0] == 0
    assert choose_segment([], times, set(), None) is None
    assert np.isfinite(seg[1])


def test_verdict_items_are_structured_and_match_text():
    human, times = _segment_30hz()
    model, _ = _segment_30hz(noise=0.03, seed=3)
    r = compare(times, _ys(model), _ys(human))
    items = r["verdict_items"]
    codes = [i["code"] for i in items]
    assert codes[0] == "keypoint_error_high"
    p = items[0]["params"]
    assert p["leg"] in ("HL", "VL", "HR", "VR") and p["pct"] > 25 and p["band_pct"] == 25
    assert len(r["verdict"]) == len(items)          # deutsche Sätze bleiben (rückwärtskompatibel)
    assert f"{p['pct']} % der Hubhöhe ({p['leg']})" in r["verdict"][0]
    for item in items:
        assert all(isinstance(v, (int, str)) for v in item["params"].values())


def test_verdict_items_identical_data():
    tracks, times = _segment_30hz()
    r = compare(times, _ys(tracks), _ys(tracks))
    by_code = {i["code"]: i["params"] for i in r["verdict_items"]}
    assert "keypoint_error_ok" in by_code and by_code["keypoint_error_ok"]["pct"] == 0
    t = by_code["takt_agreement"]
    assert t["agree"] == t["total"] and t["model_irregular"] == t["human_irregular"]
    s = by_code["stance_compare"]
    assert s["model_hind"] == s["human_hind"] and s["model_front"] == s["human_front"]
