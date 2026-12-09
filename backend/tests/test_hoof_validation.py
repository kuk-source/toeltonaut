"""Huf-Validierung (R5.3): Abschnittswahl und Vergleich Modell vs. Mensch."""

import asyncio
import io
from types import SimpleNamespace
from unittest.mock import patch

from app import core, job_store, original_video
from app.hoof_validation import (
    MATCH_MS, choose_segments, compare, compare_series, hybrid_tracks, normalize_segments,
)
from app.models import JobState
from app.routers import jobs as jobs_router
from app.routers import validation as val_router
from app.timeseries import build_hoof_series
from tests.gait_synth import TOELT, make_tracks

JID = "11111111-2222-3333-4444-666666666666"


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


# ── Abschnittswahl (W3: mehrere Abschnitte) ──────────────────────────────────

def _three_passes():
    """3 Durchgänge à 10 s @ 60 Hz, dazwischen nicht analysierte Frames."""
    times = {f: f * 1000 / 60 for f in range(0, 3000)}
    analysed = set(range(0, 600)) | set(range(1200, 1800)) | set(range(2400, 3000))
    return times, analysed


def _overlap(s, t):
    return not (s["end_frame"] < t["start_frame"] or t["end_frame"] < s["start_frame"])


def test_choose_segments_three_kinds_disjoint_and_analysed():
    times, analysed = _three_passes()
    irregular = [(30, 58), (300, 328), (328, 356), (356, 384)]
    segs = choose_segments(irregular, times, analysed)
    assert len(segs) == 3
    kinds = {s["kind"]: s for s in segs}
    assert set(kinds) == {"most_errors", "no_errors", "other_pass"}
    # (a) enthält den Cluster
    a = kinds["most_errors"]
    assert a["start_frame"] <= 300 and a["end_frame"] >= 384
    # (b) berührt keinen gemeldeten Fehler
    b = kinds["no_errors"]
    assert all(e < b["start_frame"] or s > b["end_frame"] for s, e in irregular)
    # alle: ~2 s, vollständig analysiert, überlappungsfrei, zeitlich sortiert
    for s in segs:
        span = times[s["end_frame"]] - times[s["start_frame"]]
        assert 1800 <= span <= 2000
        assert set(range(s["start_frame"], s["end_frame"] + 1)) <= analysed
    assert not any(_overlap(x, y) for i, x in enumerate(segs) for y in segs[i + 1:])
    assert [s["start_frame"] for s in segs] == sorted(s["start_frame"] for s in segs)
    # (b) und (c) liegen in anderen Durchgängen als (a)
    run = lambda s: s["start_frame"] // 1200   # noqa: E731
    assert len({run(s) for s in segs}) == 3


def test_choose_segments_without_errors_still_three():
    times, analysed = _three_passes()
    segs = choose_segments([], times, analysed)
    assert len(segs) == 3
    assert "most_errors" not in {s["kind"] for s in segs}
    assert not any(_overlap(x, y) for i, x in enumerate(segs) for y in segs[i + 1:])


def test_choose_segments_one_short_pass_and_gaps():
    times = {f: f * 1000 / 60 for f in range(0, 600)}
    analysed = set(times) - set(range(310, 320))             # Lücke im Fehler-Cluster
    segs = choose_segments([(300, 328)], times, analysed)
    for s in segs:
        assert not set(range(s["start_frame"], s["end_frame"] + 1)) & set(range(310, 320))
    assert 1 <= len(segs) <= 3
    assert choose_segments([], times, set()) == []


def test_normalize_segments_accepts_old_and_new_form():
    assert normalize_segments(None) == []
    assert normalize_segments({"start_frame": 15, "end_frame": 134}) == [
        {"start_frame": 15, "end_frame": 134, "kind": "manual"}]
    new = {"segments": [{"start_frame": 900, "end_frame": 1019, "kind": "no_errors"},
                        {"start_frame": 15, "end_frame": 134, "kind": "most_errors"},
                        {"start_frame": 5, "end_frame": 5}, "kaputt"]}
    assert [s["start_frame"] for s in normalize_segments(new)] == [15, 900]


# ── Matching 40 ms und Produktions-Zeitreihe ────────────────────────────────

def _shifted(shift_ms):
    human, times = make_tracks(TOELT, duration_ms=2000, fps=60.0)
    model, _ = make_tracks(TOELT, duration_ms=2000, fps=60.0,
                           leg_offset_ms={"HL": shift_ms, "VL": shift_ms, "HR": shift_ms, "VR": shift_ms})
    return compare(times, _ys(model), _ys(human))


def test_match_window_is_40ms():
    assert MATCH_MS == 40.0
    ok = _shifted(25.0)["foot_on"]
    # höchstens ein Randereignis (Modell um 25 ms aus dem 2-s-Fenster geschoben) fehlt
    assert ok["human"] > 0 and ok["matched"] >= ok["human"] - 1 and ok["unmatched_human"] <= 1
    assert 15 <= ok["offset_ms_median"] <= 35 and ok["offset_ms_p90"] <= 40
    far = _shifted(80.0)["foot_on"]                # früher (120 ms) noch ein Treffer
    assert far["matched"] < far["human"]
    assert far["unmatched_human"] > 0 and far["unmatched_model"] > 0
    assert any(i["code"] == "foot_on_offset" for i in _shifted(25.0)["verdict_items"])


def test_compare_uses_whole_video_series_and_restricts_to_segments():
    tracks, times = make_tracks(TOELT, duration_ms=8000, fps=60.0)
    ys = _ys(tracks)
    ranges = [(60, 179), (300, 419)]
    human = {leg: {f: y for f, y in d.items() if any(a <= f <= b for a, b in ranges)}
             for leg, d in ys.items()}
    model_y = human
    sm = build_hoof_series(tracks, frame_times=times)
    sh = build_hoof_series(hybrid_tracks(tracks, human, ranges), frame_times=times)
    r = compare_series(sm, sh, ranges, model_y, human, times)
    assert r["foot_on"]["matched"] == r["foot_on"]["human"]
    # 2 × 2 s bei 500 ms/Zyklus, 4 Beine: ~32 Ereignisse – nicht die ~64 aus 8 s
    assert 28 <= r["foot_on"]["human"] <= 36
    assert r["foot_on"]["offset_ms_p90"] == 0.0
    assert all(v["error_median"] == 0.0 for v in r["legs"].values())
    one = compare_series(sm, sh, ranges[:1], model_y, human, times)
    assert one["foot_on"]["human"] < r["foot_on"]["human"]


def test_hybrid_replaces_only_segment_values():
    tracks = {"HL": [{"frame": f, "y_norm": 0.5} for f in range(10)]}
    h = hybrid_tracks(tracks, {"HL": {4: 0.9}}, [(3, 5)])
    got = {p["frame"]: p["y_norm"] for p in h["HL"]}
    assert got[4] == 0.9 and 3 not in got and 5 not in got and got[6] == 0.5


# ── Raster: Original vs. Ausgabevideo ────────────────────────────────────────

def test_task_frames_raster():
    frames = [SimpleNamespace(frame_nr=f) for f in range(10, 20)]
    out = val_router.task_frames(frames, {"source": "output", "output_stride": 2})
    assert [f.frame_nr for f in out] == [10, 12, 14, 16, 18]
    orig = val_router.task_frames(frames, {"source": "original", "output_stride": 2})
    assert len(orig) == 10


def test_image_stride_with_and_without_original():
    async def stride(db, jid):
        return 2

    async def run(path):
        async def op(db, jid):
            return path
        with patch.object(original_video, "original_path", op), \
             patch.object(original_video, "_output_stride", stride):
            return await original_video.image_stride(None, JID)

    assert asyncio.run(run("/u/x.mov")) == 1
    assert asyncio.run(run(None)) == 2


def _done_job(*a, **k):
    async def _get(db, job_id):
        return JobState(job_id=JID, status="done", output_path=f"/o/{JID}.mp4", input_path="")
    return _get


def test_frame_endpoint_serves_original(client):
    async def op(db, jid):
        return "/u/orig.mov"
    calls = []
    with patch.object(jobs_router, "get_job", _done_job()), \
         patch.object(jobs_router, "original_path", op), \
         patch.object(jobs_router, "frame_jpeg", lambda p, n: calls.append((p, n)) or b"JPG"):
        res = client.get(f"/api/frame/{JID}/17")
    assert res.status_code == 200 and res.content == b"JPG"
    assert calls == [("/u/orig.mov", 17)]           # ungerade frame_nr: nur mit Original


# ── Original anhängen ───────────────────────────────────────────────────────

async def _no_owner(*a, **k):
    return None


def _facts(fps, max_frame):
    async def f(db, jid):
        return fps, max_frame
    return f


async def _state(job_id, db):
    return {"segments": [], "raster": {"source": "original"}}


def _attach(client, probe, facts, name="kappi.mov", job=None):
    with patch.object(val_router, "_require_owner", _no_owner), \
         patch.object(val_router, "get_job", job or _done_job()), \
         patch.object(val_router, "_probe_video", lambda p: probe), \
         patch.object(val_router, "_analysis_facts", facts), \
         patch.object(val_router, "check_alignment", lambda *a: [0, 0, 0]), \
         patch.object(val_router, "get_hoof_validation", _state):
        return client.post(f"/api/validation/original/{JID}",
                           files={"file": (name, io.BytesIO(b"v" * 500), "video/quicktime")})


def _uploads():
    return list(val_router.UPLOADS_DIR.glob(f"{JID}*"))


def test_attach_original_ok(client):
    from tests.conftest import _mock_session
    _mock_session.execute.reset_mock()
    res = _attach(client, (59.94, 3500), _facts(60.0, 3462))
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["original"]["aligned"] is True and body["original"]["frame_count"] == 3500
    saved = val_router.UPLOADS_DIR / f"{JID}.mov"
    assert saved.read_bytes() == b"v" * 500
    assert not [p for p in _uploads() if ".tmp." in p.name]
    stmts = [str(c.args[0]) for c in _mock_session.execute.call_args_list if c.args]
    assert any("keep_original" in s and "UPDATE videos" in s for s in stmts)
    saved.unlink()


def test_attach_original_rejects_other_fps(client):
    res = _attach(client, (30.0, 3500), _facts(60.0, 3462))
    assert res.status_code == 409 and "fps" in res.json()["detail"]
    assert _uploads() == []


def test_attach_original_rejects_too_short(client):
    res = _attach(client, (60.0, 3000), _facts(60.0, 3462))
    assert res.status_code == 409 and "kürzer" in res.json()["detail"]
    assert _uploads() == []


def test_attach_original_rejects_unreadable_unknown_fps_format_and_running(client):
    assert _attach(client, (0.0, 0), _facts(60.0, 3462)).status_code == 422
    assert _attach(client, (60.0, 3500), _facts(None, 3462)).status_code == 409
    assert _attach(client, (60.0, 3500), _facts(60.0, 3462), name="a.txt").status_code == 400

    def running(*a, **k):
        async def _get(db, job_id):
            return JobState(job_id=JID, status="processing", output_path="", input_path="")
        return _get
    assert _attach(client, (60.0, 3500), _facts(60.0, 3462), job=running()).status_code == 404
    assert _uploads() == []


# ── keep_original: kein automatisches Löschen ───────────────────────────────

def test_process_job_keeps_original(monkeypatch, tmp_path):
    src = tmp_path / "orig.mov"
    src.write_bytes(b"x")
    updates = []
    job = JobState(job_id="j3", input_path=str(src), output_path="/o/j3.mp4", keep_original=True)
    monkeypatch.setattr(core, "UPLOAD_TTL_HOURS", 0)
    monkeypatch.setattr(job_store, "get_sync", lambda jid: job)
    monkeypatch.setattr(job_store, "update_sync", lambda jid, **v: updates.append(v) or True)
    monkeypatch.setattr(job_store, "prepare_rerun_sync", lambda jid: 0)
    monkeypatch.setattr(job_store, "finish_rerun_sync", lambda jid: 0)

    class P:
        def process(self, *a, **k):
            return "Tölt", None, 4.0, 30.0

    monkeypatch.setattr(core, "get_processor", lambda: P())
    core._process_job("j3")
    assert src.exists()
    assert updates[-1]["status"] == "done" and "input_path" not in updates[-1]

    job.keep_original = False
    core._process_job("j3")
    assert not src.exists() and updates[-1]["input_path"] == ""


def test_ttl_cleanup_skips_keep_original(monkeypatch):
    sqls = []

    class Cur:
        def execute(self, sql, params=None):
            sqls.append(sql)

        def fetchall(self):
            return []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class Conn(Cur):
        def cursor(self):
            return Cur()

        def commit(self):
            pass

    monkeypatch.setattr(core, "UPLOAD_TTL_HOURS", 24)
    monkeypatch.setattr(job_store, "_connect", lambda *a, **k: Conn())
    core._cleanup_expired_files()
    upload_sql = [s for s in sqls if "input_path = ''" in s]
    assert upload_sql and "NOT keep_original" in upload_sql[0]
