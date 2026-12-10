"""Pose-Pfad ohne stille Fallbacks, Versionierung, Zeitstempel, Sub-Pixel (Review W4/W5/N4)."""
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from app import ai_config, pose_factory, video_processor
from app.horse10_schema import HORSE10_KEYPOINTS
from app.superanimal_estimator import STRIDE, decode, file_sha256, refine_subpixel


# ── pose_factory: kein Fallback ──────────────────────────────────────────────

@pytest.fixture
def fresh_factory(monkeypatch):
    monkeypatch.setattr(pose_factory, "_estimator", None)
    monkeypatch.setattr(pose_factory, "_estimators", {})
    yield
    pose_factory._estimator = None


def _cfg(monkeypatch, path, model_dir=None):
    monkeypatch.setattr(pose_factory, "get_ai_config",
                        lambda: SimpleNamespace(pose_model=path, pose_model_dir=model_dir))


W32 = "superanimal_quadruped_hrnet_w32.onnx"


def test_factory_missing_model_raises_instead_of_fallback(monkeypatch, tmp_path, fresh_factory):
    monkeypatch.setitem(sys.modules, "onnxruntime", types.ModuleType("onnxruntime"))
    _cfg(monkeypatch, str(tmp_path / W32))
    with pytest.raises(pose_factory.PoseModelUnavailable, match="nicht vorhanden"):
        pose_factory.get_pose_estimator()
    assert pose_factory._estimator is None   # kein Ersatz-Estimator gemerkt


def test_factory_broken_runtime_raises(monkeypatch, tmp_path, fresh_factory):
    model = tmp_path / W32
    model.write_bytes(b"onnx")

    def _boom(*a, **k):
        raise RuntimeError("kaputt")

    monkeypatch.setitem(sys.modules, "onnxruntime",
                        SimpleNamespace(SessionOptions=lambda: SimpleNamespace(), InferenceSession=_boom))
    _cfg(monkeypatch, str(model))
    with pytest.raises(pose_factory.PoseModelUnavailable, match="kaputt"):
        pose_factory.get_pose_estimator()


def _session(*outputs):
    return SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="input")],
                           get_outputs=lambda: [SimpleNamespace(name=o) for o in outputs])


def test_factory_loads_superanimal_and_hashes_weights(monkeypatch, tmp_path, fresh_factory):
    model = tmp_path / W32
    model.write_bytes(b"gewichte")
    session = _session("heatmaps")
    monkeypatch.setitem(sys.modules, "onnxruntime",
                        SimpleNamespace(SessionOptions=lambda: SimpleNamespace(),
                                        InferenceSession=lambda *a, **k: session))
    _cfg(monkeypatch, str(model))
    est = pose_factory.get_pose_estimator()
    assert est.MODEL_NAME == "superanimal_quadruped_hrnet_w32"
    assert est.model_sha256 == file_sha256(model)
    assert len(est.model_sha256) == 64
    assert pose_factory.get_pose_estimator() is est   # einmal geladen, einmal gehasht


def test_ai_config_has_no_fallback_fields(monkeypatch):
    monkeypatch.delenv("POSE_MODEL", raising=False)
    cfg = ai_config.AIConfig()
    assert cfg.pose_model == "superanimal_quadruped_hrnet_w32"   # Standard bleibt W32
    for gone in ("model_version", "pose_model_fallback", "pose_config", "rider_masking"):
        assert not hasattr(cfg, gone)


# ── Sub-Pixel-Dekodierung (W4) ───────────────────────────────────────────────

def _gauss(cx: float, cy: float, sigma: float = 2.0, size: int = 64) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2)).astype(np.float32)


@pytest.mark.parametrize("cx, cy", [(20.3, 10.7), (31.5, 40.49), (5.0, 5.0), (50.8, 22.2), (12.45, 60.1)])
def test_subpixel_on_gaussian_heatmap(cx, cy):
    heat = _gauss(cx, cy)[None] * 0.9
    iy, ix = np.divmod(heat.reshape(1, -1).argmax(axis=1), 64)
    x, y = refine_subpixel(heat, ix, iy)
    assert abs(x[0] - cx) < 0.1 and abs(y[0] - cy) < 0.1


def test_decode_uses_subpixel_position():
    heat = np.zeros((39, 64, 64), np.float32)
    heat[:] = _gauss(20.3, 10.7) * 0.8
    pts = decode(heat, (100, 50, 0.5))
    assert pts[0, 0] == pytest.approx(100 + (20.3 * STRIDE + STRIDE / 2) / 0.5, abs=0.1 * STRIDE / 0.5)
    assert pts[0, 1] == pytest.approx(50 + (10.7 * STRIDE + STRIDE / 2) / 0.5, abs=0.1 * STRIDE / 0.5)
    assert pts[0, 2] == pytest.approx(float(heat[0].max()))   # Score = Heatmap-Maximum


def test_subpixel_keeps_integer_position_at_border_and_plateau():
    heat = np.zeros((2, 64, 64), np.float32)
    heat[0, 0, 7] = 1.0          # Rand → keine Nachbarn
    heat[1] = 0.5                # Plateau → Hesse-Matrix nicht negativ definit
    ix, iy = np.array([7, 30]), np.array([0, 30])
    x, y = refine_subpixel(heat, ix, iy)
    assert (x[0], y[0]) == (7, 0)
    assert (x[1], y[1]) == (30, 30)


# ── Zeitstempel aus dem Video (W5) ───────────────────────────────────────────

def test_frame_clock_uses_pts_for_variable_frame_rate():
    clock = video_processor.FrameClock(fps=30.0, stride=1)
    pts = [0.0, 33.0, 70.0, 99.5, 140.0]   # VFR: Abstände schwanken
    assert [clock.stamp(i, p) for i, p in enumerate(pts)] == pts
    assert clock.fallbacks == 0


def test_frame_clock_falls_back_on_implausible_values(caplog):
    clock = video_processor.FrameClock(fps=50.0, stride=2)
    out = [
        clock.stamp(0, 0.0),      # erstes Bild bei 0 ms: gültig
        clock.stamp(2, 0.0),      # 0 nach dem ersten Bild → Fallback 2·20 ms
        clock.stamp(4, 30.0),     # rückwärts (< 40) → Fallback 80 ms
        clock.stamp(6, None),     # fehlt → 120 ms
        clock.stamp(8, 170.0),    # wieder plausibel
    ]
    assert out == [0.0, 40.0, 80.0, 120.0, 170.0]
    assert clock.fallbacks == 3
    assert "Fallback" in caplog.text


def test_capture_pos_msec_reads_ultralytics_loader():
    class Cap:
        def isOpened(self):
            return True

        def get(self, prop):
            assert prop == video_processor.cv2.CAP_PROP_POS_MSEC
            return 1234.5

    model = SimpleNamespace(predictor=SimpleNamespace(dataset=SimpleNamespace(cap=Cap())))
    assert video_processor._capture_pos_msec(model) == 1234.5
    assert video_processor._capture_pos_msec(SimpleNamespace(predictor=None)) is None


# ── Schreibpfad: pose_model / sha256 / Zeitstempel (N4) ──────────────────────

class _FakeCap:
    PROPS = {"count": 3, "fps": 30.0, "w": 640, "h": 360}

    def __init__(self, *_):
        pass

    def get(self, prop):
        return {1: self.PROPS["count"], 2: self.PROPS["fps"], 3: self.PROPS["w"], 4: self.PROPS["h"]}[prop]

    def release(self):
        pass


def _fake_cv2():
    return SimpleNamespace(
        CAP_PROP_FRAME_COUNT=1, CAP_PROP_FPS=2, CAP_PROP_FRAME_WIDTH=3, CAP_PROP_FRAME_HEIGHT=4,
        CAP_PROP_POS_MSEC=5, COLOR_BGR2GRAY=6, INTER_AREA=7,
        VideoCapture=_FakeCap,
        VideoWriter=lambda *a, **k: SimpleNamespace(write=lambda f: None, release=lambda: None),
        VideoWriter_fourcc=lambda *a: 0,
        cvtColor=lambda img, code: img[..., 0],
    )


class _Box:
    def __init__(self, xyxy):
        self.xyxy = np.array([xyxy], dtype=float)
        self.conf = np.array([0.9])


class _Boxes(list):
    id = None   # kein ByteTrack-ID → größte Box


class _FakeModel:
    """YOLO-Ersatz: liefert Bilder und – wie Ultralytics – den Decoder unter predictor.dataset.cap."""

    def __init__(self, pts):
        self.predictor = None
        self._pts = pts

    def track(self, **_):
        state = {"ms": None}
        cap = SimpleNamespace(isOpened=lambda: True, get=lambda prop: state["ms"])
        self.predictor = SimpleNamespace(dataset=SimpleNamespace(cap=cap), trackers=[])
        for ms in self._pts:
            state["ms"] = ms
            yield SimpleNamespace(orig_img=np.zeros((360, 640, 3), np.uint8),
                                  boxes=_Boxes([_Box((100, 100, 400, 300))]))


class _FakeEstimator:
    MODEL_NAME = "superanimal_quadruped_hrnet_w32"
    model_sha256 = "ab" * 32
    FETLOCK_INDICES = None

    def estimate(self, frame, bbox, facing_left=True):
        return [(200, 250, 0.9)] * len(HORSE10_KEYPOINTS)

    def keypoint_names(self):
        return HORSE10_KEYPOINTS


class _RecordingWriter:
    instances: list = []

    def __init__(self, video_id):
        self.calls = []
        _RecordingWriter.instances.append(self)

    def __getattr__(self, name):
        return lambda *a, **k: self.calls.append((name, a, k))


@pytest.fixture
def processor(monkeypatch):
    _RecordingWriter.instances = []
    monkeypatch.setattr(video_processor, "cv2", _fake_cv2())
    monkeypatch.setattr(video_processor, "_DbWriter", _RecordingWriter)
    monkeypatch.setattr(video_processor, "_transcode_h264", lambda src, dst: None)
    monkeypatch.setattr(video_processor, "detect_facing", lambda *a, **k: True)
    monkeypatch.setattr(video_processor, "_compute_bg_flow", lambda *a, **k: 0.0)
    monkeypatch.setattr(video_processor, "get_pose_estimator", lambda: _FakeEstimator())
    vp = video_processor.VideoProcessor.__new__(video_processor.VideoProcessor)
    return vp


def test_process_writes_pose_model_sha_and_pts_timestamps(processor, tmp_path):
    processor.model = _FakeModel([0.0, 31.0, 70.0])
    processor.process("in.mov", str(tmp_path / "out.mp4"), lambda p, m: None, video_db_id="vid-1")
    (w,) = _RecordingWriter.instances
    assert ("set_pose_model", ("superanimal_quadruped_hrnet_w32", "ab" * 32), {}) in w.calls
    writes = [c for c in w.calls if c[0] == "write"]
    assert [c[1][0] for c in writes] == [0, 1, 2]              # frame_nr
    assert [c[1][1] for c in writes] == [0.0, 31.0, 70.0]      # timestamp_ms aus PTS, nicht n·1000/fps


def test_process_fails_without_pose_model_before_writing(processor, monkeypatch, tmp_path):
    def _unavailable():
        raise pose_factory.PoseModelUnavailable("Pose-Modell SuperAnimal nicht ladbar (x)")

    monkeypatch.setattr(video_processor, "get_pose_estimator", _unavailable)
    processor.model = _FakeModel([0.0])
    with pytest.raises(pose_factory.PoseModelUnavailable):
        processor.process("in.mov", str(tmp_path / "out.mp4"), lambda p, m: None, video_db_id="vid-2")
    assert _RecordingWriter.instances == []
