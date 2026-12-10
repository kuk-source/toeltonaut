"""Wählbare SuperAnimal-Backbones: SimCC-/Locref-Dekodierung, Modellauswahl, Fehlerfall."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from app import ai_config, pose_factory
from app.superanimal_estimator import (
    DEFAULT_MODEL_NAME, POSE_MODELS, STRIDE, SuperAnimalPoseEstimator, decode, decode_simcc,
    refine_bins, simcc_ideal_peak,
)

K = 39
BINS = 512  # 256 px × simcc_split_ratio 2


def _gauss(n, mu, sigma=5.66, peak=1.0):
    x = np.arange(n, dtype=np.float64)
    return peak * np.exp(-((x - mu) ** 2) / (2 * sigma ** 2))


# ── SimCC ────────────────────────────────────────────────────────────────────

def test_refine_bins_recovers_gaussian_peak_between_bins():
    d = np.stack([_gauss(BINS, 100.3), _gauss(BINS, 250.0), _gauss(BINS, 400.5)])
    pos = refine_bins(d, d.argmax(axis=1))
    assert pos == pytest.approx([100.3, 250.0, 400.5], abs=1e-6)


def test_refine_bins_skips_edges_and_caps_shift():
    d = np.zeros((3, BINS))
    d[0, 0] = 1.0                       # Randbin → keine Verfeinerung
    d[1, 10:13] = 0.5                   # Plateau rechts vom argmax → höchstens ½ Bin
    d[2, 20] = d[2, 19] = d[2, 21] = -1.0  # flache Spitze (nicht konkav) → keine Verfeinerung
    d[2, :19] = d[2, 22:] = -2.0
    d[2, 20] = -0.999
    pos = refine_bins(d, d.argmax(axis=1))
    assert pos[0] == 0.0 and pos[1] == 10.5
    assert pos[2] == pytest.approx(20.0, abs=1e-3)


def test_decode_simcc_maps_bins_to_frame():
    sx = np.stack([_gauss(BINS, 2 * 80.25)] * K)
    sy = np.stack([_gauss(BINS, 2 * 200.0)] * K)
    pts = decode_simcc(sx, sy, (100, 50, 0.5), split_ratio=2.0)
    assert pts[0, 0] == pytest.approx(100 + 80.25 / 0.5, abs=1e-3)
    assert pts[0, 1] == pytest.approx(50 + 200.0 / 0.5, abs=1e-3)


def test_decode_simcc_score_is_sharpness_relative_to_training_target():
    sx = np.stack([_gauss(BINS, 300.0)] * K)          # exakt die Zielkurve → 1
    sy = np.stack([_gauss(BINS, 150.0)] * K)
    sx[1] = _gauss(BINS, 300.0) + 0.7                 # Konstante ändert die Softmax nicht
    sx[2] = _gauss(BINS, 300.0, sigma=15.0)           # breiter → unsicherer
    sy[3] = np.zeros(BINS)                            # flach → nicht gefunden
    sx[4] = _gauss(BINS, 300.0, sigma=8.0)            # min über x/y
    sy[4] = _gauss(BINS, 150.0, sigma=12.0)
    pts = decode_simcc(sx, sy, (0, 0, 1.0))
    assert pts[0, 2] == pytest.approx(1.0, abs=1e-6)
    assert pts[1, 2] == pytest.approx(1.0, abs=1e-6)
    assert 0.2 < pts[2, 2] < 0.8
    assert pts[3, 2] < 0.02
    only_y = decode_simcc(sy[4:5], sy[4:5], (0, 0, 1.0))[0, 2]
    assert pts[4, 2] == pytest.approx(only_y)
    assert np.all((pts[:, 2] >= 0) & (pts[:, 2] <= 1))


def test_simcc_ideal_peak_matches_dlc_training_target():
    # softmax(10 · Gauß σ=5,66) über 512 Bins – Bezugswert der Normierung
    assert simcc_ideal_peak(512, 5.66, 10.0) == pytest.approx(0.2124, abs=1e-3)


def test_decode_simcc_agrees_with_heatmap_decode_for_same_point():
    """Gleiche Lage → gleiche Frame-Koordinate, egal ob Heatmap- oder SimCC-Kopf."""
    x_crop, y_crop = 130.0, 66.0                 # Zellmitte der Heatmap (32·4+2, 16·4+2)
    heat = np.zeros((K, 64, 64), np.float32)
    heat[:, 16, 32] = 0.8
    sx = np.stack([_gauss(BINS, 2 * x_crop)] * K)
    sy = np.stack([_gauss(BINS, 2 * y_crop)] * K)
    params = (40, 20, 0.25)
    a, b = decode(heat, params), decode_simcc(sx, sy, params)
    assert a[:, :2] == pytest.approx(b[:, :2], abs=1e-3)


# ── Heatmap + Location-Refinement (HRNet-W48) ────────────────────────────────

def test_decode_with_locref_uses_offsets_like_dlc():
    heat = np.zeros((K, 64, 64), np.float32)
    heat[:, 10, 20] = 0.6
    locref = np.zeros((2 * K, 64, 64), np.float32)
    locref[2 * 4, 10, 20] = 0.25      # dx für Keypoint 4 (Kanal 2j)
    locref[2 * 4 + 1, 10, 20] = -0.5  # dy (Kanal 2j+1)
    pts = decode(heat, (0, 0, 1.0), locref=locref, locref_std=7.2801)
    assert pts[4, 0] == pytest.approx(20 * STRIDE + 2 + 0.25 * 7.2801)
    assert pts[4, 1] == pytest.approx(10 * STRIDE + 2 - 0.5 * 7.2801)
    assert pts[0, 0] == pytest.approx(20 * STRIDE + 2)
    assert pts[4, 2] == pytest.approx(0.6)


# ── Modellauswahl ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("value,name", [
    ("superanimal_quadruped_hrnet_w48", "superanimal_quadruped_hrnet_w48"),
    ("superanimal_hrnet_w48", "superanimal_quadruped_hrnet_w48"),
    ("rtmpose_m", "superanimal_quadruped_rtmpose_m"),
    ("HRNET_W32", "superanimal_quadruped_hrnet_w32"),
    ("/app/models/superanimal_quadruped_hrnet_w32.onnx", "superanimal_quadruped_hrnet_w32"),
])
def test_resolve_pose_model_names(value, name, tmp_path):
    spec, path = pose_factory.resolve_pose_model(value, model_dir=tmp_path)
    assert spec.name == name
    assert path.name == f"{name}.onnx"


@pytest.mark.parametrize("value", ["rtmpose_x", "hrnet", "/x/eigenes.onnx", ""])
def test_resolve_unknown_model_raises(value):
    with pytest.raises(pose_factory.PoseModelUnavailable):
        pose_factory.resolve_pose_model(value, model_dir="/tmp")


def test_env_pose_model_overrides_config(monkeypatch):
    monkeypatch.setenv("POSE_MODEL", "superanimal_quadruped_rtmpose_m")
    assert ai_config.AIConfig().pose_model == "superanimal_quadruped_rtmpose_m"
    monkeypatch.delenv("POSE_MODEL")
    assert ai_config.AIConfig().pose_model == DEFAULT_MODEL_NAME


@pytest.fixture
def factory(monkeypatch, tmp_path):
    monkeypatch.setattr(pose_factory, "_estimator", None)
    monkeypatch.setattr(pose_factory, "_estimators", {})
    outputs: dict[str, list[str]] = {}

    def session(path, *a, **k):
        return SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="input")],
                               get_outputs=lambda: [SimpleNamespace(name=o) for o in outputs[str(path)]])

    monkeypatch.setitem(sys.modules, "onnxruntime",
                        SimpleNamespace(SessionOptions=lambda: SimpleNamespace(), InferenceSession=session))

    def install(name, outs=None, meta=None):
        p = tmp_path / f"{name}.onnx"
        p.write_bytes(name.encode())
        outputs[str(p)] = outs if outs is not None else POSE_MODELS[name].outputs
        if meta is not None:
            p.with_suffix(".meta.json").write_text(json.dumps(meta))
        return p

    def configure(value):
        monkeypatch.setattr(pose_factory, "get_ai_config",
                            lambda: SimpleNamespace(pose_model=value, pose_model_dir=str(tmp_path)))

    yield SimpleNamespace(install=install, configure=configure, dir=tmp_path)
    pose_factory._estimator = None


def test_factory_loads_selected_model_and_records_name(factory):
    for name in POSE_MODELS:
        factory.install(name)
    factory.configure("superanimal_quadruped_rtmpose_m")
    est = pose_factory.get_pose_estimator()
    assert est.MODEL_NAME == "superanimal_quadruped_rtmpose_m"
    assert est.spec.head == "simcc"
    assert len(est.model_sha256) == 64
    # explizit ein anderes Modell (Vergleichsskript) – Standard-Estimator bleibt unberührt
    w48 = pose_factory.get_pose_estimator("hrnet_w48")
    assert w48.MODEL_NAME == "superanimal_quadruped_hrnet_w48" and w48.spec.locref_std
    assert pose_factory.get_pose_estimator() is est


def test_factory_missing_selected_model_has_no_fallback(factory):
    factory.install(DEFAULT_MODEL_NAME)          # W32 wäre da …
    factory.configure("superanimal_quadruped_hrnet_w48")
    with pytest.raises(pose_factory.PoseModelUnavailable, match="hrnet_w48 nicht vorhanden"):
        pose_factory.get_pose_estimator()        # … wird aber nicht stillschweigend genommen
    assert pose_factory._estimator is None


def test_estimator_rejects_wrong_head_outputs(factory):
    factory.install("superanimal_quadruped_rtmpose_m", outs=["heatmaps"])
    factory.configure("rtmpose_m")
    with pytest.raises(pose_factory.PoseModelUnavailable, match="passen nicht"):
        pose_factory.get_pose_estimator()


def test_estimator_rejects_mismatching_simcc_meta(factory):
    factory.install("superanimal_quadruped_rtmpose_m",
                    meta={"head": "simcc", "input_size": 256, "simcc_split_ratio": 2.0,
                          "sigma": [5.66, 5.66], "kl_beta": 20.0})
    factory.configure("rtmpose_m")
    with pytest.raises(pose_factory.PoseModelUnavailable, match="kl_beta"):
        pose_factory.get_pose_estimator()


def test_estimator_rejects_mismatching_meta(factory):
    factory.install("superanimal_quadruped_hrnet_w48",
                    meta={"head": "heatmap", "input_size": 256, "locref_std": None})
    factory.configure("hrnet_w48")
    with pytest.raises(pose_factory.PoseModelUnavailable, match="locref_std"):
        pose_factory.get_pose_estimator()


def test_estimate_raw_dispatches_simcc(factory, monkeypatch):
    p = factory.install("superanimal_quadruped_rtmpose_m")
    est = SuperAnimalPoseEstimator(p, spec=POSE_MODELS["superanimal_quadruped_rtmpose_m"])
    sx = np.stack([_gauss(BINS, 2 * 128.0)] * K)[None]
    sy = np.stack([_gauss(BINS, 2 * 64.0)] * K)[None]
    est._session = SimpleNamespace(run=lambda *_: [sx.astype(np.float32), sy.astype(np.float32)])
    frame = np.zeros((300, 400, 3), np.uint8)
    pts = est.estimate_raw(frame, (100, 100, 356, 356))  # 256er-Box → Maßstab 1
    assert pts[0, :2] == pytest.approx([100 + 128.0, 100 + 64.0], abs=1e-3)
    assert pts[0, 2] == pytest.approx(1.0, abs=1e-6)
    assert len(est.estimate(frame, (100, 100, 356, 356))) == 22
