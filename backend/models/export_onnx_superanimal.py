"""Exportiert DeepLabCut SuperAnimal-Quadruped (39 KP) → ONNX, wahlweise mit einem von drei
Backbones aus demselben HF-Repo (``mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped``):

  hrnet_w32  – Standard seit v0.3, Heatmap-Kopf („deconv“-Variante, ohne Locref)
  hrnet_w48  – größeres HRNet, DLC-Standard-Top-Down-Kopf: Heatmap + Location-Refinement
  rtmpose_m  – RTMPose (CSPNeXt-m + RTMCC-Kopf), SimCC-Ausgabe

Läuft nur in der Docker-Build-Stufe `superanimal-export` (oder lokal in einem venv mit
`deeplabcut`); das Produktions-Image enthält nur die erzeugten .onnx-Dateien.

Gemeinsam (DLC 3.0.3, Top-Down): Eingabe 256×256 RGB, ImageNet-normalisiert
(``data.inference.normalize_images``), gleicher quadratischer Ausschnitt um die Box.

Ausgaben:
  Heatmap (W32):    ``heatmaps`` (1, 39, 64, 64), Stride 4, ohne Location-Refinement.
                    x_crop = argmax_x * 4 + 2, Score = Heatmap-Maximum.
  Heatmap (W48):    zusätzlich ``locref`` (1, 78, 64, 64), Kanal 2j/2j+1 = dx/dy von KP j;
                    x_crop = argmax_x * 4 + 2 + dx * 7.2801 (DLC HeatmapPredictor).
  SimCC (RTMPose):  ``simcc_x`` (1, 39, 512), ``simcc_y`` (1, 39, 512) – rohe Logits des
                    RTMCC-Kopfs, simcc_split_ratio 2 → Bin b entspricht x_crop = b / 2
                    (DLC SimCCGenerator: Ziel-Bin = round(x * 2), kein Halb-Bin-Versatz).

DLC 3.0.3 kennt für SuperAnimal-Quadruped nur hrnet_w32/resnet_50/rtmpose_s/rtmpose_x als
Modellzoo-Configs und lädt w48/rtmpose_m nicht selbst herunter. Für diese beiden wird die
Zoo-Config aus der Geschwister-Config (hrnet_w32 bzw. rtmpose_s) und der DLC-Backbone-
Config (``config/backbones/<backbone>.yaml``) gebaut (W48: Kopf aus
``config/base/head_topdown.yaml``, so wie der Checkpoint trainiert wurde); die Gewichte kommen per
``hf_hub_download`` mit fester Revision. ``load_state_dict(strict=True)`` prüft, dass die
Architektur exakt zum Checkpoint passt (jede falsche Kanalzahl bricht den Export ab).

Neben der .onnx schreibt das Skript:
  <ausgabe>.names.json – Keypoint-Reihenfolge (Abgleich mit dem Mapping im Estimator)
  <ausgabe>.meta.json  – Kopf-Typ und Dekodier-Parameter aus der DLC-Config (der Estimator
                         prüft sie gegen seine Registry)

Nutzung: python export_onnx_superanimal.py <backbone> <ausgabe.onnx>
"""
import copy
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from deeplabcut.pose_estimation_pytorch.config.pose import PoseConfig
from deeplabcut.pose_estimation_pytorch.models import PoseModel
from deeplabcut.pose_estimation_pytorch.modelzoo.utils import (
    get_model_configs_folder_path,
    get_snapshot_folder_path,
    get_super_animal_model_config_path,
    get_super_animal_snapshot_path,
)

SUPER_ANIMAL = "superanimal_quadruped"
DETECTOR = "fasterrcnn_resnet50_fpn_v2"  # nur für die Config-Erzeugung, wird nicht exportiert
HF_REPO = "mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped"
# Feste Revision des HF-Repos (Stand 30.06.2025) – reproduzierbarer Download
HF_REVISION = "1ad30fb80cd666f1e5c91578d1cf63bccfa84f80"

INPUT_SIZE = 256

# backbone → (Zoo-Config als Vorlage, DLC-Backbone-Config); None = Zoo-Config existiert
BACKBONES: dict[str, tuple[str, str] | None] = {
    "hrnet_w32": None,
    "hrnet_w48": ("hrnet_w32", "hrnet_w48"),
    "rtmpose_m": ("rtmpose_s", "cspnext_m"),
}


def _dlc_config_dir() -> Path:
    import deeplabcut.pose_estimation_pytorch as pe
    return Path(pe.__file__).parent / "config"


def _ensure_zoo_config(backbone: str) -> None:
    """Zoo-Config für Backbones, die DLC 3.0.3 nicht mitliefert, aus Vorlage + Backbone bauen."""
    spec = BACKBONES[backbone]
    target = get_super_animal_model_config_path(model_name=backbone)
    if spec is None or target.exists():
        return
    template_name, backbone_cfg_name = spec
    cfg = yaml.safe_load(get_super_animal_model_config_path(model_name=template_name).read_text())
    bb = yaml.safe_load((_dlc_config_dir() / "backbones" / f"{backbone_cfg_name}.yaml").read_text())
    cfg = copy.deepcopy(cfg)
    cfg["model"]["backbone"].update(bb["model"]["backbone"])
    channels = int(bb["model"]["backbone_output_channels"])
    cfg["model"]["backbone_output_channels"] = channels
    head = cfg["model"]["heads"]["bodypart"]
    if head["type"] == "HeatmapHead":
        # Der W48-Checkpoint hat den Standard-Top-Down-Kopf von DLC (1×1-final_conv +
        # Location-Refinement, base/head_topdown.yaml), nicht den „deconv“-Kopf des W32.
        head = yaml.safe_load((_dlc_config_dir() / "base" / "head_topdown.yaml").read_text())
        cfg["model"]["heads"]["bodypart"] = head
    elif head["type"] == "RTMCCHead":
        head["in_channels"] = channels
    else:
        raise ValueError(f"Unbekannter Kopf {head['type']}")
    cfg["net_type"] = backbone
    get_model_configs_folder_path().mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Zoo-Config für {backbone} erzeugt (Vorlage {template_name}, Backbone {backbone_cfg_name})")


def _snapshot_path(backbone: str) -> str:
    path = get_super_animal_snapshot_path(dataset=SUPER_ANIMAL, model_name=backbone, download=False)
    if not path.exists():
        if BACKBONES[backbone] is None:
            # Von DLC registriert: über den DLC-Weg (bisheriges Verhalten, gleiche Datei)
            path = get_super_animal_snapshot_path(dataset=SUPER_ANIMAL, model_name=backbone)
        else:
            from huggingface_hub import hf_hub_download
            src = hf_hub_download(HF_REPO, f"{SUPER_ANIMAL}_{backbone}.pt", revision=HF_REVISION)
            get_snapshot_folder_path().mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, path)
    return str(path)


class _HeatmapOnly(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)["bodypart"]["heatmap"]


class _HeatmapLocref(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)["bodypart"]
        return out["heatmap"], out["locref"]


class _SimCCOnly(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)["bodypart"]
        return out["x"], out["y"]


def main(backbone: str, out_path: str) -> None:
    if backbone not in BACKBONES:
        raise SystemExit(f"Unbekanntes Backbone {backbone!r} – erlaubt: {', '.join(BACKBONES)}")
    _ensure_zoo_config(backbone)
    cfg = PoseConfig.build_for_superanimal_inference(
        super_animal=SUPER_ANIMAL, model_name=backbone, detector_name=DETECTOR,
        max_individuals=1, device="cpu",
    )
    model = PoseModel.build(cfg["model"])
    snap = torch.load(_snapshot_path(backbone), map_location="cpu", weights_only=False)
    # strict: jede Abweichung zwischen Config und Checkpoint bricht den Export ab
    model.load_state_dict(snap["model"] if "model" in snap else snap, strict=True)
    model.eval()

    head_cfg = cfg["model"]["heads"]["bodypart"]
    names = list(cfg["metadata"]["bodyparts"])
    k = len(names)
    dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
    if head_cfg["type"] == "HeatmapHead":
        hw = INPUT_SIZE // 4
        if head_cfg["predictor"].get("location_refinement"):
            wrapper = _HeatmapLocref(model).eval()
            outputs = ["heatmaps", "locref"]
            expected = [(1, k, hw, hw), (1, 2 * k, hw, hw)]
            meta = {"head": "heatmap", "stride": 4, "locref_std": float(head_cfg["predictor"]["locref_std"])}
        else:
            wrapper = _HeatmapOnly(model).eval()
            outputs = ["heatmaps"]
            expected = [(1, k, hw, hw)]
            meta = {"head": "heatmap", "stride": 4, "locref_std": None}
    elif head_cfg["type"] == "RTMCCHead":
        wrapper = _SimCCOnly(model).eval()
        outputs = ["simcc_x", "simcc_y"]
        ratio = float(head_cfg["simcc_split_ratio"])
        sigma = head_cfg["predictor"].get("sigma")
        # kl_beta: Softmax-Temperatur des KL-Verlusts (Konfidenz-Normierung im Estimator)
        meta = {"head": "simcc", "simcc_split_ratio": ratio, "sigma": sigma,
                "kl_beta": head_cfg["criterion"]["x"].get("beta"),
                "decode_beta": head_cfg["predictor"].get("decode_beta")}
        bins = int(round(INPUT_SIZE * ratio))
        expected = [(1, k, bins), (1, k, bins)]
    else:
        raise ValueError(f"Kopf {head_cfg['type']} wird nicht exportiert")
    meta.update({"backbone": backbone, "input_size": INPUT_SIZE, "num_keypoints": k,
                 "normalize": "imagenet", "colormode": "RGB",
                 "outputs": outputs})

    with torch.no_grad():
        ref = wrapper(dummy)
    ref = [ref.numpy()] if isinstance(ref, torch.Tensor) else [r.numpy() for r in ref]
    torch.onnx.export(
        wrapper, dummy, out_path,
        input_names=["input"], output_names=outputs,
        dynamic_axes={"input": {0: "batch"}, **{o: {0: "batch"} for o in outputs}},
        opset_version=17, dynamo=False,
    )

    import onnxruntime as ort

    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input": dummy.numpy()})
    for o, g, r, e in zip(outputs, got, ref, expected):
        assert g.shape == e, f"{o}: unerwartete Form {g.shape}, erwartet {e}"
        err = float(np.abs(g - r).max())
        assert err < 1e-3, f"{o}: ONNX weicht von PyTorch ab: {err}"
        print(f"SuperAnimal {backbone} ONNX OK – {o} {g.shape}, max. Abweichung {err:.2e}")

    base = Path(out_path)
    json.dump(names, open(base.with_suffix(".names.json"), "w"))
    json.dump(meta, open(base.with_suffix(".meta.json"), "w"), indent=1)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
