"""Exportiert DeepLabCut SuperAnimal-Quadruped (HRNet-W32, 39 KP) → ONNX.

Läuft nur in der Docker-Build-Stufe `superanimal-export` (oder lokal in einem venv mit
`deeplabcut`); das Produktions-Image enthält nur die erzeugte .onnx-Datei.

Modell: Top-Down, Eingabe 256×256 RGB, ImageNet-normalisiert; Ausgabe 39 Heatmaps
64×64 (Stride 4), keine Location-Refinement-Offsets. Koordinaten-Rückrechnung:
  x_crop = argmax_x * 4 + 2   (analog y), Score = Heatmap-Maximum (auf 0…1 geclippt)

Nutzung: python export_onnx_superanimal.py <ausgabe.onnx> [<keypoint_namen.json>]
"""
import json
import sys

import torch
import torch.nn as nn
from deeplabcut.pose_estimation_pytorch.config.pose import PoseConfig
from deeplabcut.pose_estimation_pytorch.models import PoseModel
from deeplabcut.pose_estimation_pytorch.modelzoo.utils import get_super_animal_snapshot_path

SUPER_ANIMAL = "superanimal_quadruped"
MODEL_NAME = "hrnet_w32"
DETECTOR = "fasterrcnn_resnet50_fpn_v2"  # nur für die Config-Erzeugung, wird nicht exportiert


def _snapshot_path() -> str:
    return str(get_super_animal_snapshot_path(dataset=SUPER_ANIMAL, model_name=MODEL_NAME))


class _HeatmapOnly(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)["bodypart"]["heatmap"]


def main(out_path: str, names_path: str | None) -> None:
    cfg = PoseConfig.build_for_superanimal_inference(
        super_animal=SUPER_ANIMAL, model_name=MODEL_NAME, detector_name=DETECTOR,
        max_individuals=1, device="cpu",
    )
    model = PoseModel.build(cfg["model"])
    snap = torch.load(_snapshot_path(), map_location="cpu", weights_only=False)
    model.load_state_dict(snap["model"] if "model" in snap else snap)
    model.eval()
    wrapper = _HeatmapOnly(model).eval()

    dummy = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        ref = wrapper(dummy).numpy()
    torch.onnx.export(
        wrapper, dummy, out_path,
        input_names=["input"], output_names=["heatmaps"],
        dynamic_axes={"input": {0: "batch"}, "heatmaps": {0: "batch"}},
        opset_version=17, dynamo=False,
    )

    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"input": dummy.numpy()})[0]
    assert out.shape == (1, 39, 64, 64), f"Unerwartete Form: {out.shape}"
    err = float(np.abs(out - ref).max())
    assert err < 1e-3, f"ONNX weicht von PyTorch ab: {err}"
    print(f"SuperAnimal ONNX OK – {out.shape}, max. Abweichung {err:.2e}")

    if names_path:
        json.dump(list(cfg["metadata"]["bodyparts"]), open(names_path, "w"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
