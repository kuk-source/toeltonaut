"""Fine-Tuning Horse-10 HRNet-W32 mit Occlusion-Augmentation für Reiter-Robustheit.

Keine neuen Annotationen nötig. Augmentation simuliert Reiter-Okklusion
durch zufällige Rechteck-Masken über die Sattel-Zone (obere Mitte der Bbox).

Aufruf (im Docker-Container):
    python /app/models/finetune_rider_occlusion.py

Ergebnis: /app/models/horse10_hrnet_w32_rider.pth (Fine-tuned Checkpoint)
Danach ONNX-Export: python /app/models/export_onnx_rider.py (CONFIG anpassen)

Voraussetzungen:
  - /app/models/hrnet_w32_horse10_256x256_split1.pth  (Basis-Checkpoint)
  - Horse-10 Dataset unter /app/data/horse10/ oder automatischer Download
  - pip install mmpose mmengine mmcv-lite torch torchvision

Trainings-Strategie:
  - frozen_stages=3 im HRNet-Backbone (nur letzter Stage + Head werden trainiert)
  - 50 Epochs, lr=1e-4, Adam
  - SaddleZoneOcclusion mit p=0.5 nach TopdownAffine in der Pipeline
"""

import json
import os
import random
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

# ── Pfade ─────────────────────────────────────────────────────────────────────
MODEL_DIR = Path("/app/models")
DATA_DIR = Path("/app/data/horse10")
BASE_CHECKPOINT = MODEL_DIR / "hrnet_w32_horse10_256x256_split1.pth"
OUTPUT_CHECKPOINT = MODEL_DIR / "horse10_hrnet_w32_rider.pth"
CONFIG_PATH = MODEL_DIR / "horse10_hrnet_w32_1x.py"

# Horse-10 Split-1 Annotations (Oxford VGG, CC BY 4.0)
HORSE10_ANN_URL = (
    "https://thor.robots.ox.ac.uk/horse10/horse10.zip"
)
HORSE10_ANN_FALLBACK = (
    "https://www.robots.ox.ac.uk/~vgg/data/horse10/horse10.zip"
)

# Training-Hyperparameter
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4
BATCH_SIZE = 16
INPUT_SIZE = (256, 256)
NUM_KEYPOINTS = 22
DEVICE = "cpu"  # GTX 1070 sm_61 inkompatibel mit PyTorch 2.1+


# ── SaddleZoneOcclusion ────────────────────────────────────────────────────────

class SaddleZoneOcclusion:
    """Simuliert Reiter-Okklusion durch zufällige Rechteck-Maske über der Sattel-Zone.

    Wird nach TopdownAffine auf das bereits crop-/skalierte Bild (H, W, 3)
    angewendet. Kein mmpose-Registry nötig — direkte Anwendung auf np.ndarray.

    Args:
        prob: Wahrscheinlichkeit, dass die Okklusion angewendet wird (default 0.5).
        width_range: (min, max) Breite der Maske als Anteil der Bildbreite.
        height_range: (min, max) Höhe der Maske als Anteil der Bildhöhe.
    """

    def __init__(
        self,
        prob: float = 0.5,
        width_range: tuple = (0.20, 0.40),
        height_range: tuple = (0.15, 0.30),
    ):
        self.prob = prob
        self.width_range = width_range
        self.height_range = height_range

    def __call__(self, results: dict) -> dict:
        if random.random() > self.prob:
            return results
        img = results["img"]  # (H, W, 3) nach TopdownAffine
        H, W = img.shape[:2]
        # Sattel-Zone: obere Mitte des Crop-Bildes
        occ_w = int(random.uniform(*self.width_range) * W)
        occ_h = int(random.uniform(*self.height_range) * H)
        x_start = (W - occ_w) // 2 + random.randint(-W // 8, W // 8)
        y_start = int(random.uniform(0.10, 0.35) * H)
        x_start = max(0, min(x_start, W - occ_w))
        y_start = max(0, min(y_start, H - occ_h))
        fill = random.choice([0, 127])
        img[y_start : y_start + occ_h, x_start : x_start + occ_w] = fill
        results["img"] = img
        return results


# ── Horse-10 Dataset ───────────────────────────────────────────────────────────

def _download_horse10(data_dir: Path) -> None:
    """Lädt Horse-10 herunter falls nicht vorhanden."""
    ann_file = data_dir / "annotations" / "horse10-split1_annotations.json"
    if ann_file.exists():
        print(f"Horse-10 Annotationen bereits vorhanden: {ann_file}")
        return
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "horse10.zip"
    if not zip_path.exists():
        print("Lade Horse-10 Dataset herunter...")
        for url in (HORSE10_ANN_URL, HORSE10_ANN_FALLBACK):
            try:
                urllib.request.urlretrieve(url, zip_path)
                print(f"Download von {url} erfolgreich.")
                break
            except Exception as exc:
                print(f"Download von {url} fehlgeschlagen: {exc}")
        else:
            raise RuntimeError(
                "Horse-10 konnte nicht heruntergeladen werden. "
                "Bitte manuell unter /app/data/horse10/ ablegen."
            )
    print("Entpacke Horse-10...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)
    print("Horse-10 entpackt.")


def _load_annotations(data_dir: Path) -> list:
    """Lädt COCO-Format-Annotationen für Split 1.

    Sucht in üblichen Unterverzeichnissen nach der JSON-Datei.
    """
    candidates = [
        data_dir / "annotations" / "horse10-split1_annotations.json",
        data_dir / "horse10" / "annotations" / "horse10-split1_annotations.json",
        data_dir / "horse10-split1_annotations.json",
    ]
    # Auch rekursiv suchen
    found = list(data_dir.rglob("*split1*annotations*.json"))
    candidates.extend(found)

    for path in candidates:
        if path.exists():
            print(f"Lade Annotationen: {path}")
            with open(path) as f:
                coco = json.load(f)
            # COCO-Format: images, annotations, categories
            img_id_to_info = {img["id"]: img for img in coco.get("images", [])}
            samples = []
            for ann in coco.get("annotations", []):
                img_info = img_id_to_info.get(ann["image_id"])
                if img_info is None:
                    continue
                kps = ann.get("keypoints", [])
                if len(kps) < NUM_KEYPOINTS * 3:
                    continue
                bbox = ann.get("bbox", [0, 0, 1, 1])  # [x, y, w, h]
                samples.append(
                    {
                        "file_name": img_info["file_name"],
                        "keypoints": kps,  # [x, y, v, x, y, v, ...]
                        "bbox": bbox,
                    }
                )
            print(f"  {len(samples)} annotierte Instanzen geladen.")
            return samples
    raise FileNotFoundError(
        f"Horse-10 Split-1 Annotationsdatei nicht gefunden. "
        f"Versucht: {[str(c) for c in candidates[:3]]}"
    )


class Horse10OcclusionDataset(Dataset):
    """Horse-10 Dataset mit SaddleZoneOcclusion-Augmentation.

    Wendet Topdown-Affine-Crop + optional SaddleZoneOcclusion an.
    Gibt normalisiertes Tensor-Bild + Heatmap-Targets zurück.
    """

    def __init__(
        self,
        samples: list,
        data_dir: Path,
        input_size: tuple = (256, 256),
        heatmap_size: tuple = (64, 64),
        sigma: float = 2.0,
        occlusion_transform: "SaddleZoneOcclusion | None" = None,
        mean: tuple = (123.675, 116.28, 103.53),
        std: tuple = (58.395, 57.12, 57.375),
    ):
        self.samples = samples
        self.data_dir = data_dir
        self.input_size = input_size  # (W, H)
        self.heatmap_size = heatmap_size  # (W, H)
        self.sigma = sigma
        self.occlusion = occlusion_transform
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple:
        import cv2  # lazy import

        sample = self.samples[idx]

        # Bild laden
        img_path = self._find_image(sample["file_name"])
        img = cv2.imread(str(img_path))
        if img is None:
            # Fallback: leeres Bild (sollte nicht vorkommen)
            img = np.zeros((*self.input_size[::-1], 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Bbox-basierter Crop (Topdown-Affine)
        x, y, w, h = sample["bbox"]
        # Quadratisches Padding mit 1.25× Faktor (wie MMPose Standard)
        cx, cy = x + w / 2, y + h / 2
        side = max(w, h) * 1.25
        x1 = int(max(0, cx - side / 2))
        y1 = int(max(0, cy - side / 2))
        x2 = int(min(img.shape[1], cx + side / 2))
        y2 = int(min(img.shape[0], cy + side / 2))
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            crop = img
            x1, y1 = 0, 0
            x2, y2 = img.shape[1], img.shape[0]
        crop_h, crop_w = crop.shape[:2]
        crop_resized = cv2.resize(crop, self.input_size, interpolation=cv2.INTER_LINEAR)

        # SaddleZoneOcclusion anwenden
        results = {"img": crop_resized.copy()}
        if self.occlusion is not None:
            results = self.occlusion(results)
        img_aug = results["img"]

        # Normalisieren + zu Tensor
        img_norm = (img_aug.astype(np.float32) - self.mean) / self.std
        img_tensor = torch.from_numpy(img_norm.transpose(2, 0, 1))  # (3, H, W)

        # Keypoints in Crop-Koordinaten transformieren
        kps_raw = sample["keypoints"]  # [x0, y0, v0, x1, y1, v1, ...]
        kps = np.array(kps_raw, dtype=np.float32).reshape(-1, 3)
        # Verschiebung und Skalierung in Heatmap-Koordinaten
        scale_x = self.heatmap_size[0] / (x2 - x1)
        scale_y = self.heatmap_size[1] / (y2 - y1)
        kps_hm = kps.copy()
        kps_hm[:, 0] = (kps[:, 0] - x1) * scale_x
        kps_hm[:, 1] = (kps[:, 1] - y1) * scale_y

        # Gaussian-Heatmaps generieren
        heatmaps, weights = _generate_heatmaps(
            kps_hm, self.heatmap_size, self.sigma
        )

        return (
            img_tensor,
            torch.from_numpy(heatmaps),
            torch.from_numpy(weights),
        )

    def _find_image(self, file_name: str) -> Path:
        """Sucht das Bild in üblichen Unterverzeichnissen."""
        candidates = [
            self.data_dir / file_name,
            self.data_dir / "images" / file_name,
            self.data_dir / "horse10" / "images" / file_name,
            self.data_dir / Path(file_name).name,
        ]
        for p in candidates:
            if p.exists():
                return p
        # Rekursive Suche als letzter Ausweg
        found = list(self.data_dir.rglob(Path(file_name).name))
        if found:
            return found[0]
        return Path(file_name)  # wird zu OpenCV-Fehler führen, aber graceful


def _generate_heatmaps(
    keypoints: np.ndarray,
    heatmap_size: tuple,
    sigma: float,
) -> tuple:
    """Erzeugt Gaussian-Heatmaps für alle Keypoints.

    Args:
        keypoints: (N, 3) Array mit [x, y, visibility] in Heatmap-Koordinaten.
        heatmap_size: (W, H) der Ausgabe-Heatmaps.
        sigma: Gaussian-Sigma in Pixel.

    Returns:
        heatmaps: (N, H, W) float32 Array.
        weights: (N,) float32 Gewichtsvektor (1 wenn sichtbar, 0 sonst).
    """
    W, H = heatmap_size
    N = len(keypoints)
    heatmaps = np.zeros((N, H, W), dtype=np.float32)
    weights = np.zeros(N, dtype=np.float32)

    size = int(6 * sigma + 1)
    if size % 2 == 0:
        size += 1
    x0 = size // 2

    # Gaussian-Kernel
    x_range = np.arange(0, size, dtype=np.float32) - x0
    gaussian_1d = np.exp(-(x_range ** 2) / (2 * sigma ** 2))
    gaussian = np.outer(gaussian_1d, gaussian_1d)

    for i, (kp_x, kp_y, vis) in enumerate(keypoints):
        if vis < 1:  # nicht sichtbar oder nicht annotiert
            continue
        weights[i] = 1.0

        mu_x = int(round(kp_x))
        mu_y = int(round(kp_y))

        # Grenzen des Gaussian-Patches im Heatmap-Koordinatensystem
        ul = (mu_x - x0, mu_y - x0)
        br = (mu_x + x0 + 1, mu_y + x0 + 1)

        # Clip auf Heatmap-Grenzen
        g_x_start = max(0, -ul[0])
        g_x_end = min(size, size - (br[0] - W))
        g_y_start = max(0, -ul[1])
        g_y_end = min(size, size - (br[1] - H))

        img_x_start = max(0, ul[0])
        img_x_end = min(W, br[0])
        img_y_start = max(0, ul[1])
        img_y_end = min(H, br[1])

        if (
            g_x_end <= g_x_start
            or g_y_end <= g_y_start
            or img_x_end <= img_x_start
            or img_y_end <= img_y_start
        ):
            continue

        heatmaps[i, img_y_start:img_y_end, img_x_start:img_x_end] = gaussian[
            g_y_start:g_y_end, g_x_start:g_x_end
        ]

    return heatmaps, weights


# ── Modell-Setup: Backbone einfrieren ─────────────────────────────────────────

def _freeze_backbone_stages(model: nn.Module, frozen_stages: int = 3) -> None:
    """Friert die ersten `frozen_stages` Stages des HRNet-Backbones ein.

    MMPose HRNet hat 4 Stages (stage1–stage4). frozen_stages=3 friert
    stage1–stage3 ein und lässt nur stage4 + Head trainierbar.
    """
    backbone = model.backbone
    # Alle Parameter einfrieren
    for param in backbone.parameters():
        param.requires_grad = False

    # Letzten Stage wieder aktivieren (0-indiziert: stage4 = Index 3)
    stage_attr_names = [f"stage{i}" for i in range(1, frozen_stages + 2)]
    # frozen_stages=3 → stage1, stage2, stage3 frozen; stage4 trainierbar
    trainable_stage = f"stage{frozen_stages + 1}"

    if hasattr(backbone, trainable_stage):
        for param in getattr(backbone, trainable_stage).parameters():
            param.requires_grad = True
        trainable_params = sum(
            p.numel()
            for p in getattr(backbone, trainable_stage).parameters()
            if p.requires_grad
        )
        print(f"Backbone: {trainable_stage} trainierbar ({trainable_params:,} Parameter)")
    else:
        # Fallback: letzten Block aktivieren
        children = list(backbone.named_children())
        if children:
            last_name, last_module = children[-1]
            for param in last_module.parameters():
                param.requires_grad = True
            print(f"Backbone: letzter Block '{last_name}' trainierbar (Fallback)")

    # Head immer trainierbar
    for param in model.head.parameters():
        param.requires_grad = True

    trainable_total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"Trainierbare Parameter: {trainable_total:,} / {total:,} "
        f"({100 * trainable_total / total:.1f}%)"
    )


# ── Training-Loop ──────────────────────────────────────────────────────────────

def _mse_loss_with_weights(
    pred: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Gewichteter MSE-Loss analog zu MMPose KeypointMSELoss."""
    # pred, target: (B, N, H, W); weights: (B, N)
    B, N, H, W = pred.shape
    w = weights.view(B, N, 1, 1).expand_as(pred)
    loss = ((pred - target) ** 2 * w).mean()
    return loss


def train(
    model: nn.Module,
    dataloader: DataLoader,
    num_epochs: int = NUM_EPOCHS,
    lr: float = LEARNING_RATE,
    device: str = DEVICE,
    output_path: Path = OUTPUT_CHECKPOINT,
) -> None:
    """Führt den Fine-Tuning-Loop aus."""
    model = model.to(device)
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    best_loss = float("inf")
    model.train()

    for epoch in range(1, num_epochs + 1):
        epoch_loss = 0.0
        num_batches = 0

        for imgs, heatmaps, weights in dataloader:
            imgs = imgs.to(device)
            heatmaps = heatmaps.to(device)
            weights = weights.to(device)

            optimizer.zero_grad()

            # Forward pass direkt auf backbone + head
            features = model.backbone(imgs)
            pred_heatmaps = model.head(features)

            loss = _mse_loss_with_weights(pred_heatmaps, heatmaps, weights)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(num_batches, 1)

        print(
            f"Epoch {epoch:3d}/{num_epochs} | Loss: {avg_loss:.6f} "
            f"| LR: {scheduler.get_last_lr()[0]:.2e}"
        )

        # Besten Checkpoint speichern
        if avg_loss < best_loss:
            best_loss = avg_loss
            _save_checkpoint(model, optimizer, epoch, avg_loss, output_path)
            print(f"  ✓ Checkpoint gespeichert (loss={best_loss:.6f})")

    print(f"\nFine-Tuning abgeschlossen. Bester Loss: {best_loss:.6f}")
    print(f"Checkpoint: {output_path}")


def _save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    loss: float,
    path: Path,
) -> None:
    """Speichert Modell-Checkpoint im MMPose-kompatiblen Format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # MMPose erwartet 'state_dict' unter 'state_dict' (nicht 'model_state_dict')
    torch.save(
        {
            "state_dict": model.state_dict(),
            "epoch": epoch,
            "loss": loss,
            "meta": {
                "description": (
                    "Horse-10 HRNet-W32 fine-tuned mit SaddleZoneOcclusion. "
                    "Trainiert für Reiter-Robustheit (v0.3)."
                ),
                "num_keypoints": NUM_KEYPOINTS,
                "input_size": INPUT_SIZE,
            },
        },
        path,
    )


# ── Hauptprogramm ──────────────────────────────────────────────────────────────

def main() -> None:
    from mmpose.apis import init_model

    print("=" * 60)
    print("Töltonaut – Fine-Tuning HRNet-W32 mit SaddleZoneOcclusion")
    print("=" * 60)

    # 1. Basis-Modell laden
    print(f"\n[1/4] Lade Basis-Checkpoint: {BASE_CHECKPOINT}")
    if not BASE_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Basis-Checkpoint nicht gefunden: {BASE_CHECKPOINT}\n"
            "Bitte zuerst den normalen Docker-Build ausführen."
        )
    model = init_model(str(CONFIG_PATH), str(BASE_CHECKPOINT), device=DEVICE)
    model.train()

    # 2. Backbone einfrieren (frozen_stages=3)
    print("\n[2/4] Friere Backbone-Stages 1–3 ein...")
    _freeze_backbone_stages(model, frozen_stages=3)

    # 3. Horse-10 Dataset laden
    print(f"\n[3/4] Lade Horse-10 Dataset aus: {DATA_DIR}")
    _download_horse10(DATA_DIR)
    samples = _load_annotations(DATA_DIR)

    occlusion = SaddleZoneOcclusion(
        prob=0.5,
        width_range=(0.20, 0.40),
        height_range=(0.15, 0.30),
    )
    dataset = Horse10OcclusionDataset(
        samples=samples,
        data_dir=DATA_DIR,
        input_size=INPUT_SIZE,
        heatmap_size=(64, 64),
        sigma=2.0,
        occlusion_transform=occlusion,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=False,  # CPU-only
        drop_last=True,
    )
    print(f"  Dataset: {len(dataset)} Instanzen | Batch-Size: {BATCH_SIZE}")

    # 4. Fine-Tuning
    print(f"\n[4/4] Starte Fine-Tuning ({NUM_EPOCHS} Epochs, lr={LEARNING_RATE})...")
    train(
        model=model,
        dataloader=dataloader,
        num_epochs=NUM_EPOCHS,
        lr=LEARNING_RATE,
        device=DEVICE,
        output_path=OUTPUT_CHECKPOINT,
    )

    print("\nFertig! Nächster Schritt:")
    print("  python /app/models/export_onnx_rider.py")


if __name__ == "__main__":
    main()
