"""Lädt KI-Konfiguration aus backend/config.yaml.

Zirkuläre Imports vermeiden: Diese Datei darf NICHT config.py importieren.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml  # PyYAML

_CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"

# Name des Standard-Pose-Modells (= videos.pose_model); Auswahl siehe pose_factory
DEFAULT_POSE_MODEL = "superanimal_quadruped_hrnet_w32"
DEFAULT_POSE_MODEL_DIR = "/app/models"


def load_ai_config() -> dict:
    if _CONFIG_PATH.exists():
        with open(_CONFIG_PATH) as f:
            return yaml.safe_load(f) or {}
    return {}


class AIConfig:
    def __init__(self) -> None:
        cfg = load_ai_config()
        ai = cfg.get("ai", {})
        self.model_path: str = ai.get("model_path", "yolov8n.pt")
        # Pose-Modell: SuperAnimal-Quadruped-Backbone (Name oder .onnx-Pfad), Env POSE_MODEL
        # hat Vorrang. Kein Fallback auf ein anderes Modell (siehe pose_factory).
        self.pose_model: str = (os.getenv("POSE_MODEL", "").strip()
                                or ai.get("pose_model") or DEFAULT_POSE_MODEL)
        self.pose_model_dir: str = (os.getenv("POSE_MODEL_DIR", "").strip()
                                    or ai.get("pose_model_dir") or DEFAULT_POSE_MODEL_DIR)
        self.yolo_conf: float = ai.get("yolo_conf", 0.3)
        self.yolo_imgsz: int = ai.get("yolo_imgsz", 640)
        # "auto" (Standard) = Analyse-Stride pro Video aus analysis_target_hz; Zahl = fest.
        _vs = ai.get("vid_stride", "auto")
        self.vid_stride: int | None = None if str(_vs).lower() == "auto" else int(_vs)
        self.analysis_target_hz: float = float(ai.get("analysis_target_hz", 50))
        self.output_target_fps: float = float(ai.get("output_target_fps", 30))
        self.max_output_width: int = ai.get("max_output_width", 1920)
        upload = cfg.get("upload", {})
        self.upload_ttl_hours: int = int(upload.get("ttl_hours", 0))


_ai_config: AIConfig | None = None


def get_ai_config() -> AIConfig:
    global _ai_config
    if _ai_config is None:
        _ai_config = AIConfig()
    return _ai_config
