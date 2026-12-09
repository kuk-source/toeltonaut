"""Nachvollziehbare Versionen je Analyse (Review W5).

- Pose-Modell + SHA-256 der Gewichte: beim Verarbeiten in ``videos.pose_model`` /
  ``videos.pose_model_sha256`` gespeichert (video_processor).
- Scorer-Version: Note, LAP usw. werden bei jedem Abruf mit dem *aktuellen* Code aus den
  gespeicherten Keypoints neu berechnet. ``scorer_version`` (Git-SHA des Builds, Build-Arg
  GIT_SHA → Umgebungsvariable) zeigt, mit welchem Code-Stand eine Antwort entstand.
"""
from __future__ import annotations

import os


def scorer_version() -> str:
    """Git-SHA des laufenden Builds (Env GIT_SHA), sonst "dev"."""
    return os.getenv("GIT_SHA", "").strip() or "dev"
