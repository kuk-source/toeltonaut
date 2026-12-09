"""Synthetische Huf-Trajektorien für Golden-Tests der Gangart-Scorer.

Jedes Bein: Standphase (y = Bodenlinie) für DF·T, danach Schwungbogen (Sinus).
Foot-On von Bein `leg` in Zyklus k liegt bei t = (k + phase[leg]) · T.
"""
import numpy as np

GROUND = 0.85
LIFT = 0.08

TOELT = {"HL": 0.0, "VL": 0.25, "HR": 0.5, "VR": 0.75}
TRAB = {"HL": 0.0, "VR": 0.0, "HR": 0.5, "VL": 0.5}
PASS = {"HL": 0.0, "VL": 0.0, "HR": 0.5, "VR": 0.5}


def make_tracks(
    phases: dict[str, float],
    *,
    duty: float = 0.42,
    stride_ms: float = 500.0,
    duration_ms: float = 6000.0,
    fps: float = 60.0,
    vid_stride: int = 1,
    noise: float = 0.0,
    gap_frames: range | None = None,
    leg_offset_ms: dict[str, float] | None = None,
    seed: int = 0,
) -> tuple[dict[str, list[dict]], dict[int, float]]:
    """Liefert (tracks, frame_times) wie aus der DB: Original-frame_nr im Raster vid_stride."""
    rng = np.random.default_rng(seed)
    leg_offset_ms = leg_offset_ms or {}
    n_frames = int(duration_ms / 1000.0 * fps)
    frames = list(range(0, n_frames, vid_stride))
    frame_times = {f: f * 1000.0 / fps for f in frames}
    tracks: dict[str, list[dict]] = {leg: [] for leg in phases}
    for f in frames:
        if gap_frames is not None and f in gap_frames:
            continue
        t = frame_times[f]
        for leg, ph in phases.items():
            u = ((t - leg_offset_ms.get(leg, 0.0)) / stride_ms - ph) % 1.0
            if u < duty:
                y = GROUND
            else:
                y = GROUND - LIFT * np.sin(np.pi * (u - duty) / (1.0 - duty))
            if noise:
                y += rng.normal(0.0, noise)
            tracks[leg].append({"frame": f, "y_norm": float(y)})
    return tracks, frame_times


def make_tracks_var(
    phase_fn,
    *,
    stride_fn=lambda t: 500.0,
    duty: float | dict[str, float] = 0.42,
    duration_ms: float = 8000.0,
    fps: float = 60.0,
) -> tuple[dict[str, list[dict]], dict[int, float]]:
    """Wie make_tracks, aber Fußfolge und Schrittdauer dürfen sich über die Zeit ändern.

    phase_fn(t_ms)  → {leg: phase}  (z. B. erst TOELT, dann TRAB)
    stride_fn(t_ms) → Schrittdauer in ms (Tempo-Verlauf)
    duty            → einheitlich oder je Bein (Standphase Hinterhand vs. Vorhand)
    Die Zyklus-Phase wird über 1/stride integriert, damit Tempowechsel stetig bleiben.
    """
    n_frames = int(duration_ms / 1000.0 * fps)
    dt = 1000.0 / fps
    frame_times = {f: f * dt for f in range(n_frames)}
    tracks: dict[str, list[dict]] = {}
    cycle = 0.0
    for f in range(n_frames):
        t = frame_times[f]
        phases = phase_fn(t)
        for leg, ph in phases.items():
            d = duty[leg] if isinstance(duty, dict) else duty
            u = (cycle - ph) % 1.0
            y = GROUND if u < d else GROUND - LIFT * np.sin(np.pi * (u - d) / (1.0 - d))
            tracks.setdefault(leg, []).append({"frame": f, "y_norm": float(y)})
        cycle += dt / stride_fn(t)
    return tracks, frame_times
