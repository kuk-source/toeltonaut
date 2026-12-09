"""Live-Gangart (GaitDetector) – Grundverhalten ohne Legacy-Pfade (Review W7, Dez 2026)."""
import math

from app.gait_detector import GaitDetector
from app.horse10_schema import FETLOCK_INDICES, HORSE10_KEYPOINTS
from tests.gait_synth import make_tracks

BBOX = (0, 0, 200, 300)  # x1, y1, x2, y2 — Boxhöhe 300
FI = FETLOCK_INDICES
GALOPP_RECHTS = {"HL": 0.0, "HR": 0.25, "VL": 0.28, "VR": 0.5}


def _make_keypoints(lf_y: int, rf_y: int, lh_y: int, rh_y: int, lh_x: float = 100) -> list[tuple]:
    """Horse-10-Keypoints (22) mit gesetzten Fesselgelenken; Rumpf/Gelenke darüber."""
    # Rumpf/Gelenke bei 45 % der Boxhöhe, damit der Anatomie-Prior die Hufe nicht verwirft
    kpts = [(100, 135, 1.0)] * len(HORSE10_KEYPOINTS)
    kpts[FI["l_front"]] = (100, lf_y, 0.95)
    kpts[FI["r_front"]] = (100, rf_y, 0.95)
    kpts[FI["l_hind"]] = (lh_x, lh_y, 0.95)
    kpts[FI["r_hind"]] = (100, rh_y, 0.95)
    return kpts


def _feed(det: GaitDetector, phases: dict, fps: float = 60.0, duty: float = 0.42,
          seconds: float = 6.0, **kw) -> list:
    tracks, times = make_tracks(phases, fps=fps, duty=duty, duration_ms=seconds * 1000.0, **kw)
    by_frame = {leg: {p["frame"]: p["y_norm"] for p in pts} for leg, pts in tracks.items()}
    out = []
    for f in sorted(times):
        y = {leg: int(by_frame[leg][f] * BBOX[3]) for leg in by_frame}
        det.update(_make_keypoints(y["VL"], y["VR"], y["HL"], y["HR"]), BBOX,
                   is_side_view=True, t_ms=times[f])
        out.append(det.detect())
    return out[len(out) // 2:]


def test_too_few_frames_returns_unknown():
    detector = GaitDetector()
    for _ in range(5):  # weniger als MIN_FRAMES=10
        detector.update(_make_keypoints(250, 250, 250, 250), BBOX)
    result = detector.detect()
    assert result.name == "---"
    assert result.confidence == 0.0


def test_stationary_horse_not_recognised():
    """Keine Beinbewegung → kein Schrittzyklus → „Nicht erkannt“ (kein Raten mehr per Bbox)."""
    detector = GaitDetector()
    for _ in range(30):
        detector.update(_make_keypoints(250, 251, 250, 251), BBOX)
    result = detector.detect()
    assert result.name == "Nicht erkannt"
    assert result.confidence < 0.40   # zählt in der Videoverarbeitung nicht als Gangart


def test_lateral_sequence_returns_toelt():
    """Viertakt HL → VL → HR → VR mit LAP 25 % → Tölt."""
    res = _feed(GaitDetector(fps=60.0, vid_stride=1),
                {"HL": 0.0, "VL": 0.25, "HR": 0.5, "VR": 0.75})
    assert sum(r.name == "Tölt" for r in res) / len(res) > 0.9


def test_diagonal_sync_returns_trab():
    """Diagonale Paare gleichzeitig (LAP 50 %) → Trab."""
    res = _feed(GaitDetector(fps=60.0, vid_stride=1),
                {"HL": 0.0, "VR": 0.0, "HR": 0.5, "VL": 0.5})
    assert sum(r.name == "Trab" for r in res) / len(res) > 0.9


def test_galopp_fallback():
    """Galopp-Fußfolge (nicht links/rechts-symmetrisch) → Galopp statt „Unbekannt“."""
    res = _feed(GaitDetector(fps=60.0, vid_stride=1), GALOPP_RECHTS, duty=0.3)
    assert sum(r.name == "Galopp" for r in res) / len(res) > 0.8, {r.name for r in res}


def test_irregular_pattern_is_unknown_not_guessed():
    """Physikalisch unmögliche Fußfolge (HL→VL→VR→HR) → „Unbekannt“, kein Korrelations-Raten."""
    res = _feed(GaitDetector(fps=60.0, vid_stride=1),
                {"HL": 0.0, "VL": 0.25, "VR": 0.45, "HR": 0.75})
    assert all(r.name in ("Unbekannt", "Nicht erkannt") for r in res), {r.name for r in res}


def test_speed_is_estimate_only_with_stockmass():
    """Geschwindigkeit nur mit Stockmaß; Wert = Schrittlänge / Schrittdauer."""
    phases = {"HL": 0.0, "VL": 0.25, "HR": 0.5, "VR": 0.75}
    assert all(r.speed_ms is None for r in _feed(GaitDetector(fps=60.0, vid_stride=1), phases))

    det = GaitDetector(fps=60.0, vid_stride=1, stockmass_cm=150)
    tracks, times = make_tracks(phases, fps=60.0, duration_ms=6000.0)
    by_frame = {leg: {p["frame"]: p["y_norm"] for p in pts} for leg, pts in tracks.items()}
    # Box 300 px hoch ≙ 1,5 m → 200 px/m; Pferd bewegt sich mit 3 m/s = 600 px/s
    for f in sorted(times):
        y = {leg: int(by_frame[leg][f] * BBOX[3]) for leg in by_frame}
        x = 600.0 * times[f] / 1000.0
        det.update(_make_keypoints(y["VL"], y["VR"], y["HL"], y["HR"], lh_x=x),
                   (int(x) - 100, 0, int(x) + 100, 300), is_side_view=True, t_ms=times[f])
    speed = det.detect().speed_ms
    assert speed is not None and math.isclose(speed, 3.0, rel_tol=0.1)


def test_reset_via_new_instance():
    """Zwei Instanzen teilen keinen Zustand."""
    d1 = GaitDetector()
    d2 = GaitDetector()
    for _ in range(30):
        d1.update(_make_keypoints(250, 250, 250, 250), BBOX)
    assert d2.detect().name == "---"
    assert d1.detect().name in ("Nicht erkannt", "---")
