"""Vergleicht die SuperAnimal-Backbones auf den manuell korrigierten Huf-Validierungsframes.

Nimmt die Annotationen der Huf-Validierung eines Videos (Prüfabschnitte aus
``videos.validation_segment``, Bilder aus dem angehängten Original auf dem Analyse-Raster,
z. B. 60 Hz bei Kappi), lässt jedes verfügbare Pose-Modell auf genau diesen Bildern laufen
und gibt je Modell aus:

- Huf-Pixelfehler (euklidisch, Pixel im Analysebild = max. 1920 px breit): Median/p90,
  gesamt und je Bein (VL/VR/HL/HR)
- Fehler relativ zur Hubhöhe wie in der Huf-Validierung (``hoof_validation.compare_series``):
  vertikaler Fehler in Huf-Höhen-Einheiten (relativ zur Pferde-Box, falls vorhanden) geteilt
  durch die Hubhöhe des Menschen (p90 − p10 je Bein). > 25 % → Kontakt-Erkennung vom
  Rauschen bestimmt.
- CPU-Zeit pro Frame und Wandzeit. Standard ``--threads 1``: die Inferenz läuft ganz im
  aufrufenden Thread, die CPU-Zeit (``time.thread_time``) ist dann exakt. Mit mehr Threads
  wird die Prozess-CPU-Zeit gemessen – sie enthält das Spin-Warten der ONNX-/Torch-Thread-
  Pools (bei 16 Kernen ≈ 3× die reine Rechenzeit) und taugt nur grob.

Alle Modelle bekommen dieselbe Pferde-Box (YOLO auf dem Bild, gewählt passend zur
gespeicherten Box des Frames). Zusätzlich erscheint als Referenz die Zeile „gespeichert“:
die Keypoints der Produktionsanalyse aus der DB.

Schreibt nichts: Die DB-Verbindung ist schreibgeschützt (READ ONLY).

Nutzung (im laufenden Container):
  docker compose exec backend python scripts/compare_pose_models.py <job_id>
  docker compose exec backend python scripts/compare_pose_models.py <job_id> \\
      --models hrnet_w32,rtmpose_m --max-frames 60 --json /tmp/vergleich.json
Ohne <job_id>: das zuletzt angelegte Video mit Huf-Validierung.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.hoof_validation import normalize_segments  # noqa: E402
from app.timeseries import LEGS  # noqa: E402

# Huf-Keypoints (Horse-10-Namen, wie routers.analysis._HOOF_MAP)
HOOF_MAP = {
    "Nearfrontfetlock": "VL",
    "Offfrontfetlock": "VR",
    "Nearhindfetlock": "HL",
    "Offhindfetlock": "HR",
}
# Ab diesem Anteil der Hubhöhe bestimmt das Rauschen die Kontakt-Erkennung (Huf-Validierung)
LIFT_LIMIT = 0.25
STORED = "gespeichert"
# Anzeigereihenfolge (timeseries.LEGS ist nach Fußfolge HL, VL, HR, VR sortiert)
SHOW = ("VL", "VR", "HL", "HR")


class CompareAbort(RuntimeError):
    """Vergleich nicht möglich (fehlende Validierung, Original oder Korrekturen)."""


@dataclass
class TaskFrame:
    frame_nr: int
    human: dict[str, tuple[float, float]]           # Bein → (x, y) bildnormiert
    stored: dict[str, tuple[float, float, float]] = field(default_factory=dict)  # DB: (x, y, Konf.)
    bbox_y: tuple[float, float] | None = None        # gespeicherte Box (bildnormiert)


@dataclass
class Task:
    job_id: str
    original: str
    frames: list[TaskFrame]
    total_task_frames: int
    use_box: bool


def _legs_of(kps) -> dict[str, tuple[float, float, float]]:
    out: dict[str, tuple[float, float, float]] = {}
    if not isinstance(kps, list):
        return out
    for e in kps:
        leg = HOOF_MAP.get(e.get("name", "")) if isinstance(e, dict) else None
        if leg is None or e.get("x") is None or e.get("y") is None:
            continue
        out[leg] = (float(e["x"]), float(e["y"]), float(e.get("confidence", 1.0)))
    return out


def build_task(job_id: str, video: dict, frames: list[dict]) -> Task:
    """``video``: input_path, keep_original, validation_segment. ``frames``: frame_nr, bbox_y1,
    bbox_y2, keypoints (Modell, DB), annotation (oder None) – alle Frames der Prüfabschnitte."""
    segs = normalize_segments(video.get("validation_segment"))
    if not segs:
        raise CompareAbort(f"Video {job_id} hat keine Huf-Validierung (keine Prüfabschnitte). "
                           "Zuerst in der App unter „Huf-Validierung“ Abschnitte anlegen.")
    original = video.get("input_path") or ""
    if not video.get("keep_original") or not original or not Path(original).is_file():
        raise CompareAbort(f"Video {job_id}: kein angehängtes Original – die Validierungsframes "
                           "stammen aus dem Original (Analyse-Raster). Original in der Huf-Validierung anhängen.")
    in_segs = [f for f in frames if any(s["start_frame"] <= f["frame_nr"] <= s["end_frame"] for s in segs)]
    out: list[TaskFrame] = []
    for f in in_segs:
        human = {leg: (x, y) for leg, (x, y, c) in _legs_of(f.get("annotation")).items() if c > 0}
        if not human:
            continue
        stored = _legs_of(f.get("keypoints"))
        y1, y2 = f.get("bbox_y1"), f.get("bbox_y2")
        box = (float(y1), float(y2)) if y1 is not None and y2 is not None and y2 - y1 > 1e-3 else None
        out.append(TaskFrame(f["frame_nr"], human, stored, box))
    if not out:
        raise CompareAbort(
            f"Noch keine korrigierten Huf-Frames für Video {job_id} (0 von {len(in_segs)} Frames der "
            "Prüfabschnitte annotiert). Erst in der Huf-Validierung Hufe korrigieren, dann erneut starten.")
    return Task(job_id, original, out, len(in_segs), use_box=all(f.bbox_y for f in out))


# ── Auswertung ────────────────────────────────────────────────────────────────

def hoof_y(y: float, box: tuple[float, float] | None, use_box: bool) -> float:
    """Huf-Höhe wie in der Huf-Validierung (routers.analysis._hoof_y)."""
    if use_box and box:
        return (y - box[0]) / (box[1] - box[0])
    return y


def _stats(v: Iterable[float]) -> dict:
    a = np.asarray(list(v), dtype=float)
    if not len(a):
        return {"n": 0, "median": None, "p90": None}
    return {"n": int(len(a)), "median": round(float(np.median(a)), 2),
            "p90": round(float(np.percentile(a, 90)), 2)}


def evaluate(
    task: Task,
    predictions: dict[str, dict[int, dict[str, tuple[float, float, float]]]],
    size: tuple[int, int],
    timing: dict[str, dict] | None = None,
) -> dict:
    """``predictions``: Modell → frame_nr → Bein → (x, y bildnormiert, Konfidenz).
    ``size``: (Breite, Höhe) des Analysebilds in Pixeln."""
    w, h = size
    by_nr = {f.frame_nr: f for f in task.frames}
    # Hubhöhe des Menschen je Bein (wie compare_series: p90 − p10 der korrigierten Huf-Höhen)
    lift: dict[str, float | None] = {}
    for leg in LEGS:
        ys = [hoof_y(f.human[leg][1], f.bbox_y, task.use_box) for f in task.frames if leg in f.human]
        lift[leg] = float(np.percentile(ys, 90) - np.percentile(ys, 10)) if len(ys) >= 3 else None
    result: dict = {"job_id": task.job_id, "frames": len(task.frames),
                    "task_frames": task.total_task_frames, "image_size": [w, h],
                    "use_box": task.use_box, "lift": lift, "models": {}}
    for model, preds in predictions.items():
        px_all: list[float] = []
        legs: dict[str, dict] = {}
        for leg in LEGS:
            px, dy, conf = [], [], []
            for nr, pts in preds.items():
                f = by_nr.get(nr)
                if f is None or leg not in f.human or leg not in pts:
                    continue
                (hx, hy), (mx, my, c) = f.human[leg], pts[leg]
                px.append(float(np.hypot((mx - hx) * w, (my - hy) * h)))
                dy.append(abs(hoof_y(my, f.bbox_y, task.use_box) - hoof_y(hy, f.bbox_y, task.use_box)))
                conf.append(c)
            px_all += px
            st = _stats(px)
            lf = lift[leg]
            legs[leg] = {
                "px": st,
                "of_lift_median": round(float(np.median(dy)) / lf, 3) if dy and lf else None,
                "of_lift_p90": round(float(np.percentile(dy, 90)) / lf, 3) if dy and lf else None,
                "confidence_median": round(float(np.median(conf)), 3) if conf else None,
            }
        worst = max((v["of_lift_median"] for v in legs.values() if v["of_lift_median"] is not None),
                    default=None)
        result["models"][model] = {
            "px": _stats(px_all),
            "legs": legs,
            "of_lift_worst_leg": worst,
            "above_limit": worst is not None and worst > LIFT_LIMIT,
            **(timing or {}).get(model, {}),
        }
    return result


def format_result(res: dict) -> str:
    lines = [
        f"Video {res['job_id']}: {res['frames']} korrigierte Frames "
        f"(von {res['task_frames']} in den Prüfabschnitten), Bild {res['image_size'][0]}×{res['image_size'][1]} px,"
        f" Huf-Höhe {'relativ zur Pferde-Box' if res['use_box'] else 'bildnormiert'},"
        f" ONNX-Threads {res.get('threads', '?')}"
        f"{' (CPU-Zeit exakt)' if res.get('threads') == 1 else ' (CPU-Zeit inkl. Spin-Warten)'}"
        f"{', übersprungen ' + str(res['skipped_frames']) if res.get('skipped_frames') else ''}",
        "Hubhöhe Mensch (p90−p10): " + ", ".join(
            f"{leg} {res['lift'][leg]:.3f}" if res["lift"].get(leg) else f"{leg} –" for leg in SHOW),
        "",
        f"{'Modell':34} {'px Med':>7} {'px p90':>7}  {'je Bein Median px (VL/VR/HL/HR)':>32}"
        f"  {'Fehler/Hub (VL/VR/HL/HR)':>30} {'Konf.':>6} {'CPU ms':>7} {'Wand ms':>7}",
    ]

    def f(v, nd=1):
        return "–" if v is None else f"{v:.{nd}f}"

    for name, m in res["models"].items():
        legs = m["legs"]
        per_leg = "/".join(f(legs[leg]["px"]["median"]) for leg in SHOW)
        of_lift = "/".join(f(None if legs[leg]["of_lift_median"] is None
                             else legs[leg]["of_lift_median"] * 100, 0) for leg in SHOW) + " %"
        confs = [legs[leg]["confidence_median"] for leg in LEGS if legs[leg]["confidence_median"] is not None]
        flag = "  ⚠ > 25 % der Hubhöhe" if m["above_limit"] else ""
        lines.append(
            f"{name:34} {f(m['px']['median']):>7} {f(m['px']['p90']):>7}  {per_leg:>32}  {of_lift:>30}"
            f" {f(float(np.median(confs)) if confs else None, 2):>6}"
            f" {f(m.get('cpu_ms_per_frame')):>7} {f(m.get('wall_ms_per_frame')):>7}{flag}")
    lines.append("")
    lines.append("Pixelfehler = Abstand Modell ↔ Korrektur im Analysebild; Fehler/Hub wie Huf-Validierung "
                 "(vertikal, Median je Bein ÷ Hubhöhe). „gespeichert“ = Keypoints der Produktionsanalyse.")
    return "\n".join(lines)


# ── Pferde-Box ────────────────────────────────────────────────────────────────

def pick_box(boxes: list[tuple[float, float, float, float]], tf: TaskFrame, size: tuple[int, int]):
    """Box, die am besten zur gespeicherten Box (y) und zu den gespeicherten Hufen (x) passt;
    ohne gespeicherte Angaben die größte."""
    if not boxes:
        return None
    w, h = size

    def cost(b):
        x1, y1, x2, y2 = b
        c = 0.0
        if tf.bbox_y:
            c += abs(y1 / h - tf.bbox_y[0]) + abs(y2 / h - tf.bbox_y[1])
        if tf.stored:
            cx = np.mean([p[0] for p in tf.stored.values()])
            c += abs((x1 + x2) / 2 / w - cx)
        if not tf.bbox_y and not tf.stored:
            c -= (x2 - x1) * (y2 - y1) / (w * h)
        return c

    return min(boxes, key=cost)


# ── Lauf ──────────────────────────────────────────────────────────────────────

def available_models(selection: str | None, model_dir: str | None):
    from app.pose_factory import resolve_pose_model
    from app.superanimal_estimator import POSE_MODELS

    names = [s.strip() for s in selection.split(",")] if selection else list(POSE_MODELS)
    out, missing = [], []
    for n in names:
        spec, path = resolve_pose_model(n, model_dir=model_dir)
        (out if path.exists() else missing).append((spec, path))
    return out, missing


def run(
    task: Task,
    estimators: dict[str, object],
    read_image: Callable[[str, int], np.ndarray | None],
    detect: Callable[[np.ndarray], list[tuple[float, float, float, float]]],
    cpu_clock: Callable[[], float] = time.process_time,
) -> dict:
    """Alle Modelle auf allen Task-Frames; gleiche Box je Frame für alle Modelle."""
    preds: dict[str, dict[int, dict]] = {name: {} for name in estimators}
    timing = {name: {"cpu_s": 0.0, "wall_s": 0.0, "n": 0} for name in estimators}
    preds[STORED] = {f.frame_nr: dict(f.stored) for f in task.frames if f.stored}
    size = None
    skipped = 0
    for tf in task.frames:
        img = read_image(task.original, tf.frame_nr)
        if img is None:
            skipped += 1
            continue
        size = (img.shape[1], img.shape[0])
        box = pick_box(detect(img), tf, size)
        if box is None:
            skipped += 1
            continue
        box = tuple(int(round(v)) for v in box)
        for name, est in estimators.items():
            names = est.keypoint_names()
            c0, w0 = cpu_clock(), time.perf_counter()
            kps = est.estimate(img, box)
            timing[name]["cpu_s"] += cpu_clock() - c0
            timing[name]["wall_s"] += time.perf_counter() - w0
            timing[name]["n"] += 1
            preds[name][tf.frame_nr] = {
                HOOF_MAP[n]: (x / size[0], y / size[1], c)
                for n, (x, y, c) in zip(names, kps) if n in HOOF_MAP
            }
    if size is None:
        raise CompareAbort("Kein Bild aus dem Original lesbar bzw. kein Pferd erkannt.")
    tm = {name: {"cpu_ms_per_frame": round(1000 * t["cpu_s"] / t["n"], 1) if t["n"] else None,
                 "wall_ms_per_frame": round(1000 * t["wall_s"] / t["n"], 1) if t["n"] else None}
          for name, t in timing.items()}
    res = evaluate(task, preds, size, tm)
    res["skipped_frames"] = skipped
    return res


def load_task(db_url: str, job_id: str | None) -> Task:
    import psycopg

    url = db_url.replace("postgresql+psycopg://", "postgresql://")
    with psycopg.connect(url) as conn:
        conn.read_only = True   # schreibgeschützt: der Vergleich ändert nichts
        cur = conn.cursor()
        if job_id is None:
            cur.execute("SELECT job_id FROM videos WHERE validation_segment IS NOT NULL "
                        "ORDER BY created_at DESC LIMIT 1")
            row = cur.fetchone()
            if not row:
                raise CompareAbort("Kein Video mit Huf-Validierung gefunden.")
            job_id = row[0]
        cur.execute("SELECT input_path, keep_original, validation_segment FROM videos WHERE job_id = %s",
                    (job_id,))
        row = cur.fetchone()
        if not row:
            raise CompareAbort(f"Video {job_id} nicht gefunden.")
        video = {"input_path": row[0], "keep_original": row[1], "validation_segment": row[2]}
        cur.execute(
            """SELECT f.frame_nr, f.bbox_y1, f.bbox_y2,
                      (SELECT k.data FROM keypoints k WHERE k.frame_id = f.id ORDER BY k.id DESC LIMIT 1),
                      (SELECT a.keypoints FROM annotations a WHERE a.frame_id = f.id ORDER BY a.id DESC LIMIT 1)
               FROM frames f WHERE f.video_id = %s ORDER BY f.frame_nr""", (job_id,))
        frames = [{"frame_nr": r[0], "bbox_y1": r[1], "bbox_y2": r[2], "keypoints": r[3],
                   "annotation": r[4]} for r in cur.fetchall()]
        conn.rollback()
    return build_task(job_id, video, frames)


def _yolo_detector():
    from ultralytics import YOLO

    from app.config import YOLO_CONF, YOLO_IMGSZ, YOLO_MODEL

    model = YOLO(YOLO_MODEL)

    def detect(img):
        r = model.predict(img, classes=[17], conf=YOLO_CONF, imgsz=YOLO_IMGSZ, device="cpu", verbose=False)[0]
        if r.boxes is None or not len(r.boxes):
            return []
        return [tuple(float(v) for v in b) for b in r.boxes.xyxy.tolist()]

    return detect


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("job_id", nargs="?", help="Video (job_id); ohne: neuestes mit Huf-Validierung")
    ap.add_argument("--models", help="Kommagetrennt (Namen wie POSE_MODEL); Standard: alle verfügbaren")
    ap.add_argument("--model-dir", default=None, help="Ordner der .onnx-Dateien [ai.pose_model_dir]")
    ap.add_argument("--max-frames", type=int, default=0, help="Höchstens so viele korrigierte Frames")
    ap.add_argument("--threads", type=int, default=1,
                    help="ONNX-Threads je Modell [1 = exakte CPU-Zeit; 0 = ONNX-Standard, schneller]")
    ap.add_argument("--json", help="Ergebnis zusätzlich als JSON in diese Datei")
    ap.add_argument("--db-url", default=os.getenv("DATABASE_URL", ""))
    args = ap.parse_args(argv)

    try:
        task = load_task(args.db_url, args.job_id)
        if args.max_frames and len(task.frames) > args.max_frames:
            step = len(task.frames) / args.max_frames
            task.frames = [task.frames[int(i * step)] for i in range(args.max_frames)]
        models, missing = available_models(args.models, args.model_dir)
        for spec, path in missing:
            print(f"Hinweis: {spec.name} nicht vorhanden ({path}) – übersprungen.", file=sys.stderr)
        if not models:
            raise CompareAbort("Keines der gewählten Pose-Modelle ist vorhanden.")
        from app.original_video import read_frame
        from app.superanimal_estimator import SuperAnimalPoseEstimator

        estimators = {spec.name: SuperAnimalPoseEstimator(path, num_threads=args.threads, spec=spec)
                      for spec, path in models}
        clock = time.thread_time if args.threads == 1 else time.process_time
        res = run(task, estimators, read_frame, _yolo_detector(), clock)
        res["threads"] = args.threads
    except CompareAbort as exc:
        print(f"Abbruch: {exc}", file=sys.stderr)
        return 2
    print(format_result(res))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
