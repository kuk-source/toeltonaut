"""API-Snapshot gegen einen laufenden Stack – Sicherheitsnetz für Umbauten (Sprint 3, R3.4).

Nicht Teil von pytest (braucht laufende Container + echte Daten).

    # Lesende Endpunkte eines analysierten Jobs + Ablauf mit Testclip aufzeichnen
    python3 tests/e2e/api_snapshot.py snapshot OUT_DIR --job <job_id> --clip clip.mov
    # Zwei Snapshots vergleichen (Exit 1 bei Unterschieden)
    python3 tests/e2e/api_snapshot.py compare OUT_A OUT_B

Der Ablauf (Upload → Metadaten → Annotation → Neuanalyse → Löschen) legt einen eigenen
Job an und löscht ihn am Ende wieder; der vorhandene Job wird nur gelesen.
"""
import argparse
import hashlib
import io
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from pathlib import Path

BASE = "http://localhost:5173"


def call(method, path, body=None, headers=None, raw=False):
    data = None
    headers = dict(headers or {})
    if body is not None and not isinstance(body, bytes):
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    elif body is not None:
        data = body
    req = urllib.request.Request(BASE + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            content, code, ctype = r.read(), r.status, r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        content, code, ctype = e.read(), e.code, e.headers.get("Content-Type", "")
    if raw:
        return code, content, ctype
    if "json" in ctype:
        try:
            return code, json.loads(content)
        except ValueError:
            pass
    return code, {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}


def zip_summary(content):
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        return sorted((i.filename, i.file_size) for i in z.infolist())


def multipart(fields, file_field, file_path):
    boundary = uuid.uuid4().hex
    out = io.BytesIO()
    for k, v in fields.items():
        out.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    out.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; '
              f'filename="{Path(file_path).name}"\r\nContent-Type: video/quicktime\r\n\r\n'.encode())
    out.write(Path(file_path).read_bytes())
    out.write(f"\r\n--{boundary}--\r\n".encode())
    return out.getvalue(), {"Content-Type": f"multipart/form-data; boundary={boundary}"}


def scrub(obj, job):
    s = json.dumps(obj, ensure_ascii=False, sort_keys=True)
    return json.loads(s.replace(job, "<JOB>")) if job else json.loads(s)


def read_only(job):
    snap = {}
    for name, path in [
        ("status", f"/api/status/{job}"),
        ("takt_timeline", f"/api/takt-timeline/{job}"),
        ("gait_segments", f"/api/gait-segments/{job}"),
        ("toelt_score", f"/api/toelt-score/{job}"),
        ("rennpass_score", f"/api/rennpass-score/{job}"),
        ("export_jsonl", f"/api/export/{job}"),
        ("metrics_csv", f"/api/metrics/{job}"),
        ("training_export", f"/api/training/export/{job}"),
        ("frame_0", f"/api/frame/{job}/0"),
        ("frame_600", f"/api/frame/{job}/600"),
        ("frame_out_of_range", f"/api/frame/{job}/99999999"),
        ("kp_600", f"/api/keypoints/{job}/600"),
        ("kp_601_next", f"/api/keypoints/{job}/601?direction=1"),
        ("kp_601_prev", f"/api/keypoints/{job}/601?direction=-1"),
        ("kp_ms", f"/api/keypoints/{job}/0?ms=10000"),
        ("download", f"/api/download/{job}"),
        ("status_unknown", "/api/status/00000000-0000-0000-0000-000000000000"),
        ("status_invalid", "/api/status/xyz"),
        ("me_anon", "/api/auth/me"),
        ("backup_anon", "/api/admin/backup/learned"),
        ("training_jobs", "/api/training/jobs"),
        ("learning_status", "/api/learning-status"),
        ("health", "/health"),
    ]:
        snap[name] = call("GET", path)
    code, content, _ = call("GET", f"/api/export-coco/{job}", raw=True)
    snap["export_coco"] = [code, zip_summary(content) if code == 200 else content.decode()[:200]]
    code, videos = call("GET", "/api/videos")
    snap["videos_entry"] = [code, [v for v in videos if v.get("job_id") == job]]
    return scrub(snap, job)


def flow(clip):
    snap = {}
    body, headers = multipart({"horse_name": "SnapshotTest", "gait_label": "Tölt"}, "file", clip)
    code, res = call("POST", "/api/upload", body, headers)
    job = res["job_id"]
    snap["upload"] = [code, res]
    for _ in range(600):
        code, st = call("GET", f"/api/status/{job}")
        if st.get("status") not in ("queued", "processing"):
            break
        time.sleep(2)
    snap["status_done"] = [code, {k: st.get(k) for k in
                                  ("status", "progress", "horse_name", "gait_label", "output_fps")}]
    snap["patch_meta"] = call("PATCH", f"/api/job/{job}/metadata",
                              {"horse_name": "SnapshotTest 2", "camera_angle": "seitlich_links"})
    code, st = call("GET", f"/api/status/{job}")
    snap["status_after_patch"] = [code, {k: st.get(k) for k in ("horse_name", "camera_angle")}]
    code, kp = call("GET", f"/api/keypoints/{job}/40?direction=1")
    snap["kp_before"] = [code, {k: kp.get(k) for k in ("frame_nr", "is_annotated", "is_analyzable")}
                         | {"n": len(kp.get("keypoints", []))}]
    if kp.get("keypoints"):
        moved = [dict(k, x=round(k["x"] + 0.01, 4)) for k in kp["keypoints"]]
        snap["save_annotation"] = call("POST", f"/api/annotations/{job}/{kp['frame_nr']}",
                                       {"keypoints": moved})
        code, kp2 = call("GET", f"/api/keypoints/{job}/{kp['frame_nr']}")
        snap["kp_annotated"] = [code, {k: kp2.get(k) for k in ("frame_nr", "is_annotated")}]
        snap["reset_annotations"] = call("DELETE", f"/api/annotations/{job}")
    snap["reanalyse_gait_only"] = call("POST", f"/api/job/{job}/reanalyse", {"mode": "gait-only"})
    snap["toelt_score_clip"] = call("GET", f"/api/toelt-score/{job}")
    code, videos = call("GET", "/api/videos")
    snap["in_videos"] = [code, any(v.get("job_id") == job for v in videos)]
    snap["delete"] = call("DELETE", f"/api/job/{job}")
    snap["status_after_delete"] = call("GET", f"/api/status/{job}")
    return scrub(snap, job)


def compare(a, b):
    diff = 0
    for f in sorted({p.name for p in Path(a).glob("*.json")} | {p.name for p in Path(b).glob("*.json")}):
        da = json.loads((Path(a) / f).read_text()) if (Path(a) / f).exists() else {}
        db = json.loads((Path(b) / f).read_text()) if (Path(b) / f).exists() else {}
        for k in sorted(set(da) | set(db)):
            if da.get(k) != db.get(k):
                diff += 1
                print(f"✗ {f}:{k}\n   vorher: {json.dumps(da.get(k), ensure_ascii=False)[:300]}"
                      f"\n   nachher: {json.dumps(db.get(k), ensure_ascii=False)[:300]}")
    print("✓ identisch" if not diff else f"{diff} Unterschiede")
    return diff


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["snapshot", "compare"])
    ap.add_argument("a")
    ap.add_argument("b", nargs="?")
    ap.add_argument("--job")
    ap.add_argument("--clip")
    args = ap.parse_args()
    if args.cmd == "compare":
        sys.exit(1 if compare(args.a, args.b) else 0)
    out = Path(args.a)
    out.mkdir(parents=True, exist_ok=True)
    if args.job:
        (out / "read_only.json").write_text(json.dumps(read_only(args.job), ensure_ascii=False, indent=1))
    if args.clip:
        (out / "flow.json").write_text(json.dumps(flow(args.clip), ensure_ascii=False, indent=1))
    print("Snapshot →", out)
