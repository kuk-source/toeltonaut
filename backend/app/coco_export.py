import io
import json
import zipfile




_COCO_KEYPOINT_NAMES = [
    "Nose", "Eye",
    "Nearknee", "Nearfrontfetlock", "Nearfrontfoot",
    "Offknee", "Offfrontfetlock", "Offfrontfoot",
    "Shoulder", "Midshoulder", "Elbow", "Girth", "Wither",
    "Nearhindhock", "Nearhindfetlock", "Nearhindfoot",
    "Hip", "Stifle",
    "Offhindhock", "Offhindfetlock", "Offhindfoot",
    "Ischium",
]


# Horse-10 COCO skeleton: 0-based index pairs
_HORSE10_SKELETON: list[list[int]] = [
    [0, 1],   # Nose → Eye
    [0, 8],   # Nose → Shoulder
    [8, 9],   # Shoulder → Midshoulder
    [9, 10],  # Midshoulder → Elbow
    [8, 12],  # Shoulder → Wither
    [12, 11], # Wither → Girth
    [12, 16], # Wither → Hip
    [16, 21], # Hip → Ischium
    [16, 17], # Hip → Stifle
    [17, 13], # Stifle → Nearhindhock
    [13, 14], # Nearhindhock → Nearhindfetlock
    [14, 15], # Nearhindfetlock → Nearhindfoot
    [17, 18], # Stifle → Offhindhock
    [18, 19], # Offhindhock → Offhindfetlock
    [19, 20], # Offhindfetlock → Offhindfoot
    [10, 2],  # Elbow → Nearknee
    [2, 3],   # Nearknee → Nearfrontfetlock
    [3, 4],   # Nearfrontfetlock → Nearfrontfoot
    [10, 5],  # Elbow → Offknee
    [5, 6],   # Offknee → Offfrontfetlock
    [6, 7],   # Offfrontfetlock → Offfrontfoot
]


def _build_coco_zip(
    job_id: str,
    output_path: str,
    frames: list[dict],        # [{"id": int, "frame_nr": int, "timestamp_ms": float|None}]
    ann_by_frame: dict,        # {frame_id: [kp_entries]}
    kp_by_frame: dict,         # {frame_id: [kp_entries]}
) -> bytes:
    """CPU-bound: builds in-memory ZIP with coco.json + images/. Returns raw bytes."""
    import cv2  # type: ignore
    import numpy  # type: ignore

    cap = cv2.VideoCapture(output_path)
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    fps_cap = cap.get(cv2.CAP_PROP_FPS) or 25.0

    coco_images = []
    coco_annotations = []
    ann_id = 1
    image_jpegs: dict[str, bytes] = {}

    for f in frames:
        frame_id = f["id"]
        frame_nr = f["frame_nr"]
        ts_ms = f["timestamp_ms"]

        kp_list = ann_by_frame.get(frame_id) or kp_by_frame.get(frame_id, [])
        if not kp_list:
            continue

        img_filename = f"images/frame_{frame_nr:06d}.jpg"

        seek_ms = ts_ms if ts_ms is not None else frame_nr * 1000.0 / fps_cap
        cap.set(cv2.CAP_PROP_POS_MSEC, seek_ms)
        ret, frame_img = cap.read()
        if ret and frame_img is not None:
            ok, buf = cv2.imencode(".jpg", frame_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                image_jpegs[img_filename] = buf.tobytes()
        else:
            blank = numpy.zeros((vid_h, vid_w, 3), dtype=numpy.uint8)
            _, buf = cv2.imencode(".jpg", blank, [cv2.IMWRITE_JPEG_QUALITY, 90])
            image_jpegs[img_filename] = buf.tobytes()

        coco_images.append({"id": frame_nr, "file_name": img_filename, "width": vid_w, "height": vid_h})

        kp_name_map = {e["name"]: e for e in kp_list if "name" in e}
        flat_kps: list[float] = []
        num_kps = 0

        for kp_name in _COCO_KEYPOINT_NAMES:
            e = kp_name_map.get(kp_name)
            if e and float(e.get("confidence", 0)) > 0:
                px = float(e["x"]) * vid_w
                py = float(e["y"]) * vid_h
                flat_kps.extend([px, py, 2])
                num_kps += 1
            else:
                flat_kps.extend([0.0, 0.0, 0])

        if num_kps == 0:
            coco_images.pop()
            continue

        xs = [flat_kps[i * 3] for i in range(len(_COCO_KEYPOINT_NAMES)) if flat_kps[i * 3 + 2] == 2]
        ys = [flat_kps[i * 3 + 1] for i in range(len(_COCO_KEYPOINT_NAMES)) if flat_kps[i * 3 + 2] == 2]
        pad = 20.0
        bx = max(0.0, min(xs) - pad)
        by = max(0.0, min(ys) - pad)
        bw = min(float(vid_w) - bx, max(xs) - min(xs) + 2 * pad)
        bh = min(float(vid_h) - by, max(ys) - min(ys) + 2 * pad)

        coco_annotations.append({
            "id": ann_id,
            "image_id": frame_nr,
            "category_id": 1,
            "keypoints": flat_kps,
            "num_keypoints": num_kps,
            "bbox": [bx, by, bw, bh],
            "area": bw * bh,
            "iscrowd": 0,
        })
        ann_id += 1

    cap.release()

    from datetime import datetime, timezone as _tz
    coco_doc = {
        "info": {
            "version": "1.0",
            "description": "Töltonaut MMPose Export",
            "job_id": job_id,
            "date_created": datetime.now(_tz.utc).isoformat(),
        },
        "licenses": [],
        "categories": [{
            "id": 1,
            "name": "horse",
            "supercategory": "animal",
            "keypoints": _COCO_KEYPOINT_NAMES,
            "skeleton": _HORSE10_SKELETON,
        }],
        "images": coco_images,
        "annotations": coco_annotations,
    }

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("coco.json", json.dumps(coco_doc, ensure_ascii=False, indent=2))
        for img_path, img_bytes in image_jpegs.items():
            zf.writestr(img_path, img_bytes)
    return buf.getvalue()


def _build_bulk_coco_zip(jobs_data: list[dict]) -> bytes:
    """CPU-bound: builds in-memory COCO ZIP merging all training-consented videos.

    jobs_data: list of {
        "job_id": str,
        "output_path": str,
        "frames": list[{"frame_nr": int, "timestamp_ms": float|None}],
        "ann_by_frame": {frame_nr: list_of_kp_dicts},
        "kp_by_frame": {frame_nr: list_of_kp_dicts},
    }
    Image filenames use {job_id[:8]}/frame_{frame_nr:06d}.jpg to avoid collisions.
    """
    import cv2  # type: ignore
    import numpy  # type: ignore

    coco_images = []
    coco_annotations = []
    image_jpegs: dict[str, bytes] = {}
    global_img_id = 1
    global_ann_id = 1

    for job_entry in jobs_data:
        job_id = job_entry["job_id"]
        output_path = job_entry["output_path"]
        frames = job_entry["frames"]
        ann_by_frame: dict = job_entry["ann_by_frame"]
        kp_by_frame: dict = job_entry["kp_by_frame"]
        prefix = job_id[:8]

        cap = cv2.VideoCapture(output_path)
        vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
        vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
        fps_cap = cap.get(cv2.CAP_PROP_FPS) or 25.0

        for f in frames:
            frame_nr = f["frame_nr"]
            ts_ms = f["timestamp_ms"]

            # annotations take priority over keypoints (same logic as _build_coco_zip)
            kp_list = ann_by_frame.get(frame_nr) or kp_by_frame.get(frame_nr, [])
            if not kp_list:
                continue

            img_filename = f"images/{prefix}/frame_{frame_nr:06d}.jpg"

            seek_ms = ts_ms if ts_ms is not None else frame_nr * 1000.0 / fps_cap
            cap.set(cv2.CAP_PROP_POS_MSEC, seek_ms)
            ret, frame_img = cap.read()
            if ret and frame_img is not None:
                ok, buf = cv2.imencode(".jpg", frame_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok:
                    image_jpegs[img_filename] = buf.tobytes()
            else:
                blank = numpy.zeros((vid_h, vid_w, 3), dtype=numpy.uint8)
                _, buf = cv2.imencode(".jpg", blank, [cv2.IMWRITE_JPEG_QUALITY, 90])
                image_jpegs[img_filename] = buf.tobytes()

            kp_name_map = {e["name"]: e for e in kp_list if "name" in e}
            flat_kps: list[float] = []
            num_kps = 0

            for kp_name in _COCO_KEYPOINT_NAMES:
                e = kp_name_map.get(kp_name)
                if e and float(e.get("confidence", 0)) > 0:
                    px = float(e["x"]) * vid_w
                    py = float(e["y"]) * vid_h
                    flat_kps.extend([px, py, 2])
                    num_kps += 1
                else:
                    flat_kps.extend([0.0, 0.0, 0])

            if num_kps == 0:
                continue

            xs = [flat_kps[i * 3] for i in range(len(_COCO_KEYPOINT_NAMES)) if flat_kps[i * 3 + 2] == 2]
            ys = [flat_kps[i * 3 + 1] for i in range(len(_COCO_KEYPOINT_NAMES)) if flat_kps[i * 3 + 2] == 2]
            pad = 20.0
            bx = max(0.0, min(xs) - pad)
            by = max(0.0, min(ys) - pad)
            bw = min(float(vid_w) - bx, max(xs) - min(xs) + 2 * pad)
            bh = min(float(vid_h) - by, max(ys) - min(ys) + 2 * pad)

            coco_images.append({
                "id": global_img_id,
                "file_name": img_filename,
                "width": vid_w,
                "height": vid_h,
            })
            coco_annotations.append({
                "id": global_ann_id,
                "image_id": global_img_id,
                "category_id": 1,
                "keypoints": flat_kps,
                "num_keypoints": num_kps,
                "bbox": [bx, by, bw, bh],
                "area": bw * bh,
                "iscrowd": 0,
            })
            global_img_id += 1
            global_ann_id += 1

        cap.release()

    from datetime import datetime, timezone as _tz
    coco_doc = {
        "info": {
            "version": "1.0",
            "description": "Töltonaut Bulk Training Export",
            "date_created": datetime.now(_tz.utc).isoformat(),
        },
        "licenses": [],
        "categories": [{
            "id": 1,
            "name": "horse",
            "supercategory": "animal",
            "keypoints": _COCO_KEYPOINT_NAMES,
            "skeleton": _HORSE10_SKELETON,
        }],
        "images": coco_images,
        "annotations": coco_annotations,
    }

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("annotations/coco.json", json.dumps(coco_doc, ensure_ascii=False, indent=2))
        for img_path, img_bytes in image_jpegs.items():
            zf.writestr(img_path, img_bytes)
    return buf.getvalue()
