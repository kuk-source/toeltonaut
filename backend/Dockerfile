FROM python:3.12-slim AS deps

WORKDIR /app

# Alle pip-Installationen dieser Stufe auf feste Versionen festlegen (Sprint 3, R3.2)
COPY constraints.txt /app/constraints.txt
ENV PIP_CONSTRAINT=/app/constraints.txt

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 libsm6 libxext6 libxrender1 ffmpeg wget gcc python3-dev \
    && rm -rf /var/lib/apt/lists/*

# ── PyTorch CPU-only ───────────────────────────────────────────────────────────
RUN pip install --no-cache-dir torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

# ── App-Abhängigkeiten ─────────────────────────────────────────────────────────
COPY requirements.txt .
RUN grep -v "^torch\|^torchvision\|extra-index-url" requirements.txt \
    | pip install --no-cache-dir -r /dev/stdin

# ════════════════════════════════════════════════════════════════════════════════
# SuperAnimal-Export: DeepLabCut nur in dieser Build-Stufe – ins Produktions-Image
# kommen ausschließlich die ONNX-Dateien (+ Keypoint-Namen, Dekodier-Metadaten,
# Lizenzhinweis), keine PyTorch-Checkpoints. Drei Backbones aus demselben HF-Repo:
# hrnet_w32 (Standard), hrnet_w48, rtmpose_m – Auswahl zur Laufzeit (POSE_MODEL).
FROM deps AS superanimal-export
# DeepLabCut bringt eigene Abhängigkeiten mit – nur torch wird unten festgehalten
ENV PIP_CONSTRAINT=
RUN pip freeze | grep -E "^(torch|torchvision)==" > /tmp/constraints.txt && \
    pip install --no-cache-dir -c /tmp/constraints.txt \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        "deeplabcut==3.0.3" onnx onnxscript
COPY models/export_onnx_superanimal.py models/SUPERANIMAL_LICENSE.txt /tmp/
RUN mkdir -p /out && \
    for b in hrnet_w32 hrnet_w48 rtmpose_m; do \
        python /tmp/export_onnx_superanimal.py "$b" "/out/superanimal_quadruped_$b.onnx" || exit 1; \
    done && \
    cp /tmp/SUPERANIMAL_LICENSE.txt /out/

# ════════════════════════════════════════════════════════════════════════════════
FROM deps AS prod

RUN mkdir -p /app/models

# ── YOLO-Detektionsmodell vorladen ────────────────────────────────────────────
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

# ── SuperAnimal-Quadruped ONNX (W32 = Standard-Pose-Modell seit v0.3; W48, RTMPose-m wählbar) ──
COPY --from=superanimal-export /out/ /app/models/
# Prüfsummen der exportierten Gewichte (N7): ändert sich ein Export (DLC-Version, Gewichte),
# bricht der Build ab – dann Hash bewusst aktualisieren (videos.pose_model_sha256 ändert sich mit).
ARG SUPERANIMAL_ONNX_SHA256=7dc12cc63fb91f55c0e583c366d91e392cd28538a1324224f82579fe36bc3f5f
ARG SUPERANIMAL_W48_ONNX_SHA256=928e91bf72be35faf9d75262561d028e354e046243dcf6c7046322189414fe12
ARG SUPERANIMAL_RTMPOSE_M_ONNX_SHA256=94321b659e5882e0e52bcb1ea055dc5317a0212b8e404a6284295cfb82d57d45
RUN printf '%s  %s\n' \
        "${SUPERANIMAL_ONNX_SHA256}" /app/models/superanimal_quadruped_hrnet_w32.onnx \
        "${SUPERANIMAL_W48_ONNX_SHA256}" /app/models/superanimal_quadruped_hrnet_w48.onnx \
        "${SUPERANIMAL_RTMPOSE_M_ONNX_SHA256}" /app/models/superanimal_quadruped_rtmpose_m.onnx \
    | sha256sum -c -
RUN python -c "\
import onnxruntime as ort, numpy as np; \
x = {'input': np.zeros((1, 3, 256, 256), np.float32)}; \
exp = {'hrnet_w32': [(1, 39, 64, 64)], 'hrnet_w48': [(1, 39, 64, 64), (1, 78, 64, 64)], \
       'rtmpose_m': [(1, 39, 512), (1, 39, 512)]}; \
got = {b: [o.shape for o in ort.InferenceSession(f'/app/models/superanimal_quadruped_{b}.onnx', \
       providers=['CPUExecutionProvider']).run(None, x)] for b in exp}; \
assert got == exp, got; print('SuperAnimal ONNX OK', got)"

# ── App-Code (nach Modellen – so wird der Modell-Layer gecacht) ───────────────
COPY alembic.ini ./
COPY app/ ./app/
# Wartungs-/Auswerteskripte (z. B. scripts/compare_pose_models.py), per docker compose exec
COPY scripts/ ./scripts/

# Code-Stand für scorer_version (W5): docker compose build übergibt GIT_SHA
ARG GIT_SHA=dev
ENV GIT_SHA=${GIT_SHA}

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
