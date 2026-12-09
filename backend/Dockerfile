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
# kommt ausschließlich die ONNX-Datei (+ Keypoint-Namen + Lizenzhinweis).
FROM deps AS superanimal-export
# DeepLabCut bringt eigene Abhängigkeiten mit – nur torch wird unten festgehalten
ENV PIP_CONSTRAINT=
RUN pip freeze | grep -E "^(torch|torchvision)==" > /tmp/constraints.txt && \
    pip install --no-cache-dir -c /tmp/constraints.txt \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        "deeplabcut==3.0.3" onnx onnxscript
COPY models/export_onnx_superanimal.py models/SUPERANIMAL_LICENSE.txt /tmp/
RUN mkdir -p /out && \
    python /tmp/export_onnx_superanimal.py \
        /out/superanimal_quadruped_hrnet_w32.onnx \
        /out/superanimal_quadruped_hrnet_w32.names.json && \
    cp /tmp/SUPERANIMAL_LICENSE.txt /out/

# ════════════════════════════════════════════════════════════════════════════════
FROM deps AS prod

RUN mkdir -p /app/models

# ── YOLO-Detektionsmodell vorladen ────────────────────────────────────────────
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

# ── SuperAnimal-Quadruped ONNX (Standard-Pose-Modell seit v0.3) ───────────────
COPY --from=superanimal-export /out/ /app/models/
# Prüfsumme der exportierten Gewichte (N7): ändert sich der Export (DLC-Version, Gewichte),
# bricht der Build ab – dann Hash bewusst aktualisieren (videos.pose_model_sha256 ändert sich mit).
ARG SUPERANIMAL_ONNX_SHA256=7dc12cc63fb91f55c0e583c366d91e392cd28538a1324224f82579fe36bc3f5f
RUN echo "${SUPERANIMAL_ONNX_SHA256}  /app/models/superanimal_quadruped_hrnet_w32.onnx" | sha256sum -c -
RUN python -c "\
import onnxruntime as ort, numpy as np; \
s = ort.InferenceSession('/app/models/superanimal_quadruped_hrnet_w32.onnx', providers=['CPUExecutionProvider']); \
o = s.run(None, {'input': np.zeros((1, 3, 256, 256), np.float32)})[0]; \
assert o.shape == (1, 39, 64, 64), o.shape; print('SuperAnimal ONNX OK', o.shape)"

# ── App-Code (nach Modellen – so wird der Modell-Layer gecacht) ───────────────
COPY alembic.ini ./
COPY app/ ./app/

# Code-Stand für scorer_version (W5): docker compose build übergibt GIT_SHA
ARG GIT_SHA=dev
ENV GIT_SHA=${GIT_SHA}

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
