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

# ── pycocotools + numpy ────────────────────────────────────────────────────────
RUN pip install --no-cache-dir pycocotools numpy

# ── chumpy: altes Build-System, braucht --no-build-isolation ─────────────────
RUN pip install --no-cache-dir --no-build-isolation chumpy

# ── xtcocotools-Stub als echtes Pip-Paket (tarball fehlt _mask.c) ─────────────
RUN python3 -c "\
import os; \
os.makedirs('/tmp/xt/xtcocotools', exist_ok=True); \
open('/tmp/xt/setup.py','w').write(\"from setuptools import setup,find_packages\nsetup(name='xtcocotools',version='1.14.3',packages=find_packages())\n\"); \
open('/tmp/xt/xtcocotools/__init__.py','w').write(''); \
open('/tmp/xt/xtcocotools/coco.py','w').write('from pycocotools.coco import COCO\n'); \
open('/tmp/xt/xtcocotools/cocoeval.py','w').write('from pycocotools.cocoeval import COCOeval\n'); \
open('/tmp/xt/xtcocotools/mask.py','w').write('from pycocotools import mask;from pycocotools.mask import *\n'); \
open('/tmp/xt/xtcocotools/version.py','w').write(\"__version__='1.14.3'\n\"); \
" && pip install --no-cache-dir /tmp/xt && rm -rf /tmp/xt

# ── mmcv-lite: mmcv ohne C++-Extensions (MMCV_WITH_OPS=0 benennt das Paket um)
# Für HRNet CPU-Inference nicht nötig. Spart g++ und ~10 Min Compile-Zeit.
RUN pip install --no-cache-dir --no-build-isolation "mmcv-lite>=2.0.0,<3.0.0"

# ── mmengine + mmpose ──────────────────────────────────────────────────────────
RUN pip install --no-cache-dir \
    "mmengine>=0.6.0,<1.0.0" \
    "mmpose==1.3.2"

# ── Post-Install-Patch mmpose 1.3.2: optionale Heads deaktivieren ─────────────
# RTMOHead  → braucht mmdet | EDPoseHead → braucht mmcv._ext (nicht in mmcv-lite)
# Wir nutzen nur HRNet – RTMOHead/EDPoseHead werden nie aufgerufen.
RUN SP=/usr/local/lib/python3.12/site-packages && \
    sed -i '/from .rtmo_head import RTMOHead/d' \
        $SP/mmpose/models/heads/hybrid_heads/__init__.py && \
    sed -i \
        -e 's/from .hybrid_heads import DEKRHead, RTMOHead, VisPredictHead/from .hybrid_heads import DEKRHead, VisPredictHead/' \
        -e '/from .transformer_heads import EDPoseHead/d' \
        -e "s/'RTMOHead', \?//g; s/'RTMOHead'//g" \
        -e "s/'EDPoseHead', \?//g; s/'EDPoseHead'//g" \
        $SP/mmpose/models/heads/__init__.py && \
    echo 'mmpose heads patched OK'

# ── App-Abhängigkeiten ─────────────────────────────────────────────────────────
COPY requirements.txt .
RUN grep -v "^torch\|^torchvision\|extra-index-url\|^mmcv\|^mmpose\|^mmengine" requirements.txt \
    | pip install --no-cache-dir -r /dev/stdin

# ── Import-Smoke-Test (kein Modell nötig) ─────────────────────────────────────
RUN python -c "import mmcv, mmengine, mmpose; print('mmcv', mmcv.__version__, '/ mmpose', mmpose.__version__, '– OK')"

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

# ── Modell-Verzeichnis und MMPose-Config ───────────────────────────────────────
# Modelle VOR dem App-Code kopieren: Modell-Layer werden gecacht und müssen
# bei rein-Code-Änderungen nicht neu gebaut / heruntergeladen werden.
RUN mkdir -p /app/models
COPY models/horse10_hrnet_w32_1x.py /app/models/

# ── Horse-10 Checkpoint ────────────────────────────────────────────────────────
RUN wget -q -O /app/models/hrnet_w32_horse10_256x256_split1.pth \
    "https://download.openmmlab.com/mmpose/animal/hrnet/hrnet_w32_horse10_256x256_split1-401d901a_20210405.pth"

# ── YOLO-Modelle vorladen (Detection + Segmentation) ─────────────────────────
RUN pip install --no-cache-dir "lap>=0.5.12"
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n-seg.pt')"

# ── Smoke-Test: MMPose + Horse-10 laden ───────────────────────────────────────
RUN python -c "\
from mmpose.apis import init_model; \
m = init_model('/app/models/horse10_hrnet_w32_1x.py', \
               '/app/models/hrnet_w32_horse10_256x256_split1.pth', device='cpu'); \
print('MMPose Horse-10 OK –', m.dataset_meta.get('num_keypoints', '?'), 'KP'); \
"

# ── ONNX-Export: HRNet-W32 Horse-10 (einmalig, Layer wird gecacht) ────────────
# onnxscript nur zur Build-Zeit nötig; onnxruntime kommt aus requirements.txt
COPY models/export_onnx.py /tmp/export_onnx.py
RUN pip install --no-cache-dir onnxscript && \
    python /tmp/export_onnx.py && \
    rm /tmp/export_onnx.py

# ── Optionales Fine-Tuning mit Occlusion-Augmentation (Reiter-Robustheit) ──────
# Auskommentiert: läuft nur wenn Checkpoint von vorherigem Fine-Tuning vorhanden.
# Aktivieren für v0.3-Build mit gerittenen Pferden:
# COPY models/finetune_rider_occlusion.py /tmp/
# RUN python /tmp/finetune_rider_occlusion.py && \
#     python /tmp/export_onnx_rider.py && \
#     rm /tmp/finetune_rider_occlusion.py

# ── SuperAnimal-Quadruped ONNX (Standard-Pose-Modell seit v0.3) ───────────────
COPY --from=superanimal-export /out/ /app/models/
RUN python -c "\
import onnxruntime as ort, numpy as np; \
s = ort.InferenceSession('/app/models/superanimal_quadruped_hrnet_w32.onnx', providers=['CPUExecutionProvider']); \
o = s.run(None, {'input': np.zeros((1, 3, 256, 256), np.float32)})[0]; \
assert o.shape == (1, 39, 64, 64), o.shape; print('SuperAnimal ONNX OK', o.shape)"

# ── App-Code (nach Modellen – so wird der Modell-Layer gecacht) ───────────────
COPY alembic.ini ./
COPY app/ ./app/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
