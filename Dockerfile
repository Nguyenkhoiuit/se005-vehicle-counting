# Owner: Co Doan Duc Anh (branch feat/devops-qa)
# Packages the FastAPI app and YOLOv8n model on CPU with offline weights baked in.

FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# System libraries required by OpenCV inside ultralytics
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to avoid downloading multi-GB CUDA wheels
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download yolov8n.pt during image build so live demos work offline
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

COPY detector ./detector
COPY backend ./backend
COPY frontend ./frontend

EXPOSE 8000

# TODO (Duc Anh - feat/devops-qa):
# 1. Add a HEALTHCHECK instruction probing http://localhost:8000/api/health.
# 2. Optional bonus after the laptop build is verified: test building this image on Raspberry Pi 4 (arm64).

CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
