# SE005 Project 3: Traffic Snapshot Vehicle Counter

A single-screen web application that counts passenger cars, motorcycles, and heavy vehicles (buses and trucks) from an elevated traffic photo using pretrained YOLOv8n, packaged in Docker for local CPU execution.

## 1. Problem and target users

When surveying traffic flow across roads and pedestrian overpasses in the VNU-HCM Urban Area to adjust lane markings or signal timing, infrastructure technicians often capture photos from overpasses or pull periodic snapshots from cameras and count vehicles by hand. Manual counting takes time and misses vehicles when motorcycle traffic is dense.

This application is an MVP snapshot counter built for traffic survey technicians and urban infrastructure consultants. It takes one traffic image as input, separates vehicle counts common on Vietnamese roads (`car`, `motorcycle`, and `heavy_vehicle` combining `bus` and `truck`), and returns the counts alongside an annotated bounding-box image for quick visual verification.

## 2. Architecture and data flow

```mermaid
flowchart LR
    U["User\n(Upload photo or pick sample)"] --> FE["Single-Screen Frontend\n(frontend/)"]
    FE -->|"POST /api/count (FormData)"| BE["FastAPI Backend\n(backend/app.py)"]
    BE -->|"analyze_traffic_image(bytes)"| AI["YOLOv8n Detector\n(detector/vehicle_counter.py)"]
    AI -->|"Counts + Annotated Base64 JPEG"| BE
    BE -->|"JSON Response"| FE
    FE --> R["Display counts and bounding-box image"]
```

## 3. Repository layout and team assignment

```text
traffic-snapshot-counter/
├── detector/
│   ├── __init__.py
│   └── vehicle_counter.py        # Vo Tuan Anh (branch feat/ai-detector)
├── backend/
│   ├── __init__.py
│   └── app.py                    # Tran Manh Tuong (branch feat/backend-api)
├── frontend/
│   ├── index.html                # Nguyen Khoi (branch feat/frontend-ui)
│   ├── styles.css
│   ├── app.js
│   └── samples/                  # Overpass test images (case1.jpg, case2.jpg, case3.jpg)
├── tests/
│   └── verify_contract.py        # Co Doan Duc Anh (branch feat/devops-qa)
├── Dockerfile
├── requirements.txt
└── README.md
```

## 4. Module and REST API contracts

All four branches develop independently while keeping these interfaces fixed:

- **Python detector interface (`detector/vehicle_counter.py`):**
  - `preload_model() -> None`
  - `analyze_traffic_image(image_bytes: bytes, conf_threshold: float = 0.25) -> dict` returns:
    ```json
    {
      "counts": {
        "car": 3,
        "motorcycle": 14,
        "heavy_vehicle": 1,
        "bus": 1,
        "truck": 0,
        "total": 18
      },
      "annotated_image": "data:image/jpeg;base64,...",
      "inference_ms": 135.4
    }
    ```
- **HTTP endpoints (`backend/app.py`):**
  - `GET /`: serves `frontend/index.html`.
  - `GET /api/health`: returns `{"status": "ok", "model": "yolov8n"}`.
  - `GET /api/samples`: lists sample images stored in `frontend/samples/`.
  - `POST /api/count`: accepts `multipart/form-data` with field `file` (`.jpg`, `.jpeg`, `.png`, `.webp`, max 10 MB) and returns the JSON payload above.

## 5. Running with Docker (recommended)

Some Windows machines ship with Python 3.14, while PyTorch and Ultralytics run most reliably on Python 3.10 to 3.12. Running inside Docker (`python:3.11-slim-bookworm`) keeps all four team setups identical and bakes `yolov8n.pt` into the image for offline demos.

```bash
# Build the CPU image (downloads CPU-only PyTorch and yolov8n.pt during build)
docker build -t traffic-snapshot-counter .

# Run the container on port 8000
docker run --rm -p 8000:8000 traffic-snapshot-counter
```

Open `http://localhost:8000` for the web UI, or `http://localhost:8000/docs` for the interactive FastAPI Swagger documentation.

## 6. Local contract verification and Python 3.11 setup

```bash
# Run standard-library contract tests on any Python version
python tests/verify_contract.py

# Optional local run on Python 3.11
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.app:app --reload --port 8000
```

## 7. GitHub branch workflow

1. Keep `main` for reviewed code. Each member works on a dedicated branch: `feat/ai-detector` (Tuan Anh), `feat/backend-api` (Manh Tuong), `feat/frontend-ui` (Khoi), and `feat/devops-qa` (Duc Anh).
2. Commit using your personal GitHub account so contributor history reflects every team member.
3. Open a Pull Request to `main` and have a teammate review before merging.
