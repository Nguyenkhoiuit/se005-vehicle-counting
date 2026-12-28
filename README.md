# SE005 Project 3: Traffic Snapshot Vehicle Counter

A single-screen web application that counts four road vehicle classes (`car`, `container_truck`, `truck`, and `bus`) from a traffic photo using a fine-tuned **YOLO26l** model, packaged in Docker for local CPU execution.

## 1. Problem and target users

When surveying road traffic from pedestrian overpasses or roadside cameras to plan lane markings and signal timing, infrastructure technicians often count vehicles manually from snapshots. Manual counting is slow and error-prone, especially when distinguishing container trucks from standard trucks.

This application is an MVP snapshot counter built for traffic survey technicians and urban infrastructure teams. It takes one traffic photo as input, counts four target vehicle categories (`car`, `container_truck`, `truck`, `bus`), and returns both structured counts and an annotated bounding-box image for quick visual verification. Motorcycles are intentionally excluded in this 4-class model.

## 2. Architecture and data flow

```mermaid
flowchart LR
    U["User\n(Upload photo or pick sample)"] --> FE["Single-Screen Frontend\n(frontend/)"]
    FE -->|"POST /api/count?conf=0.25 (FormData)"| BE["FastAPI Backend\n(backend/app.py)"]
    BE -->|"analyze_traffic_image(bytes, conf)"| AI["Fine-tuned YOLO26l Detector\n(detector/vehicle_counter.py + weights/)"]
    AI -->|"4-Class Counts + Annotated Base64 JPEG"| BE
    BE -->|"JSON Response"| FE
    FE --> R["Display counts and bounding-box image"]
```

## 3. Repository layout and team assignment

```text
se005-vehicle-counting/
├── weights/
│   └── yolo26l-finetuned.pt      # Fine-tuned 4-class YOLO26l weight (~53 MB)
├── detector/
│   ├── __init__.py
│   └── vehicle_counter.py        # AI detector (feat/ai-detector, updated in feat/finetuned-model)
├── backend/
│   ├── __init__.py
│   └── app.py                    # Tran Manh Tuong (branch feat/backend-api)
├── frontend/
│   ├── index.html                # Nguyen Khoi (branch feat/frontend-ui)
│   ├── styles.css
│   ├── app.js
│   └── samples/                  # Temporary overpass sample images (case1.jpg..case3.jpg)
├── tests/
│   └── verify_contract.py        # Contract verification tests
├── Dockerfile
├── requirements.txt
└── README.md
```

> Note on sample photos: `frontend/samples/case1.jpg` to `case3.jpg` are legacy overpass photos kept temporarily. Because they contain mostly motorcycles (which are outside the 4 target classes), the current fine-tuned model only counts cars, buses, trucks, and container trucks in those images.

## 4. Model details and swapping weights

- **Active model:** `weights/yolo26l-finetuned.pt` — fine-tuned from pretrained `yolo26l.pt` on a 4-class traffic dataset (`0: car`, `1: container truck`, `2: truck`, `3: bus`).
- **Inference settings:** `imgsz=960`, default `conf=0.25`, and `agnostic_nms=True` (prevents duplicate cross-class boxes on the same vehicle).
- **Swapping to another YOLO26 size (e.g., fine-tuned `yolo26m`):** `detector/vehicle_counter.py` automatically discovers the single `.pt` file inside `weights/` and reads the model scale from checkpoint metadata for `/api/health` and the web UI. To switch weights later, replace the single file inside `weights/` (for example, remove `yolo26l-finetuned.pt` and place `yolo26m-finetuned.pt`) without changing Python code, frontend files, or `Dockerfile` — then update the model size note in this `README.md`.

## 5. Module and REST API contracts

- **Python detector interface (`detector/vehicle_counter.py`):**
  - `resolve_model_path() -> Path`
  - `get_model_name() -> str`
  - `preload_model() -> None`
  - `analyze_traffic_image(image_bytes: bytes, conf_threshold: float = 0.25) -> dict` returns:
    ```json
    {
      "counts": {
        "car": 3,
        "container_truck": 1,
        "truck": 2,
        "bus": 1,
        "total": 7
      },
      "annotated_image": "data:image/jpeg;base64,...",
      "original_image": "data:image/jpeg;base64,...",
      "inference_ms": 210.4
    }
    ```
- **HTTP endpoints (`backend/app.py`):**
  - `GET /`: serves `frontend/index.html`.
  - `GET /api/health`: returns `{"status": "ok", "model": "yolo26l (fine-tuned)"}` (auto-detected from the active `.pt` weight).
  - `GET /api/samples`: lists sample images stored in `frontend/samples/`.
  - `POST /api/count?conf=0.25`: accepts `multipart/form-data` with field `file` (`.jpg`, `.jpeg`, `.jfif`, `.png`, `.webp`, `.heic`, `.heif`, `.bmp`, `.tif`, `.tiff`, max 20 MB; EXIF orientation is auto-corrected) and optional query parameter `conf` in `(0.0, 1.0]`, returning the JSON payload above.

## 6. Running with Docker (recommended)

Running inside Docker (`python:3.11-slim-bookworm`) keeps every machine setup identical and packages `weights/` directly into the image so live demos work offline without downloading weights at runtime. The image also includes a built-in `HEALTHCHECK` probing `/api/health`.

```bash
# Quick start with Docker Compose (recommended)
docker compose up --build
# Stop with Ctrl+C, then:
docker compose down

# Or build and run manually
docker build -t traffic-snapshot-counter .
docker run --rm -p 8000:8000 traffic-snapshot-counter
```

Open `http://localhost:8000` for the web UI, or `http://localhost:8000/docs` for the interactive FastAPI Swagger documentation.

## 7. Local contract verification and CLI usage

```bash
# Run standard-library contract tests on any Python version (mock mode)
python tests/verify_contract.py

# Test single-image inference from CLI (requires installed dependencies)
python -m detector.vehicle_counter frontend/samples/case1.jpg --conf 0.25 --save pred_case1.jpg

# Optional local run without Docker
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.app:app --reload --port 8000
```

## 8. GitHub branch workflow

1. Keep `main` for reviewed code. Feature and polish work goes on dedicated branches (e.g., `feat/frontend-ui`, `feat/backend-api`, `feat/ai-detector`, `feat/finetuned-model`).
2. Commit using your personal GitHub account so contributor history reflects every team member.
3. Open a Pull Request to `main` and review before merging.
