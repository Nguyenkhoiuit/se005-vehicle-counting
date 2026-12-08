"""FastAPI backend serving the single-screen UI and vehicle counting endpoints.

Owner: Tran Manh Tuong (branch feat/backend-api)

REST API contract with frontend:
- GET /            -> frontend/index.html
- GET /api/health  -> {"status": "ok", "model": "yolov8n"}
- GET /api/samples -> list of sample images in frontend/samples/
- POST /api/count  -> accepts FormData `file`, returns JSON from analyze_traffic_image
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from detector.vehicle_counter import DEFAULT_CONFIDENCE, analyze_traffic_image, preload_model

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
SAMPLES_DIR = FRONTEND_DIR / "samples"
INDEX_HTML = FRONTEND_DIR / "index.html"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB

SAMPLE_LABELS = {
    "case1": "Sample 1: Light traffic",
    "case2": "Sample 2: Mixed overpass traffic",
    "case3": "Sample 3: Dense or occluded traffic",
}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload the YOLOv8n model on startup so the first request responds fast."""
    preload_model()
    yield


app = FastAPI(
    title="SE005 Traffic Snapshot Counter",
    description="REST API for counting cars, motorcycles, and heavy vehicles from elevated street photos.",
    version="1.0.0",
    lifespan=lifespan,
)

if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _is_allowed_image(file: UploadFile) -> bool:
    """Validate uploaded image MIME type or filename extension."""
    content_type = (file.content_type or "").lower()
    suffix = Path(file.filename or "").suffix.lower()
    return content_type.startswith("image/") or suffix in ALLOWED_EXTENSIONS


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """Serve the single-page web UI."""
    if not INDEX_HTML.is_file():
        raise HTTPException(status_code=404, detail="Web UI file not found.")
    return FileResponse(INDEX_HTML)


@app.get("/api/health")
def health_check() -> dict:
    """Return service health and active model name."""
    return {"status": "ok", "model": "yolov8n"}


@app.get("/api/samples")
def list_samples() -> list[dict]:
    """Scan frontend/samples/ and return quick-test sample metadata."""
    if not SAMPLES_DIR.is_dir():
        return []

    samples = []
    for path in sorted(SAMPLES_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS:
            sample_id = path.stem
            samples.append(
                {
                    "id": sample_id,
                    "label": SAMPLE_LABELS.get(sample_id, f"Sample: {sample_id}"),
                    "url": f"/static/samples/{path.name}",
                }
            )
    return samples


@app.post("/api/count")
async def count_traffic(
    file: UploadFile = File(...),
    conf: float = Query(default=DEFAULT_CONFIDENCE, gt=0.0, le=1.0),
) -> dict:
    """Accept one traffic image and return vehicle counts plus annotated bounding-box JPEG.

    TODO (Manh Tuong - branch feat/backend-api):
    1. Start the server (`uvicorn backend.app:app --reload --port 8000`) and inspect
       http://localhost:8000/docs to verify the request and response schema.
    2. Add simple console logging (filename, size in KB, inference_ms) for demo debugging.
    3. Test edge cases via Swagger UI: 0-byte file, .txt renamed to .jpg, and file > 10 MB.
    """
    if not _is_allowed_image(file):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file (.jpg, .jpeg, .png, .webp).",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    if len(image_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 10 MB limit. Please choose a smaller file.",
        )

    try:
        return analyze_traffic_image(image_bytes, conf_threshold=conf)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="Could not decode the uploaded image. Please try another photo.",
        ) from exc
