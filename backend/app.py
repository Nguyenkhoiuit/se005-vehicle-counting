"""FastAPI backend serving the single-screen UI and 4-class vehicle counting API."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from detector.vehicle_counter import (
    DEFAULT_CONFIDENCE,
    DEFAULT_MODEL_KEY,
    analyze_traffic_image,
    analyze_traffic_video,
    get_model_name,
    list_available_models,
    preload_model,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
SAMPLES_DIR = FRONTEND_DIR / "samples"
INDEX_HTML = FRONTEND_DIR / "index.html"

ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".jfif",
    ".png",
    ".webp",
    ".heic",
    ".heif",
    ".bmp",
    ".tif",
    ".tiff",
}

ALLOWED_VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".webm",
}

ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/pjpeg",
    "image/png",
    "image/webp",
    "image/heic",
    "image/heif",
    "image/heic-sequence",
    "image/heif-sequence",
    "image/x-heic",
    "image/x-heif",
    "image/bmp",
    "image/x-ms-bmp",
    "image/tiff",
    "image/x-tiff",
}
MAX_IMAGE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_VIDEO_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB

SAMPLE_LABELS = {
    "case1": "Sample 1: Light traffic",
    "case2": "Sample 2: Mixed overpass traffic",
    "case3": "Sample 3: Dense or occluded traffic",
}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload the fine-tuned YOLO26 model on startup so the first request responds fast."""
    preload_model()
    yield


app = FastAPI(
    title="SE005 Traffic Snapshot Counter",
    description=(
        "REST API for counting cars, container trucks, trucks, and buses "
        "from traffic photos using a fine-tuned YOLO26 model."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _is_allowed_image(file: UploadFile) -> bool:
    """Validate uploaded image MIME type and filename extension."""
    content_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    suffix = Path(file.filename or "").suffix.lower()

    has_valid_ext = suffix in ALLOWED_EXTENSIONS
    has_valid_mime = content_type in ALLOWED_CONTENT_TYPES

    if suffix and not has_valid_ext:
        return False
    if content_type and content_type != "application/octet-stream":
        if not has_valid_mime and not (has_valid_ext and content_type.startswith("image/")):
            return False
    return has_valid_ext or has_valid_mime

def _is_allowed_video(file: UploadFile) -> bool:
    """Validate uploaded video MIME type and filename extension."""
    content_type = (file.content_type or "").split(";", 1)[0].strip().lower()
    suffix = Path(file.filename or "").suffix.lower()

    return (
        suffix in ALLOWED_VIDEO_EXTENSIONS
        and (
            content_type.startswith("video/")
            or content_type == "application/octet-stream"
        )
    )

@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """Serve the single-page web UI."""
    if not INDEX_HTML.is_file():
        raise HTTPException(status_code=404, detail="Web UI file not found.")
    return FileResponse(INDEX_HTML)


@app.get("/api/health")
def health_check() -> dict:
    """Return service health and active model name."""
    return {"status": "ok", "model": get_model_name()}

@app.get("/api/models")
def list_models() -> list[dict]:
    """Return metadata for all available vehicle detection models."""
    return list_available_models()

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
    model: str = Query(default=DEFAULT_MODEL_KEY),
) -> dict:
    """Accept one traffic image and return 4-class vehicle counts plus annotated JPEG."""
    if not _is_allowed_image(file):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file (JPG, PNG, WEBP, HEIC/HEIF, JFIF, BMP, TIFF).",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    if len(image_bytes) > MAX_IMAGE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 20 MB limit. Please choose a smaller file.",
        )

    try:
        result = analyze_traffic_image(
            image_bytes,
            conf_threshold=conf,
            model_key=model,
        )

        filename = file.filename or "unknown"
        size_kb = len(image_bytes) / 1024
        inference_ms = result["inference_ms"]

        print(
            f"[COUNT] filename={filename} | "
            f"size={size_kb:.1f} KB | "
            f"inference={inference_ms:.1f} ms"
        )

        return result

    except ValueError as exc:
        error_message = str(exc).lower()

        if "unsupported model" in error_message or "pillow-heif" in error_message:
            detail = str(exc)
        else:
            detail = "Could not decode the uploaded image. Please try another photo."

        raise HTTPException(status_code=400, detail=detail) from exc

@app.post("/api/count-video")
async def count_traffic_video(
    file: UploadFile = File(...),
    conf: float = Query(default=DEFAULT_CONFIDENCE, gt=0.0, le=1.0),
    model: str = Query(default=DEFAULT_MODEL_KEY),
) -> dict:
    """Accept a video and return unique vehicle counts."""
    if not _is_allowed_video(file):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid video file (MP4, MOV, WEBM).",
        )

    video_bytes = await file.read()

    if not video_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded video file is empty.",
        )

    if len(video_bytes) > MAX_VIDEO_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Video exceeds the 50 MB limit. Please choose a smaller file.",
        )

    try:
        result = analyze_traffic_video(
            video_bytes,
            conf_threshold=conf,
            model_key=model,
        )

        filename = file.filename or "unknown"
        size_kb = len(video_bytes) / 1024

        print(
            f"[COUNT-VIDEO] filename={filename} | "
            f"model={model} | "
            f"size={size_kb:.1f} KB | "
            f"duration={result['duration_sec']:.1f}s | "
            f"inference={result['inference_ms']:.1f} ms"
        )

        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
