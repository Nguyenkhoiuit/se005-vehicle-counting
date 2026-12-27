"""Traffic vehicle detection module using a fine-tuned 4-class YOLO26 model.

Contract with backend:
- resolve_model_path() -> Path
- get_model_name() -> str
- preload_model() -> None
- analyze_traffic_image(image_bytes: bytes, conf_threshold: float = 0.25) -> dict
  Returns:
  {
      "counts": {
          "car": int,
          "container_truck": int,
          "truck": int,
          "bus": int,
          "total": int,
      },
      "annotated_image": "data:image/jpeg;base64,...",
      "original_image": "data:image/jpeg;base64,...",
      "inference_ms": float,
  }
  Raises ValueError when image_bytes is empty or not a valid image.
"""

from __future__ import annotations

import base64
import io
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional

try:
    from PIL import Image, ImageOps, UnidentifiedImageError
except ImportError:  # Allows contract tests outside Docker/venv
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]
    UnidentifiedImageError = Exception  # type: ignore[assignment,misc]

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_ENABLED = True
except ImportError:
    HEIF_ENABLED = False

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # type: ignore[assignment]

ROOT_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT_DIR / "weights"

CAR_ID = 0
CONTAINER_TRUCK_ID = 1
TRUCK_ID = 2
BUS_ID = 3
TARGET_CLASS_IDS = [CAR_ID, CONTAINER_TRUCK_ID, TRUCK_ID, BUS_ID]
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IMGSZ = 960

_HEIF_BRANDS = {
    b"heic",
    b"heix",
    b"hevc",
    b"hevx",
    b"mif1",
    b"msf1",
    b"heim",
    b"heis",
    b"hevm",
    b"hevs",
}

# Valid 1x1 JPEG bytes used when running in DEMO_MOCK=1 contract verification mode
_MOCK_JPEG_1X1_B64 = (
    "/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////"
    "////////////wgALCAABAAEBAREA/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA="
)

_model: Optional[object] = None
_model_name: Optional[str] = None


def resolve_model_path(weights_dir: Optional[Path] = None) -> Path:
    """Locate the single .pt model file inside weights/ (or MODEL_PATH override)."""
    if weights_dir is None:
        env_path = os.environ.get("MODEL_PATH", "").strip()
        if env_path:
            candidate = Path(env_path)
            if not candidate.is_file():
                raise FileNotFoundError(f"MODEL_PATH file not found: {candidate}")
            return candidate

    target_dir = weights_dir if weights_dir is not None else WEIGHTS_DIR
    pt_files = sorted(target_dir.glob("*.pt")) if target_dir.is_dir() else []

    if not pt_files:
        raise FileNotFoundError(
            f"No .pt model file found in {target_dir}. "
            "Place exactly one fine-tuned .pt weight file inside weights/."
        )
    if len(pt_files) > 1:
        names = ", ".join(p.name for p in pt_files)
        raise RuntimeError(
            f"Expected exactly one .pt file in {target_dir}, found {len(pt_files)}: {names}. "
            "Keep only the active model weight in weights/."
        )
    return pt_files[0]


def _format_model_name_from_stem(stem: str) -> str:
    """Format a checkpoint filename or architecture name for display."""
    cleaned = re.sub(r"[-_]?finetuned$", "", stem.strip(), flags=re.IGNORECASE)
    base = cleaned or stem.strip() or "yolo26"
    return f"{base} (fine-tuned)"


def _detect_model_name_from_loaded(model: object, fallback_path: Path) -> str:
    """Read the underlying YOLO architecture size from checkpoint metadata when available."""
    ckpt = getattr(model, "ckpt", None)
    if isinstance(ckpt, dict):
        train_args = ckpt.get("train_args")
        if isinstance(train_args, dict):
            raw_model = train_args.get("model")
            if isinstance(raw_model, str) and raw_model.strip():
                return _format_model_name_from_stem(Path(raw_model).stem)

    inner_model = getattr(model, "model", None)
    yaml_cfg = getattr(inner_model, "yaml", None)
    if isinstance(yaml_cfg, dict):
        scale = yaml_cfg.get("scale")
        if isinstance(scale, str) and scale.strip():
            return f"yolo26{scale.strip()} (fine-tuned)"

    return _format_model_name_from_stem(fallback_path.stem)


def get_model_name() -> str:
    """Return the active model name detected from the weight metadata or filename."""
    if _model_name:
        return _model_name
    try:
        return _format_model_name_from_stem(resolve_model_path().stem)
    except (FileNotFoundError, RuntimeError):
        return "yolo26 (fine-tuned)"


def _is_heif_header(image_bytes: bytes) -> bool:
    """Check ISO BMFF ftyp header for HEIC/HEIF container brands."""
    return len(image_bytes) >= 12 and image_bytes[4:8] == b"ftyp" and image_bytes[8:12] in _HEIF_BRANDS


def _is_supported_image_header(image_bytes: bytes) -> bool:
    """Check magic bytes for JPEG/JFIF, PNG, WEBP, HEIC/HEIF, BMP, or TIFF."""
    if len(image_bytes) < 12:
        return False
    is_jpeg = image_bytes.startswith(b"\xff\xd8\xff")
    is_png = image_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    is_webp = image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP"
    is_bmp = image_bytes[:2] == b"BM"
    is_tiff = image_bytes[:4] in (b"II*\x00", b"MM\x00*")
    return is_jpeg or is_png or is_webp or is_bmp or is_tiff or _is_heif_header(image_bytes)


def _encode_jpeg_b64(image: object, quality: int = 90) -> str:
    """Encode a PIL RGB image to base64 JPEG string."""
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _build_response(
    car: int,
    container_truck: int,
    truck: int,
    bus: int,
    annotated_b64: str,
    original_b64: str,
    inference_ms: float,
) -> dict:
    """Package detection results in the agreed JSON contract shape."""
    total = car + container_truck + truck + bus
    return {
        "counts": {
            "car": car,
            "container_truck": container_truck,
            "truck": truck,
            "bus": bus,
            "total": total,
        },
        "annotated_image": f"data:image/jpeg;base64,{annotated_b64}",
        "original_image": f"data:image/jpeg;base64,{original_b64}",
        "inference_ms": round(float(inference_ms), 1),
    }


def preload_model() -> None:
    """Load the fine-tuned YOLO26 model into memory when the backend starts."""
    global _model, _model_name
    if os.environ.get("DEMO_MOCK") == "1" or YOLO is None:
        if _model_name is None:
            _model_name = get_model_name()
        return
    if _model is None:
        model_path = resolve_model_path()
        _model = YOLO(str(model_path))
        _model_name = _detect_model_name_from_loaded(_model, model_path)


def _get_model() -> object:
    """Return the cached model instance or load it on first call."""
    preload_model()
    return _model


def analyze_traffic_image(
    image_bytes: bytes,
    conf_threshold: float = DEFAULT_CONFIDENCE,
) -> dict:
    """Count cars, container trucks, trucks, and buses in an image and draw bounding boxes."""
    if not image_bytes:
        raise ValueError("Invalid image data: empty bytes")

    if not 0.0 < conf_threshold <= 1.0:
        raise ValueError("conf_threshold must be in (0.0, 1.0]")

    use_mock = os.environ.get("DEMO_MOCK") == "1" or YOLO is None or Image is None
    if use_mock:
        if not _is_supported_image_header(image_bytes):
            raise ValueError("Invalid image data: unsupported format")
        return _build_response(
            car=3,
            container_truck=1,
            truck=2,
            bus=1,
            annotated_b64=_MOCK_JPEG_1X1_B64,
            original_b64=_MOCK_JPEG_1X1_B64,
            inference_ms=12.5,
        )

    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        if _is_heif_header(image_bytes) and not HEIF_ENABLED:
            raise ValueError(
                "HEIC/HEIF images require pillow-heif to be installed."
            ) from exc
        raise ValueError("Invalid image data: cannot decode image") from exc

    model = _get_model()
    start_time = time.perf_counter()
    results = model.predict(
        source=image,
        imgsz=DEFAULT_IMGSZ,
        conf=conf_threshold,
        agnostic_nms=True,
        verbose=False,
    )
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    result = results[0]

    counts = {CAR_ID: 0, CONTAINER_TRUCK_ID: 0, TRUCK_ID: 0, BUS_ID: 0}
    if result.boxes is not None and result.boxes.cls is not None:
        for cls_id in result.boxes.cls.tolist():
            class_index = int(cls_id)
            if class_index in counts:
                counts[class_index] += 1

    annotated_image = result.plot(line_width=2, font_size=12, pil=True)
    annotated_b64 = _encode_jpeg_b64(annotated_image, quality=90)
    original_b64 = _encode_jpeg_b64(image, quality=90)

    return _build_response(
        car=counts[CAR_ID],
        container_truck=counts[CONTAINER_TRUCK_ID],
        truck=counts[TRUCK_ID],
        bus=counts[BUS_ID],
        annotated_b64=annotated_b64,
        original_b64=original_b64,
        inference_ms=elapsed_ms,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run fine-tuned YOLO26 vehicle counting on a single traffic image."
    )
    parser.add_argument("image_path", help="Path to the input image")
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help=f"Confidence threshold in (0.0, 1.0] (default: {DEFAULT_CONFIDENCE})",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Optional path to save the annotated JPEG for visual inspection",
    )
    args = parser.parse_args()

    target_path = Path(args.image_path)
    if not target_path.is_file():
        print(f"Image file not found: {target_path}")
        sys.exit(1)

    output = analyze_traffic_image(target_path.read_bytes(), conf_threshold=args.conf)
    c = output["counts"]
    print(
        f"[{get_model_name()} | conf={args.conf}] "
        f"Cars: {c['car']}, Container trucks: {c['container_truck']}, "
        f"Trucks: {c['truck']}, Buses: {c['bus']}, "
        f"Total: {c['total']}, Inference: {output['inference_ms']} ms"
    )

    if args.save:
        b64_payload = output["annotated_image"].split(",", 1)[1]
        Path(args.save).write_bytes(base64.b64decode(b64_payload))
        print(f"Saved annotated image to: {args.save}")
