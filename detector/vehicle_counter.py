"""Traffic vehicle detection module using pretrained YOLOv8n.

Owner: Vo Tuan Anh (branch feat/ai-detector)

Contract with backend:
- preload_model() -> None
- analyze_traffic_image(image_bytes: bytes, conf_threshold: float = 0.25) -> dict
  Returns:
  {
      "counts": {
          "car": int,
          "motorcycle": int,
          "heavy_vehicle": int,
          "bus": int,
          "truck": int,
          "total": int,
      },
      "annotated_image": "data:image/jpeg;base64,...",
      "inference_ms": float,
  }
  Raises ValueError when image_bytes is empty or not a valid image.
"""

from __future__ import annotations

import base64
import io
import os
import sys
import time
from pathlib import Path
from typing import Optional

try:
    from PIL import Image, UnidentifiedImageError
except ImportError:  # Allows contract tests outside Docker/venv
    Image = None  # type: ignore[assignment]
    UnidentifiedImageError = Exception  # type: ignore[assignment,misc]

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # type: ignore[assignment]

MODEL_NAME = "yolov8n.pt"
CAR_ID = 2
MOTORCYCLE_ID = 3
BUS_ID = 5
TRUCK_ID = 7
TARGET_CLASS_IDS = [CAR_ID, MOTORCYCLE_ID, BUS_ID, TRUCK_ID]
DEFAULT_CONFIDENCE = 0.25

# Valid 1x1 JPEG bytes used when running in DEMO_MOCK=1 contract verification mode
_MOCK_JPEG_1X1_B64 = (
    "/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////"
    "////////////wgALCAABAAEBAREA/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA="
)

_model: Optional[object] = None


def _is_supported_image_header(image_bytes: bytes) -> bool:
    """Check magic bytes for JPEG, PNG, or WEBP."""
    if len(image_bytes) < 12:
        return False
    is_jpeg = image_bytes.startswith(b"\xff\xd8\xff")
    is_png = image_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    is_webp = image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP"
    return is_jpeg or is_png or is_webp


def _build_response(
    car: int,
    motorcycle: int,
    bus: int,
    truck: int,
    annotated_b64: str,
    inference_ms: float,
) -> dict:
    """Package detection results in the agreed JSON contract shape."""
    heavy_vehicle = bus + truck
    total = car + motorcycle + heavy_vehicle
    return {
        "counts": {
            "car": car,
            "motorcycle": motorcycle,
            "heavy_vehicle": heavy_vehicle,
            "bus": bus,
            "truck": truck,
            "total": total,
        },
        "annotated_image": f"data:image/jpeg;base64,{annotated_b64}",
        "inference_ms": round(float(inference_ms), 1),
    }


def preload_model() -> None:
    """Load the YOLOv8n model into memory when the backend starts."""
    global _model
    if os.environ.get("DEMO_MOCK") == "1" or YOLO is None:
        return
    if _model is None:
        _model = YOLO(MODEL_NAME)


def _get_model() -> object:
    """Return the cached model instance or load it on first call."""
    preload_model()
    return _model


def analyze_traffic_image(
    image_bytes: bytes,
    conf_threshold: float = DEFAULT_CONFIDENCE,
) -> dict:
    """Count cars, motorcycles, buses, and trucks in an image and draw bounding boxes.

    TODO (Tuan Anh - branch feat/ai-detector):
    1. Compare conf_threshold=0.25 vs 0.45 on the 3 overpass sample photos to see how
       confidence affects missed motorcycles and false positives.
    2. Adjust result.plot(line_width=2, font_size=0.5) so labels stay readable during
       online screen sharing.
    3. Record CLI test runs (`python -m detector.vehicle_counter <image>`) for the report.
    """
    if not image_bytes:
        raise ValueError("Invalid image data: empty bytes")

    if not 0.0 < conf_threshold <= 1.0:
        raise ValueError("conf_threshold must be in (0.0, 1.0]")

    use_mock = os.environ.get("DEMO_MOCK") == "1" or YOLO is None or Image is None
    if use_mock:
        if not _is_supported_image_header(image_bytes):
            raise ValueError("Invalid image data: unsupported format")
        return _build_response(
            car=2,
            motorcycle=5,
            bus=1,
            truck=0,
            annotated_b64=_MOCK_JPEG_1X1_B64,
            inference_ms=12.5,
        )

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid image data: cannot decode image") from exc

    model = _get_model()
    start_time = time.perf_counter()
    results = model.predict(
        source=image,
        classes=TARGET_CLASS_IDS,
        conf=conf_threshold,
        verbose=False,
    )
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    result = results[0]

    counts = {CAR_ID: 0, MOTORCYCLE_ID: 0, BUS_ID: 0, TRUCK_ID: 0}
    if result.boxes is not None and result.boxes.cls is not None:
        for cls_id in result.boxes.cls.tolist():
            class_index = int(cls_id)
            if class_index in counts:
                counts[class_index] += 1

    annotated_image = result.plot(line_width=2, font_size=12, pil=True)

    buffer = io.BytesIO()
    annotated_image.save(buffer, format="JPEG", quality=90)
    img_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")

    return _build_response(
        car=counts[CAR_ID],
        motorcycle=counts[MOTORCYCLE_ID],
        bus=counts[BUS_ID],
        truck=counts[TRUCK_ID],
        annotated_b64=img_b64,
        inference_ms=elapsed_ms,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run YOLOv8n vehicle counting on a single traffic image."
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
        f"[conf={args.conf}] Cars: {c['car']}, Motorcycles: {c['motorcycle']}, "
        f"Heavy vehicles: {c['heavy_vehicle']} (Bus: {c['bus']}, Truck: {c['truck']}), "
        f"Total: {c['total']}, Inference: {output['inference_ms']} ms"
    )

    if args.save:
        b64_payload = output["annotated_image"].split(",", 1)[1]
        Path(args.save).write_bytes(base64.b64decode(b64_payload))
        print(f"Saved annotated image to: {args.save}")
