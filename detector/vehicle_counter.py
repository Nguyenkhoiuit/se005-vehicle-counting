"""Traffic vehicle detection module supporting multi-model image and video counting.

Contract with backend:
- resolve_model_path(model_key: str = "finetuned", weights_dir: Optional[Path] = None) -> Path
- get_model_name(model_key: str = "finetuned") -> str
- list_available_models(weights_dir: Optional[Path] = None) -> list[dict]
- preload_model() -> None
- analyze_traffic_image(
      image_bytes: bytes,
      conf_threshold: float = 0.25,
      model_key: str = "finetuned",
  ) -> dict
- analyze_traffic_video(
      video_bytes: bytes,
      conf_threshold: float = 0.25,
      model_key: str = "finetuned",
      max_duration_sec: float = 30.0,
      frame_stride: int = 5,
  ) -> dict
"""

from __future__ import annotations

import base64
from collections import Counter, defaultdict
import io
import math
import os
import re
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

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
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # type: ignore[assignment]

ROOT_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT_DIR / "weights"

# Fine-tuned 4-class YOLO26l IDs
CAR_ID = 0
CONTAINER_TRUCK_ID = 1
TRUCK_ID = 2
BUS_ID = 3
TARGET_CLASS_IDS = [CAR_ID, CONTAINER_TRUCK_ID, TRUCK_ID, BUS_ID]

# Pretrained COCO YOLO26m vehicle IDs
COCO_CAR_ID = 2
COCO_MOTORCYCLE_ID = 3
COCO_BUS_ID = 5
COCO_TRUCK_ID = 7
COCO_TARGET_CLASS_IDS = [COCO_CAR_ID, COCO_MOTORCYCLE_ID, COCO_BUS_ID, COCO_TRUCK_ID]

ALL_VEHICLE_CLASSES = ("car", "container_truck", "truck", "bus", "motorcycle")

DEFAULT_MODEL_KEY = "finetuned"
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IMGSZ = 960
DEFAULT_VIDEO_IMGSZ = 640
DEFAULT_MAX_DURATION_SEC = 30.0
DEFAULT_FRAME_STRIDE = 5
DEFAULT_MAX_VIDEO_FRAMES = 150

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "finetuned": {
        "filename": "yolo26l-finetuned.pt",
        "default_name": "yolo26l (fine-tuned)",
        "supported_classes": ["car", "container_truck", "truck", "bus"],
        "class_id_to_label": {
            CAR_ID: "car",
            CONTAINER_TRUCK_ID: "container_truck",
            TRUCK_ID: "truck",
            BUS_ID: "bus",
        },
        "predict_classes": None,
        "image_imgsz": DEFAULT_IMGSZ,
        "is_finetuned": True,
    },
    "pretrained": {
        "filename": "yolo26m.pt",
        "default_name": "yolo26m (pretrained)",
        "supported_classes": ["car", "motorcycle", "truck", "bus"],
        "class_id_to_label": {
            COCO_CAR_ID: "car",
            COCO_MOTORCYCLE_ID: "motorcycle",
            COCO_BUS_ID: "bus",
            COCO_TRUCK_ID: "truck",
        },
        "predict_classes": COCO_TARGET_CLASS_IDS,
        "image_imgsz": DEFAULT_VIDEO_IMGSZ,
        "is_finetuned": False,
    },
}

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

_models: dict[str, object] = {}
_model_names: dict[str, str] = {}
_model_locks: dict[str, threading.Lock] = {
    key: threading.Lock() for key in MODEL_REGISTRY
}


def _get_model_config(model_key: str) -> dict[str, Any]:
    """Validate and return configuration entry for a model key."""
    if model_key not in MODEL_REGISTRY:
        valid = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(f"Unsupported model '{model_key}'. Supported models: {valid}")
    return MODEL_REGISTRY[model_key]


def resolve_model_path(
    model_key: str = DEFAULT_MODEL_KEY,
    weights_dir: Optional[Path] = None,
) -> Path:
    """Resolve the .pt weight path inside weights/ based on model_key."""
    cfg = _get_model_config(model_key)

    if weights_dir is None and model_key == DEFAULT_MODEL_KEY:
        env_path = os.environ.get("MODEL_PATH", "").strip()
        if env_path:
            candidate = Path(env_path)
            if not candidate.is_file():
                raise FileNotFoundError(f"MODEL_PATH file not found: {candidate}")
            return candidate

    target_dir = weights_dir if weights_dir is not None else WEIGHTS_DIR
    candidate = target_dir / cfg["filename"]
    if not candidate.is_file():
        raise FileNotFoundError(
            f"Weight file for model '{model_key}' not found: {candidate}. "
            f"Place {cfg['filename']} inside {target_dir}."
        )
    return candidate


def _format_model_name_from_stem(stem: str, is_finetuned: bool = True) -> str:
    """Format a checkpoint filename or architecture name for display."""
    cleaned = re.sub(r"[-_]?finetuned$", "", stem.strip(), flags=re.IGNORECASE)
    base = cleaned or stem.strip() or "yolo26"
    suffix = "fine-tuned" if is_finetuned else "pretrained"
    return f"{base} ({suffix})"


def _detect_model_name_from_loaded(
    model: object,
    fallback_path: Path,
    model_key: str,
) -> str:
    """Read the underlying YOLO architecture size from checkpoint metadata when available."""
    cfg = _get_model_config(model_key)
    if not cfg["is_finetuned"]:
        return _format_model_name_from_stem(fallback_path.stem, is_finetuned=False)

    ckpt = getattr(model, "ckpt", None)
    if isinstance(ckpt, dict):
        train_args = ckpt.get("train_args")
        if isinstance(train_args, dict):
            raw_model = train_args.get("model")
            if isinstance(raw_model, str) and raw_model.strip():
                return _format_model_name_from_stem(Path(raw_model).stem, is_finetuned=True)

    inner_model = getattr(model, "model", None)
    yaml_cfg = getattr(inner_model, "yaml", None)
    if isinstance(yaml_cfg, dict):
        scale = yaml_cfg.get("scale")
        if isinstance(scale, str) and scale.strip():
            return f"yolo26{scale.strip()} (fine-tuned)"

    return _format_model_name_from_stem(fallback_path.stem, is_finetuned=True)


def get_model_name(model_key: str = DEFAULT_MODEL_KEY) -> str:
    """Return the display name for the requested model key."""
    cfg = _get_model_config(model_key)
    if model_key in _model_names:
        return _model_names[model_key]
    try:
        path = resolve_model_path(model_key)
        return _format_model_name_from_stem(path.stem, is_finetuned=cfg["is_finetuned"])
    except FileNotFoundError:
        return str(cfg["default_name"])


def list_available_models(weights_dir: Optional[Path] = None) -> list[dict[str, Any]]:
    """Return metadata for models whose weight files exist in weights/."""
    target_dir = weights_dir if weights_dir is not None else WEIGHTS_DIR
    available: list[dict[str, Any]] = []
    for key, cfg in MODEL_REGISTRY.items():
        weight_path = target_dir / cfg["filename"]
        if weight_path.is_file():
            display_name = (
                _model_names[key]
                if key in _model_names
                else _format_model_name_from_stem(
                    weight_path.stem, is_finetuned=cfg["is_finetuned"]
                )
            )
            available.append(
                {
                    "key": key,
                    "model": key,
                    "model_name": display_name,
                    "supported_classes": list(cfg["supported_classes"]),
                    "default": key == DEFAULT_MODEL_KEY,
                    "loaded": key in _models,
                }
            )
    return available


def _load_model(model_key: str) -> Optional[object]:
    """Load and cache a model by key in a thread-safe manner."""
    _get_model_config(model_key)
    if os.environ.get("DEMO_MOCK") == "1" or YOLO is None:
        if model_key not in _model_names:
            _model_names[model_key] = get_model_name(model_key)
        return None

    if model_key in _models:
        return _models[model_key]

    with _model_locks[model_key]:
        if model_key not in _models:
            model_path = resolve_model_path(model_key)
            loaded = YOLO(str(model_path))
            _models[model_key] = loaded
            _model_names[model_key] = _detect_model_name_from_loaded(
                loaded, model_path, model_key
            )
    return _models[model_key]


def preload_model() -> None:
    """Preload only the default fine-tuned model on startup; pretrained is lazy-loaded."""
    _load_model(DEFAULT_MODEL_KEY)


def _get_model(model_key: str = DEFAULT_MODEL_KEY) -> object:
    """Return the cached model instance for model_key, lazy-loading if needed."""
    return _load_model(model_key)


def _is_heif_header(image_bytes: bytes) -> bool:
    """Check ISO BMFF ftyp header for HEIC/HEIF container brands."""
    return (
        len(image_bytes) >= 12
        and image_bytes[4:8] == b"ftyp"
        and image_bytes[8:12] in _HEIF_BRANDS
    )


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


def _detect_video_suffix(video_bytes: bytes) -> Optional[str]:
    """Identify supported video container (.mp4/.mov/.webm) from magic bytes."""
    if len(video_bytes) < 12:
        return None
    if video_bytes[4:8] == b"ftyp" and video_bytes[8:12] not in _HEIF_BRANDS:
        brand = video_bytes[8:12]
        return ".mov" if brand == b"qt  " else ".mp4"
    if video_bytes.startswith(b"\x1a\x45\xdf\xa3"):
        return ".webm"
    return None


def _encode_jpeg_b64(image: object, quality: int = 90) -> str:
    """Encode a PIL RGB image to base64 JPEG string."""
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _build_counts(model_key: str, raw_counts: dict[str, int]) -> dict[str, Optional[int]]:
    """Build unified 5-class counts dict with None for unsupported classes."""
    supported = set(_get_model_config(model_key)["supported_classes"])
    counts: dict[str, Optional[int]] = {}
    total = 0
    for cls_name in ALL_VEHICLE_CLASSES:
        if cls_name in supported:
            value = int(raw_counts.get(cls_name, 0))
            counts[cls_name] = value
            total += value
        else:
            counts[cls_name] = None
    counts["total"] = total
    return counts


def _build_image_response(
    model_key: str,
    raw_counts: dict[str, int],
    annotated_b64: str,
    original_b64: str,
    inference_ms: float,
) -> dict[str, Any]:
    """Package image detection results in the agreed multi-model JSON contract."""
    cfg = _get_model_config(model_key)
    return {
        "model": model_key,
        "model_name": get_model_name(model_key),
        "supported_classes": list(cfg["supported_classes"]),
        "counts": _build_counts(model_key, raw_counts),
        "annotated_image": f"data:image/jpeg;base64,{annotated_b64}",
        "original_image": f"data:image/jpeg;base64,{original_b64}",
        "inference_ms": round(float(inference_ms), 1),
    }


def _build_video_response(
    model_key: str,
    raw_counts: dict[str, int],
    duration_sec: float,
    frames_processed: int,
    preview_b64: str,
    inference_ms: float,
) -> dict[str, Any]:
    """Package video tracking results in the agreed multi-model JSON contract."""
    cfg = _get_model_config(model_key)
    return {
        "model": model_key,
        "model_name": get_model_name(model_key),
        "supported_classes": list(cfg["supported_classes"]),
        "counts": _build_counts(model_key, raw_counts),
        "duration_sec": round(float(duration_sec), 2),
        "frames_processed": int(frames_processed),
        "preview_image": f"data:image/jpeg;base64,{preview_b64}",
        "inference_ms": round(float(inference_ms), 1),
    }


def analyze_traffic_image(
    image_bytes: bytes,
    conf_threshold: float = DEFAULT_CONFIDENCE,
    model_key: str = DEFAULT_MODEL_KEY,
) -> dict[str, Any]:
    """Count vehicles in an image using the selected model and draw bounding boxes."""
    if not image_bytes:
        raise ValueError("Invalid image data: empty bytes")

    if not 0.0 < conf_threshold <= 1.0:
        raise ValueError("conf_threshold must be in (0.0, 1.0]")

    cfg = _get_model_config(model_key)

    use_mock = os.environ.get("DEMO_MOCK") == "1" or YOLO is None or Image is None
    if use_mock:
        if not _is_supported_image_header(image_bytes):
            raise ValueError("Invalid image data: unsupported format")
        mock_counts = (
            {"car": 3, "container_truck": 1, "truck": 2, "bus": 0}
            if model_key == "finetuned"
            else {"car": 2, "motorcycle": 5, "truck": 1, "bus": 1}
        )
        return _build_image_response(
            model_key=model_key,
            raw_counts=mock_counts,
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

    model = _get_model(model_key)
    predict_kwargs: dict[str, Any] = {
        "source": image,
        "imgsz": cfg["image_imgsz"],
        "conf": conf_threshold,
        "agnostic_nms": True,
        "verbose": False,
    }
    if cfg["predict_classes"] is not None:
        predict_kwargs["classes"] = cfg["predict_classes"]

    start_time = time.perf_counter()
    with _model_locks[model_key]:
        result = model.predict(**predict_kwargs)[0]
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    id_to_label: dict[int, str] = cfg["class_id_to_label"]
    raw_counts: dict[str, int] = defaultdict(int)
    if result.boxes is not None and result.boxes.cls is not None:
        for cls_id in result.boxes.cls.tolist():
            label = id_to_label.get(int(cls_id))
            if label is not None:
                raw_counts[label] += 1

    annotated_image = result.plot(line_width=2, font_size=12, pil=True)
    annotated_b64 = _encode_jpeg_b64(annotated_image, quality=90)
    original_b64 = _encode_jpeg_b64(image, quality=90)

    return _build_image_response(
        model_key=model_key,
        raw_counts=raw_counts,
        annotated_b64=annotated_b64,
        original_b64=original_b64,
        inference_ms=elapsed_ms,
    )


def analyze_traffic_video(
    video_bytes: bytes,
    conf_threshold: float = DEFAULT_CONFIDENCE,
    model_key: str = DEFAULT_MODEL_KEY,
    max_duration_sec: float = DEFAULT_MAX_DURATION_SEC,
    frame_stride: int = DEFAULT_FRAME_STRIDE,
) -> dict[str, Any]:
    """Track and count unique vehicles across a video clip using ByteTrack."""
    if not video_bytes:
        raise ValueError("Invalid video data: empty bytes")

    if not 0.0 < conf_threshold <= 1.0:
        raise ValueError("conf_threshold must be in (0.0, 1.0]")

    if max_duration_sec <= 0.0:
        raise ValueError("max_duration_sec must be greater than 0")

    if frame_stride < 1:
        raise ValueError("frame_stride must be at least 1")

    cfg = _get_model_config(model_key)
    suffix = _detect_video_suffix(video_bytes)

    use_mock = (
        os.environ.get("DEMO_MOCK") == "1"
        or YOLO is None
        or cv2 is None
        or Image is None
    )
    if use_mock:
        if suffix is None:
            raise ValueError("Invalid video data: unsupported format")
        mock_counts = (
            {"car": 6, "container_truck": 2, "truck": 3, "bus": 1}
            if model_key == "finetuned"
            else {"car": 5, "motorcycle": 12, "truck": 2, "bus": 1}
        )
        return _build_video_response(
            model_key=model_key,
            raw_counts=mock_counts,
            duration_sec=12.0,
            frames_processed=72,
            preview_b64=_MOCK_JPEG_1X1_B64,
            inference_ms=45.0,
        )

    tmp_path: Optional[str] = None
    cap = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix or ".mp4", delete=False
        ) as tmp_file:
            tmp_file.write(video_bytes)
            tmp_path = tmp_file.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise ValueError("Invalid video data: cannot decode video")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or fps > 240.0:
            fps = 30.0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames > 0:
            est_duration = total_frames / fps
            if est_duration > max_duration_sec:
                raise ValueError(
                    f"Video duration ({est_duration:.1f}s) exceeds maximum allowed "
                    f"{max_duration_sec:.1f}s."
                )
            effective_stride = max(
                int(frame_stride),
                math.ceil(total_frames / DEFAULT_MAX_VIDEO_FRAMES),
            )
            target_mid_frame = max(1, total_frames // 2)
        else:
            effective_stride = int(frame_stride)
            target_mid_frame = -1

        model = _get_model(model_key)
        id_to_label: dict[int, str] = cfg["class_id_to_label"]
        track_votes: dict[int, Counter[str]] = defaultdict(Counter)
        frames_processed = 0
        frame_idx = 0
        preview_pil: Optional[object] = None
        fallback_preview_pil: Optional[object] = None

        start_time = time.perf_counter()
        with _model_locks[model_key]:
            # Reset predictor/tracker state so IDs from previous videos do not leak
            model.predictor = None
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break

                    frame_idx += 1
                    if total_frames <= 0 and (frame_idx / fps) > max_duration_sec:
                        raise ValueError(
                            f"Video duration exceeds maximum allowed {max_duration_sec:.1f}s."
                        )

                    if (frame_idx - 1) % effective_stride != 0:
                        continue
                    if frames_processed >= DEFAULT_MAX_VIDEO_FRAMES:
                        continue

                    track_kwargs: dict[str, Any] = {
                        "source": frame,
                        "persist": True,
                        "tracker": "bytetrack.yaml",
                        "imgsz": DEFAULT_VIDEO_IMGSZ,
                        "conf": conf_threshold,
                        "agnostic_nms": True,
                        "verbose": False,
                    }
                    if cfg["predict_classes"] is not None:
                        track_kwargs["classes"] = cfg["predict_classes"]

                    result = model.track(**track_kwargs)[0]
                    frames_processed += 1

                    if result.boxes is not None and result.boxes.id is not None:
                        track_ids = result.boxes.id.int().tolist()
                        class_ids = result.boxes.cls.tolist()
                        for track_id, cls_val in zip(track_ids, class_ids):
                            label = id_to_label.get(int(cls_val))
                            if label is not None:
                                track_votes[int(track_id)][label] += 1

                    if (
                        preview_pil is None
                        and target_mid_frame > 0
                        and frame_idx >= target_mid_frame
                    ):
                        preview_pil = result.plot(line_width=2, font_size=12, pil=True)
                    elif fallback_preview_pil is None:
                        fallback_preview_pil = result.plot(
                            line_width=2, font_size=12, pil=True
                        )
            finally:
                model.predictor = None

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        if frames_processed == 0:
            raise ValueError("Invalid video data: no decodable frames found")

        actual_duration = (total_frames if total_frames > 0 else frame_idx) / fps
        if actual_duration > max_duration_sec:
            raise ValueError(
                f"Video duration ({actual_duration:.1f}s) exceeds maximum allowed "
                f"{max_duration_sec:.1f}s."
            )

        raw_counts: dict[str, int] = defaultdict(int)
        for votes in track_votes.values():
            best_label = votes.most_common(1)[0][0]
            raw_counts[best_label] += 1

        chosen_preview = preview_pil or fallback_preview_pil
        preview_b64 = (
            _encode_jpeg_b64(chosen_preview, quality=90)
            if chosen_preview is not None
            else _MOCK_JPEG_1X1_B64
        )

        return _build_video_response(
            model_key=model_key,
            raw_counts=raw_counts,
            duration_sec=actual_duration,
            frames_processed=frames_processed,
            preview_b64=preview_b64,
            inference_ms=elapsed_ms,
        )
    finally:
        if cap is not None:
            cap.release()
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run YOLO26 vehicle counting on a traffic image or video."
    )
    parser.add_argument("input_path", help="Path to the input image or video")
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help=f"Confidence threshold in (0.0, 1.0] (default: {DEFAULT_CONFIDENCE})",
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_REGISTRY.keys()),
        default=DEFAULT_MODEL_KEY,
        help=f"Model key to run (default: {DEFAULT_MODEL_KEY})",
    )
    parser.add_argument(
        "--video",
        action="store_true",
        help="Process the input file as a video using ByteTrack",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Optional path to save the annotated/preview JPEG for inspection",
    )
    args = parser.parse_args()

    target_path = Path(args.input_path)
    if not target_path.is_file():
        print(f"Input file not found: {target_path}")
        sys.exit(1)

    if args.video:
        output = analyze_traffic_video(
            target_path.read_bytes(),
            conf_threshold=args.conf,
            model_key=args.model,
        )
        c = output["counts"]
        print(
            f"[{output['model_name']} | conf={args.conf} | "
            f"{output['duration_sec']}s ({output['frames_processed']} frames)] "
            f"Counts: {c} | Inference: {output['inference_ms']} ms"
        )
        img_key = "preview_image"
    else:
        output = analyze_traffic_image(
            target_path.read_bytes(),
            conf_threshold=args.conf,
            model_key=args.model,
        )
        c = output["counts"]
        print(
            f"[{output['model_name']} | conf={args.conf}] "
            f"Counts: {c} | Inference: {output['inference_ms']} ms"
        )
        img_key = "annotated_image"

    if args.save:
        b64_payload = output[img_key].split(",", 1)[1]
        Path(args.save).write_bytes(base64.b64decode(b64_payload))
        print(f"Saved output JPEG to: {args.save}")