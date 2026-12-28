"""Contract verification tests across the weights, detector, backend, frontend, and Docker layers.

Runs with Python standard library only:
    python tests/verify_contract.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("DEMO_MOCK", "1")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from detector.vehicle_counter import (  # noqa: E402
    BUS_ID,
    CAR_ID,
    COCO_BUS_ID,
    COCO_CAR_ID,
    COCO_MOTORCYCLE_ID,
    COCO_TRUCK_ID,
    CONTAINER_TRUCK_ID,
    DEFAULT_FRAME_STRIDE,
    DEFAULT_IMGSZ,
    DEFAULT_MAX_DURATION_SEC,
    TRUCK_ID,
    analyze_traffic_image,
    analyze_traffic_video,
    get_model_name,
    list_available_models,
    preload_model,
    resolve_model_path,
)

EXPECTED_SAMPLE_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"
)
EXPECTED_SAMPLE_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
EXPECTED_SAMPLE_HEIC = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic"
EXPECTED_SAMPLE_BMP = b"BM" + b"\x00" * 16
EXPECTED_SAMPLE_TIFF = b"II*\x00" + b"\x00" * 12

EXPECTED_SAMPLE_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
EXPECTED_SAMPLE_MOV = b"\x00\x00\x00\x14ftypqt  \x00\x00\x02\x00qt  "
EXPECTED_SAMPLE_WEBM = b"\x1a\x45\xdf\xa3" + b"\x00" * 16

EXPECTED_COUNT_KEYS = {
    "car",
    "container_truck",
    "truck",
    "bus",
    "motorcycle",
    "total",
}


class ContractVerificationTests(unittest.TestCase):
    """Ensure all modules stay aligned on multi-model paths, unified counts, and video contract."""

    def _assert_unified_counts(
        self,
        result: dict,
        expected_model: str,
        expected_supported: list[str],
        expected_null_class: str,
    ) -> None:
        self.assertEqual(result["model"], expected_model)
        self.assertIsInstance(result["model_name"], str)
        self.assertTrue(result["model_name"].strip())
        self.assertEqual(result["supported_classes"], expected_supported)
        self.assertIsInstance(result["inference_ms"], float)
        self.assertGreaterEqual(result["inference_ms"], 0.0)

        counts = result["counts"]
        self.assertEqual(set(counts.keys()), EXPECTED_COUNT_KEYS)
        self.assertIsNone(counts[expected_null_class])

        non_null_sum = 0
        for cls_name in expected_supported:
            value = counts[cls_name]
            self.assertIsInstance(value, int, f"{cls_name} must be int")
            self.assertGreaterEqual(value, 0)
            non_null_sum += value
        self.assertEqual(counts["total"], non_null_sum)

    def test_required_public_repo_files_exist(self) -> None:
        required_files = [
            "README.md",
            "Dockerfile",
            "requirements.txt",
            ".gitignore",
            ".dockerignore",
            "detector/__init__.py",
            "detector/vehicle_counter.py",
            "backend/__init__.py",
            "backend/app.py",
            "frontend/index.html",
            "frontend/styles.css",
            "frontend/app.js",
            "frontend/samples/README.md",
        ]
        for rel_path in required_files:
            with self.subTest(path=rel_path):
                self.assertTrue((ROOT_DIR / rel_path).is_file(), f"Missing file: {rel_path}")

    def test_multi_model_weights_exist_in_weights_dir(self) -> None:
        finetuned_path = resolve_model_path("finetuned")
        pretrained_path = resolve_model_path("pretrained")
        self.assertEqual(finetuned_path.name, "yolo26l-finetuned.pt")
        self.assertEqual(pretrained_path.name, "yolo26m.pt")
        self.assertTrue(finetuned_path.is_file())
        self.assertTrue(pretrained_path.is_file())

        available = list_available_models()
        keys = {item["model"] for item in available}
        self.assertEqual(keys, {"finetuned", "pretrained"})

    def test_resolve_model_path_maps_keys_and_rejects_invalid_or_missing(self) -> None:
        with self.assertRaises(ValueError):
            resolve_model_path("unknown_model")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                resolve_model_path("finetuned", weights_dir=tmp_dir)
            with self.assertRaises(FileNotFoundError):
                resolve_model_path("pretrained", weights_dir=tmp_dir)

            # Both .pt files coexisting in weights/ must work without RuntimeError
            (tmp_dir / "yolo26l-finetuned.pt").write_bytes(b"")
            (tmp_dir / "yolo26m.pt").write_bytes(b"")
            self.assertEqual(
                resolve_model_path("finetuned", weights_dir=tmp_dir),
                tmp_dir / "yolo26l-finetuned.pt",
            )
            self.assertEqual(
                resolve_model_path("pretrained", weights_dir=tmp_dir),
                tmp_dir / "yolo26m.pt",
            )
            self.assertEqual(
                {m["key"] for m in list_available_models(weights_dir=tmp_dir)},
                {"finetuned", "pretrained"},
            )

    def test_gitignore_blocks_private_and_media_files_but_allows_weights(self) -> None:
        gitignore = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8")
        for pattern in ["team_private/", "*.pt", "!weights/*.pt", "*.mp4", ".venv/"]:
            with self.subTest(pattern=pattern):
                self.assertIn(pattern, gitignore)

    def test_class_and_video_constants(self) -> None:
        self.assertEqual(CAR_ID, 0)
        self.assertEqual(CONTAINER_TRUCK_ID, 1)
        self.assertEqual(TRUCK_ID, 2)
        self.assertEqual(BUS_ID, 3)
        self.assertEqual(COCO_CAR_ID, 2)
        self.assertEqual(COCO_MOTORCYCLE_ID, 3)
        self.assertEqual(COCO_BUS_ID, 5)
        self.assertEqual(COCO_TRUCK_ID, 7)
        self.assertEqual(DEFAULT_IMGSZ, 960)
        self.assertEqual(DEFAULT_MAX_DURATION_SEC, 30.0)
        self.assertEqual(DEFAULT_FRAME_STRIDE, 5)

    def test_preload_model_and_model_names_run_cleanly(self) -> None:
        preload_model()
        ft_name = get_model_name()
        pt_name = get_model_name("pretrained")
        self.assertIn("fine-tuned", ft_name.lower())
        self.assertIn("pretrained", pt_name.lower())

    def test_analyze_valid_image_formats_contract_both_models(self) -> None:
        samples = [
            ("png", EXPECTED_SAMPLE_PNG),
            ("jpeg", EXPECTED_SAMPLE_JPEG),
            ("heic", EXPECTED_SAMPLE_HEIC),
            ("bmp", EXPECTED_SAMPLE_BMP),
            ("tiff", EXPECTED_SAMPLE_TIFF),
        ]
        model_specs = [
            ("finetuned", ["car", "container_truck", "truck", "bus"], "motorcycle"),
            ("pretrained", ["car", "motorcycle", "truck", "bus"], "container_truck"),
        ]
        for model_key, supported, null_cls in model_specs:
            for label, payload in samples:
                with self.subTest(model=model_key, format=label):
                    result = analyze_traffic_image(payload, model_key=model_key)
                    self._assert_unified_counts(result, model_key, supported, null_cls)
                    self.assertTrue(
                        result["annotated_image"].startswith("data:image/jpeg;base64,"),
                        "annotated_image must be a JPEG data URI",
                    )
                    self.assertTrue(
                        result["original_image"].startswith("data:image/jpeg;base64,"),
                        "original_image must be a JPEG data URI",
                    )

    def test_analyze_video_mock_contract_both_models(self) -> None:
        video_samples = [
            ("mp4", EXPECTED_SAMPLE_MP4),
            ("mov", EXPECTED_SAMPLE_MOV),
            ("webm", EXPECTED_SAMPLE_WEBM),
        ]
        model_specs = [
            ("finetuned", ["car", "container_truck", "truck", "bus"], "motorcycle"),
            ("pretrained", ["car", "motorcycle", "truck", "bus"], "container_truck"),
        ]
        for model_key, supported, null_cls in model_specs:
            for label, payload in video_samples:
                with self.subTest(model=model_key, format=label):
                    result = analyze_traffic_video(payload, model_key=model_key)
                    self._assert_unified_counts(result, model_key, supported, null_cls)
                    self.assertIsInstance(result["duration_sec"], float)
                    self.assertGreater(result["duration_sec"], 0.0)
                    self.assertIsInstance(result["frames_processed"], int)
                    self.assertGreater(result["frames_processed"], 0)
                    self.assertTrue(
                        result["preview_image"].startswith("data:image/jpeg;base64,"),
                        "preview_image must be a JPEG data URI",
                    )

    def test_analyze_rejects_invalid_inputs(self) -> None:
        for bad_payload in [b"", b"not-an-image", b"12345"]:
            with self.subTest(image_payload=bad_payload):
                with self.assertRaises(ValueError):
                    analyze_traffic_image(bad_payload)
            with self.subTest(video_payload=bad_payload):
                with self.assertRaises(ValueError):
                    analyze_traffic_video(bad_payload)

        for bad_conf in [0.0, -0.1, 1.5]:
            with self.subTest(conf=bad_conf):
                with self.assertRaises(ValueError):
                    analyze_traffic_image(EXPECTED_SAMPLE_JPEG, conf_threshold=bad_conf)
                with self.assertRaises(ValueError):
                    analyze_traffic_video(EXPECTED_SAMPLE_MP4, conf_threshold=bad_conf)

        with self.assertRaises(ValueError):
            analyze_traffic_image(EXPECTED_SAMPLE_JPEG, model_key="bad_key")
        with self.assertRaises(ValueError):
            analyze_traffic_video(EXPECTED_SAMPLE_MP4, model_key="bad_key")
        with self.assertRaises(ValueError):
            analyze_traffic_video(EXPECTED_SAMPLE_MP4, max_duration_sec=0.0)
        with self.assertRaises(ValueError):
            analyze_traffic_video(EXPECTED_SAMPLE_MP4, frame_stride=0)

    def test_backend_frontend_and_dockerfile_stay_in_sync(self) -> None:
        backend_src = (ROOT_DIR / "backend" / "app.py").read_text(encoding="utf-8")
        frontend_js = (ROOT_DIR / "frontend" / "app.js").read_text(encoding="utf-8")
        frontend_html = (ROOT_DIR / "frontend" / "index.html").read_text(encoding="utf-8")
        detector_src = (ROOT_DIR / "detector" / "vehicle_counter.py").read_text(encoding="utf-8")
        dockerfile = (ROOT_DIR / "Dockerfile").read_text(encoding="utf-8")
        requirements = (ROOT_DIR / "requirements.txt").read_text(encoding="utf-8")

        for endpoint in ['"/api/health"', '"/api/samples"', '"/api/count"']:
            self.assertIn(endpoint, backend_src)
            self.assertIn(endpoint, frontend_js)

        for field in [
            "counts.car",
            "counts.container_truck",
            "counts.truck",
            "counts.bus",
            "counts.total",
            "data.original_image",
        ]:
            self.assertIn(field, frontend_js)

        self.assertIn("pillow-heif", requirements)
        self.assertIn("lap", requirements)
        self.assertIn("exif_transpose", detector_src)
        self.assertIn('".heic"', backend_src)
        self.assertIn(".heic", frontend_html)
        self.assertIn("COPY weights ./weights", dockerfile)
        self.assertIn("HEALTHCHECK", dockerfile)
        self.assertIn("/api/health", dockerfile)

        for name, text in [
            ("backend/app.py", backend_src),
            ("frontend/app.js", frontend_js),
            ("frontend/index.html", frontend_html),
            ("detector/vehicle_counter.py", detector_src),
            ("Dockerfile", dockerfile),
        ]:
            with self.subTest(file=name):
                self.assertNotIn("yolov8n", text.lower(), f"Stale yolov8n reference in {name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)