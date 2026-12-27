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
    CONTAINER_TRUCK_ID,
    DEFAULT_IMGSZ,
    TRUCK_ID,
    analyze_traffic_image,
    get_model_name,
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


class ContractVerificationTests(unittest.TestCase):
    """Ensure all modules stay aligned on paths, 4-class outputs, and Docker config."""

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

    def test_single_weight_file_exists_in_weights_dir(self) -> None:
        pt_files = sorted((ROOT_DIR / "weights").glob("*.pt"))
        self.assertEqual(
            len(pt_files),
            1,
            f"Expected exactly 1 .pt file in weights/, found: {[p.name for p in pt_files]}",
        )
        self.assertEqual(resolve_model_path(), pt_files[0])

    def test_resolve_model_path_rejects_empty_or_multiple_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                resolve_model_path(tmp_dir)

            (tmp_dir / "a.pt").write_bytes(b"")
            (tmp_dir / "b.pt").write_bytes(b"")
            with self.assertRaises(RuntimeError):
                resolve_model_path(tmp_dir)

    def test_gitignore_blocks_private_and_media_files_but_allows_weights(self) -> None:
        gitignore = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8")
        for pattern in ["team_private/", "*.pt", "!weights/*.pt", "*.mp4", ".venv/"]:
            with self.subTest(pattern=pattern):
                self.assertIn(pattern, gitignore)

    def test_finetuned_class_constants(self) -> None:
        self.assertEqual(CAR_ID, 0)
        self.assertEqual(CONTAINER_TRUCK_ID, 1)
        self.assertEqual(TRUCK_ID, 2)
        self.assertEqual(BUS_ID, 3)
        self.assertEqual(DEFAULT_IMGSZ, 960)

    def test_preload_model_and_model_name_run_cleanly(self) -> None:
        preload_model()
        model_name = get_model_name()
        self.assertIsInstance(model_name, str)
        self.assertIn("fine-tuned", model_name.lower())

    def test_analyze_valid_image_formats_contract(self) -> None:
        samples = [
            ("png", EXPECTED_SAMPLE_PNG),
            ("jpeg", EXPECTED_SAMPLE_JPEG),
            ("heic", EXPECTED_SAMPLE_HEIC),
            ("bmp", EXPECTED_SAMPLE_BMP),
            ("tiff", EXPECTED_SAMPLE_TIFF),
        ]
        for label, payload in samples:
            with self.subTest(format=label):
                result = analyze_traffic_image(payload)
                self.assertIn("counts", result)
                self.assertIn("annotated_image", result)
                self.assertIn("original_image", result)
                self.assertIn("inference_ms", result)

                counts = result["counts"]
                expected_keys = {"car", "container_truck", "truck", "bus", "total"}
                self.assertEqual(set(counts.keys()), expected_keys)
                for key, value in counts.items():
                    self.assertIsInstance(value, int, f"{key} must be int")
                    self.assertGreaterEqual(value, 0)

                self.assertEqual(
                    counts["total"],
                    counts["car"] + counts["container_truck"] + counts["truck"] + counts["bus"],
                )
                self.assertTrue(
                    result["annotated_image"].startswith("data:image/jpeg;base64,"),
                    "annotated_image must be a JPEG data URI",
                )
                self.assertTrue(
                    result["original_image"].startswith("data:image/jpeg;base64,"),
                    "original_image must be a JPEG data URI",
                )
                self.assertIsInstance(result["inference_ms"], float)

    def test_analyze_rejects_empty_corrupt_and_invalid_conf(self) -> None:
        for bad_payload in [b"", b"not-an-image", b"12345"]:
            with self.subTest(payload=bad_payload):
                with self.assertRaises(ValueError):
                    analyze_traffic_image(bad_payload)

        for bad_conf in [0.0, -0.1, 1.5]:
            with self.subTest(conf=bad_conf):
                with self.assertRaises(ValueError):
                    analyze_traffic_image(EXPECTED_SAMPLE_JPEG, conf_threshold=bad_conf)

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
