"""Contract verification tests across the detector, backend, and frontend layers.

Owner: Co Doan Duc Anh (branch feat/devops-qa)
Runs with Python standard library only:
    python tests/verify_contract.py
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("DEMO_MOCK", "1")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from detector.vehicle_counter import (  # noqa: E402
    BUS_ID,
    CAR_ID,
    MOTORCYCLE_ID,
    TRUCK_ID,
    analyze_traffic_image,
    preload_model,
)

EXPECTED_SAMPLE_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"
)
EXPECTED_SAMPLE_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"


class ContractVerificationTests(unittest.TestCase):
    """Ensure all four branches stay aligned on paths, signatures, and JSON payloads."""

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

    def test_gitignore_blocks_private_and_media_files(self) -> None:
        gitignore = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8")
        for pattern in ["team_private/", "*.pt", "*.mp4", ".venv/"]:
            with self.subTest(pattern=pattern):
                self.assertIn(pattern, gitignore)

    def test_coco_class_constants(self) -> None:
        self.assertEqual(CAR_ID, 2)
        self.assertEqual(MOTORCYCLE_ID, 3)
        self.assertEqual(BUS_ID, 5)
        self.assertEqual(TRUCK_ID, 7)

    def test_preload_model_runs_cleanly(self) -> None:
        preload_model()

    def test_analyze_valid_png_and_jpeg_contract(self) -> None:
        for label, payload in [("png", EXPECTED_SAMPLE_PNG), ("jpeg", EXPECTED_SAMPLE_JPEG)]:
            with self.subTest(format=label):
                result = analyze_traffic_image(payload)
                self.assertIn("counts", result)
                self.assertIn("annotated_image", result)
                self.assertIn("inference_ms", result)

                counts = result["counts"]
                expected_keys = {"car", "motorcycle", "heavy_vehicle", "bus", "truck", "total"}
                self.assertEqual(set(counts.keys()), expected_keys)
                for key, value in counts.items():
                    self.assertIsInstance(value, int, f"{key} must be int")
                    self.assertGreaterEqual(value, 0)

                self.assertEqual(counts["heavy_vehicle"], counts["bus"] + counts["truck"])
                self.assertEqual(
                    counts["total"],
                    counts["car"] + counts["motorcycle"] + counts["heavy_vehicle"],
                )
                self.assertTrue(
                    result["annotated_image"].startswith("data:image/jpeg;base64,"),
                    "annotated_image must be a JPEG data URI",
                )
                self.assertIsInstance(result["inference_ms"], float)

    def test_analyze_rejects_empty_and_corrupt_bytes(self) -> None:
        for bad_payload in [b"", b"not-an-image", b"12345"]:
            with self.subTest(payload=bad_payload):
                with self.assertRaises(ValueError):
                    analyze_traffic_image(bad_payload)

    def test_backend_and_frontend_endpoints_match(self) -> None:
        backend_src = (ROOT_DIR / "backend" / "app.py").read_text(encoding="utf-8")
        frontend_src = (ROOT_DIR / "frontend" / "app.js").read_text(encoding="utf-8")

        self.assertIn('"/api/health"', backend_src)
        self.assertIn('"/api/samples"', backend_src)
        self.assertIn('"/api/count"', backend_src)

        self.assertIn('"/api/samples"', frontend_src)
        self.assertIn('"/api/count"', frontend_src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
