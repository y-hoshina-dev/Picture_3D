from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.config import AppConfig
from src.io.image_io import load_image
from src.logger import setup_logger
from src.pipeline import run_pipeline
from src.segmentation.person_segmenter import is_legacy_mediapipe_api_available


class PipelineQualityTest(unittest.TestCase):
    def test_load_image_accepts_supported_formats(self) -> None:
        extensions = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
        with tempfile.TemporaryDirectory() as temp_dir_str:
            for ext in extensions:
                path = Path(temp_dir_str) / f"sample{ext}"
                image = np.full((48, 64, 3), 127, dtype=np.uint8)
                ok = cv2.imwrite(str(path), image)
                if not ok and ext == ".webp":
                    self.skipTest("OpenCV build does not support WebP encoding.")
                self.assertTrue(ok, f"Failed to write test image for extension: {ext}")
                loaded = load_image(path, max_width=3840, max_height=2160)
                self.assertEqual(loaded.shape, image.shape)

    def test_load_image_rejects_unsupported_extension(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_str:
            path = Path(temp_dir_str) / "sample.txt"
            path.write_text("not-an-image", encoding="utf-8")

            with self.assertRaises(ValueError):
                load_image(path, max_width=3840, max_height=2160)

    def test_load_image_rejects_resolution_over_limit(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_str:
            path = Path(temp_dir_str) / "sample.png"
            image = np.zeros((120, 240, 3), dtype=np.uint8)
            ok = cv2.imwrite(str(path), image)
            self.assertTrue(ok)

            with self.assertRaises(ValueError):
                load_image(path, max_width=100, max_height=100)

    def test_load_image_accepts_portrait_image_within_4k_long_short_limits(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_str:
            path = Path(temp_dir_str) / "portrait.png"
            image = np.zeros((2432, 1760, 3), dtype=np.uint8)
            ok = cv2.imwrite(str(path), image)
            self.assertTrue(ok)

            loaded = load_image(path, max_width=3840, max_height=2160)
            self.assertEqual(loaded.shape, image.shape)

    def test_pipeline_inference_resize_maps_points_to_original_size(self) -> None:
        config = AppConfig()
        config.segmentation.backend = "stub"
        config.depth.backend = "stub"
        config.processing.inference_max_side = 64

        with tempfile.TemporaryDirectory() as temp_dir_str:
            output_dir = Path(temp_dir_str)
            result, _ = run_pipeline(
                input_path=None,
                output_dir=output_dir,
                config=config,
                logger=setup_logger("ERROR"),
                dummy_size=(320, 160),
            )

            self.assertEqual(result.image_meta.width, 320)
            self.assertEqual(result.image_meta.height, 160)
            self.assertTrue(result.params.get("inference_resized"))
            self.assertEqual(result.params.get("inference_max_side"), 64)

            working_size = str(result.params.get("inference_working_size", ""))
            working_w, working_h = [int(v) for v in working_size.split("x")]
            self.assertLessEqual(max(working_w, working_h), 64)

            for point in result.boundary_points:
                self.assertGreaterEqual(point.x, 0)
                self.assertGreaterEqual(point.y, 0)
                self.assertLess(point.x, 320)
                self.assertLess(point.y, 160)

            for point in result.depth_points:
                self.assertGreaterEqual(point.x, 0)
                self.assertGreaterEqual(point.y, 0)
                self.assertLess(point.x, 320)
                self.assertLess(point.y, 160)

    def test_pipeline_handles_person_absent_like_input(self) -> None:
        config = AppConfig()
        config.segmentation.backend = "stub"
        config.depth.backend = "stub"

        with tempfile.TemporaryDirectory() as temp_dir_str:
            input_path = Path(temp_dir_str) / "flat.png"
            flat = np.zeros((160, 320, 3), dtype=np.uint8)
            ok = cv2.imwrite(str(input_path), flat)
            self.assertTrue(ok)

            result, _ = run_pipeline(
                input_path=input_path,
                output_dir=Path(temp_dir_str),
                config=config,
                logger=setup_logger("ERROR"),
                dummy_size=None,
            )

            self.assertEqual(result.image_meta.width, 320)
            self.assertEqual(result.image_meta.height, 160)
            self.assertGreater(len(result.boundary_points), 0)
            self.assertGreater(len(result.depth_points), 0)
            self.assertIn("segmentation", result.stage_timings_ms)
            self.assertIn("depth_estimation", result.stage_timings_ms)

    def test_mediapipe_unavailable_raises_clear_error_when_no_fallback(self) -> None:
        if is_legacy_mediapipe_api_available():
            self.skipTest("Legacy MediaPipe solutions API is available in this environment.")

        config = AppConfig()
        config.segmentation.backend = "mediapipe"
        config.segmentation.allow_fallback_to_stub = False
        config.depth.backend = "stub"

        with tempfile.TemporaryDirectory() as temp_dir_str:
            input_path = Path(temp_dir_str) / "flat.png"
            flat = np.zeros((128, 128, 3), dtype=np.uint8)
            ok = cv2.imwrite(str(input_path), flat)
            self.assertTrue(ok)

            with self.assertRaises(RuntimeError) as ctx:
                run_pipeline(
                    input_path=input_path,
                    output_dir=Path(temp_dir_str),
                    config=config,
                    logger=setup_logger("ERROR"),
                    dummy_size=None,
                )
            self.assertIn("does not provide", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
