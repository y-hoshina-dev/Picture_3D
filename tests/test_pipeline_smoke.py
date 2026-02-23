from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.config import AppConfig
from src.logger import setup_logger
from src.pipeline import run_pipeline


class PipelineSmokeTest(unittest.TestCase):
    def test_pipeline_runs_with_dummy_input_and_writes_outputs(self) -> None:
        config = AppConfig()
        config.segmentation.backend = "stub"
        config.depth.backend = "stub"

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_dir = Path(tmp_dir)
            result, artifacts = run_pipeline(
                input_path=None,
                output_dir=output_dir,
                config=config,
                logger=setup_logger("ERROR"),
                dummy_size=(128, 96),
            )

            self.assertEqual(result.image_meta.width, 128)
            self.assertEqual(result.image_meta.height, 96)
            self.assertGreater(len(result.boundary_points), 0)
            self.assertGreater(len(result.depth_points), 0)
            self.assertIsNotNone(artifacts.json_path)
            self.assertIsNotNone(artifacts.boundary_csv_path)
            self.assertIsNotNone(artifacts.depth_csv_path)
            self.assertIsNotNone(artifacts.overlay_png_path)
            self.assertIsNotNone(artifacts.depth_png_path)
            self.assertIsNotNone(artifacts.depth_raw_npy_path)
            self.assertIsNotNone(artifacts.scatter3d_html_path)
            self.assertTrue(artifacts.json_path.exists())
            self.assertTrue(artifacts.depth_raw_npy_path.exists())

            payload = json.loads(artifacts.json_path.read_text(encoding="utf-8"))
            self.assertIn("image_meta", payload)
            self.assertIn("boundary_points", payload)
            self.assertIn("depth_points", payload)
            self.assertIn("stage_timings_ms", payload)
            self.assertIn("models", payload)
            self.assertIn("segmentation", payload["stage_timings_ms"])
            self.assertIn("depth_estimation", payload["stage_timings_ms"])
            self.assertEqual(payload["models"]["depth"], "stub_depth_estimator")


if __name__ == "__main__":
    unittest.main()
