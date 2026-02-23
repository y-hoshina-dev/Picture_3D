from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from src.depth.depth_estimator import estimate_depth_map


class DepthEstimatorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.zeros((32, 32, 3), dtype=np.uint8)

    def test_depthanythingv2_falls_back_to_stub_when_unavailable(self) -> None:
        with patch(
            "src.depth.depth_estimator._estimate_depth_depth_anything_v2",
            return_value=None,
        ):
            result = estimate_depth_map(
                self.image,
                backend="depthanythingv2",
                midas_model_type="DPT_Hybrid",
                depth_anything_model_id="depth-anything/Depth-Anything-V2-Small-hf",
                allow_fallback_to_stub=True,
                force_reload_model=False,
                cpu_only=True,
            )
        self.assertEqual(result.backend, "stub_depth_estimator")
        self.assertTrue(result.fallback_used)

    def test_depthanythingv2_without_fallback_raises(self) -> None:
        with patch(
            "src.depth.depth_estimator._estimate_depth_depth_anything_v2",
            return_value=None,
        ):
            with self.assertRaises(RuntimeError):
                estimate_depth_map(
                    self.image,
                    backend="depthanythingv2",
                    midas_model_type="DPT_Hybrid",
                    depth_anything_model_id="depth-anything/Depth-Anything-V2-Small-hf",
                    allow_fallback_to_stub=False,
                    force_reload_model=False,
                    cpu_only=True,
                )

    def test_auto_uses_depthanythingv2_if_midas_fails(self) -> None:
        depth_map = np.full((32, 32), 0.4, dtype=np.float32)
        with patch("src.depth.depth_estimator._estimate_depth_midas", return_value=None):
            with patch(
                "src.depth.depth_estimator._estimate_depth_depth_anything_v2",
                return_value=depth_map,
            ):
                result = estimate_depth_map(
                    self.image,
                    backend="auto",
                    midas_model_type="DPT_Hybrid",
                    depth_anything_model_id="depth-anything/Depth-Anything-V2-Small-hf",
                    allow_fallback_to_stub=True,
                    force_reload_model=False,
                    cpu_only=True,
                )
        self.assertEqual(
            result.backend,
            "depthanythingv2_depth-anything/Depth-Anything-V2-Small-hf",
        )
        self.assertFalse(result.fallback_used)
        self.assertEqual(result.depth_map.shape, (32, 32))


if __name__ == "__main__":
    unittest.main()
