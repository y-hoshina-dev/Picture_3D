from __future__ import annotations

import unittest

import numpy as np

from src.features.depth import extract_depth_features


class DepthFeaturesTest(unittest.TestCase):
    def test_level_count_three_keeps_legacy_labels(self) -> None:
        depth_map = np.array(
            [
                [0.0, 0.2, 0.4],
                [0.6, 0.8, 1.0],
            ],
            dtype=np.float32,
        )
        points = extract_depth_features(
            depth_map=depth_map,
            grid_step=1,
            edge_point_count=0,
            level_count=3,
        )
        labels = {point.layer for point in points}
        self.assertTrue(labels.issubset({"foreground", "midground", "background"}))
        self.assertIn("foreground", labels)
        self.assertIn("background", labels)

    def test_level_count_five_outputs_quantized_layer_labels(self) -> None:
        depth_map = np.array([[0.0, 0.2, 0.4, 0.7, 1.0]], dtype=np.float32)
        points = extract_depth_features(
            depth_map=depth_map,
            grid_step=1,
            edge_point_count=0,
            level_count=5,
        )
        labels = {point.layer for point in points}
        self.assertIn("layer_1_of_5", labels)
        self.assertIn("layer_5_of_5", labels)
        for label in labels:
            self.assertRegex(label, r"^layer_[1-5]_of_5$")

    def test_level_count_lower_bound_is_clamped(self) -> None:
        depth_map = np.array([[0.0, 1.0]], dtype=np.float32)
        points = extract_depth_features(
            depth_map=depth_map,
            grid_step=1,
            edge_point_count=0,
            level_count=1,
        )
        labels = {point.layer for point in points}
        self.assertIn("layer_1_of_2", labels)
        self.assertIn("layer_2_of_2", labels)


if __name__ == "__main__":
    unittest.main()
