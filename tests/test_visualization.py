from __future__ import annotations

import unittest

import numpy as np

from src.schemas import BoundaryPoint
from src.visualization.overlay import render_boundary_overlay, render_depth_colormap


class VisualizationTest(unittest.TestCase):
    def test_render_depth_colormap_variants(self) -> None:
        depth_map = np.linspace(0.0, 1.0, num=64, dtype=np.float32).reshape(8, 8)
        image_viridis = render_depth_colormap(depth_map, colormap="viridis")
        image_jet = render_depth_colormap(depth_map, colormap="jet")

        self.assertEqual(image_viridis.shape, (8, 8, 3))
        self.assertEqual(image_jet.shape, (8, 8, 3))
        self.assertFalse(np.array_equal(image_viridis, image_jet))

    def test_render_boundary_overlay(self) -> None:
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        points = [
            BoundaryPoint(id=0, x=10, y=10, curvature=0.1, confidence=0.9),
            BoundaryPoint(id=1, x=20, y=10, curvature=0.5, confidence=0.8),
            BoundaryPoint(id=2, x=20, y=20, curvature=0.8, confidence=0.7),
            BoundaryPoint(id=3, x=10, y=20, curvature=0.3, confidence=0.9),
        ]
        overlay = render_boundary_overlay(image, points)
        self.assertEqual(overlay.shape, image.shape)
        self.assertGreater(int(overlay.sum()), 0)


if __name__ == "__main__":
    unittest.main()

