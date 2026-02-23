from __future__ import annotations

import unittest

from tools.benchmark import _mean_stage_timings, _slowest_stage, parse_sizes, percentile


class BenchmarkToolTest(unittest.TestCase):
    def test_parse_sizes(self) -> None:
        self.assertEqual(parse_sizes("640x360,1920x1080"), [(640, 360), (1920, 1080)])

    def test_percentile(self) -> None:
        values = [10.0, 20.0, 30.0, 40.0]
        self.assertAlmostEqual(percentile(values, 50.0), 25.0)
        self.assertAlmostEqual(percentile(values, 95.0), 38.5)

    def test_mean_stage_timings(self) -> None:
        stage_map = _mean_stage_timings(
            [
                {"segmentation": 10, "depth_estimation": 20},
                {"segmentation": 14, "depth_estimation": 22},
            ]
        )
        self.assertEqual(stage_map["segmentation"], 12.0)
        self.assertEqual(stage_map["depth_estimation"], 21.0)

    def test_slowest_stage(self) -> None:
        stage, mean_ms = _slowest_stage({"segmentation": 12.0, "depth_estimation": 21.0})
        self.assertEqual(stage, "depth_estimation")
        self.assertEqual(mean_ms, 21.0)

    def test_slowest_stage_empty(self) -> None:
        stage, mean_ms = _slowest_stage({})
        self.assertEqual(stage, "n/a")
        self.assertEqual(mean_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
