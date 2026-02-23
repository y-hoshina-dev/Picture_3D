from __future__ import annotations

import unittest

from tools.backend_compare import default_pairs, parse_size


class BackendCompareToolTest(unittest.TestCase):
    def test_parse_size(self) -> None:
        self.assertEqual(parse_size("1280x720"), (1280, 720))

    def test_default_pairs_with_and_without_midas(self) -> None:
        without_midas = [
            pair.label for pair in default_pairs(include_midas=False, include_depthanythingv2=False)
        ]
        with_midas = [
            pair.label for pair in default_pairs(include_midas=True, include_depthanythingv2=False)
        ]

        self.assertIn("stub:stub", without_midas)
        self.assertIn("mediapipe:stub", without_midas)
        self.assertNotIn("stub:midas", without_midas)
        self.assertIn("stub:midas", with_midas)
        self.assertIn("auto:midas", with_midas)

    def test_default_pairs_with_and_without_depthanythingv2(self) -> None:
        without_depthanything = [
            pair.label for pair in default_pairs(include_midas=False, include_depthanythingv2=False)
        ]
        with_depthanything = [
            pair.label for pair in default_pairs(include_midas=False, include_depthanythingv2=True)
        ]

        self.assertNotIn("stub:depthanythingv2", without_depthanything)
        self.assertIn("stub:depthanythingv2", with_depthanything)
        self.assertIn("auto:depthanythingv2", with_depthanything)


if __name__ == "__main__":
    unittest.main()
