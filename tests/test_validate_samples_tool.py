from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tools.validate_samples import save_validation_images


class ValidateSamplesToolTest(unittest.TestCase):
    def test_save_validation_images(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir_str:
            input_dir = Path(temp_dir_str) / "input"
            paths = save_validation_images(input_dir)
            self.assertIn("person_sample", paths)
            self.assertIn("non_person_sample", paths)
            self.assertTrue(paths["person_sample"].exists())
            self.assertTrue(paths["non_person_sample"].exists())


if __name__ == "__main__":
    unittest.main()
