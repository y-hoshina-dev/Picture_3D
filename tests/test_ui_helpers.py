from __future__ import annotations

import json
import unittest

from src.ui.helpers import JSON_PREVIEW_LIMIT, build_json_preview_text


class UiHelpersTest(unittest.TestCase):
    def test_json_preview_not_truncated_when_short(self) -> None:
        payload = {"id": 1, "name": "sample"}
        text, truncated, total_len = build_json_preview_text(payload)
        self.assertFalse(truncated)
        self.assertEqual(text, json.dumps(payload, ensure_ascii=False, indent=2))
        self.assertEqual(total_len, len(text))

    def test_json_preview_truncated_when_long(self) -> None:
        payload = {"text": "x" * (JSON_PREVIEW_LIMIT + 200)}
        text, truncated, total_len = build_json_preview_text(payload, limit=100)
        self.assertTrue(truncated)
        self.assertEqual(len(text), 100)
        self.assertGreater(total_len, 100)

    def test_json_preview_invalid_limit_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_json_preview_text({"a": 1}, limit=0)


if __name__ == "__main__":
    unittest.main()
