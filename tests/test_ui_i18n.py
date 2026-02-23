from __future__ import annotations

import unittest

from src.ui.i18n import LANGUAGES, TRANSLATIONS, t


class UiI18nTest(unittest.TestCase):
    def test_languages_are_defined(self) -> None:
        self.assertEqual(LANGUAGES, ("ja", "en"))

    def test_all_keys_have_ja_and_en(self) -> None:
        self.assertGreater(len(TRANSLATIONS), 0)
        for key, mapping in TRANSLATIONS.items():
            self.assertIn("ja", mapping, msg=f"Missing ja for key={key}")
            self.assertIn("en", mapping, msg=f"Missing en for key={key}")
            self.assertTrue(mapping["ja"])
            self.assertTrue(mapping["en"])

    def test_unknown_key_raises(self) -> None:
        with self.assertRaises(KeyError):
            t("unknown_key", "ja")

    def test_unknown_language_raises(self) -> None:
        sample_key = next(iter(TRANSLATIONS))
        with self.assertRaises(KeyError):
            t(sample_key, "de")

    def test_formatting_placeholder(self) -> None:
        text = t("metric_slow_stage", "en", rank=2)
        self.assertEqual(text, "slow_stage_2")


if __name__ == "__main__":
    unittest.main()
