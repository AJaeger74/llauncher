#!/usr/bin/env python3
"""Tests für ui/whats_new.py (What's-New-Startup-Dialog).

Lauf: python3 -m unittest tests.test_whats_new -v
(headless: QT_QPA_PLATFORM=offscreen)
"""

import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

# Repo-Wurzel importierbar machen, wenn Tests direkt aus tests/ laufen
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication  # noqa: E402

import core.storage as storage  # noqa: E402
from ui import whats_new  # noqa: E402
from ui.whats_new import (  # noqa: E402
    WhatsNewDialog,
    extract_language_section,
    is_news_current,
    maybe_show_whats_new,
    news_file_hash,
    read_news,
)

SAMPLE_NEWS = """\
# Neuigkeiten

Intro-Text vor den Abschnitten.

## Deutsch

Erste deutsche Neuigkeit.

## English

First English news item.
"""


class TestExtractLanguageSection(unittest.TestCase):
    def test_de_section(self):
        out = extract_language_section(SAMPLE_NEWS, "de")
        self.assertEqual(out, "Erste deutsche Neuigkeit.")

    def test_en_section(self):
        out = extract_language_section(SAMPLE_NEWS, "en")
        self.assertEqual(out, "First English news item.")

    def test_unknown_language_falls_back_to_first_section(self):
        out = extract_language_section(SAMPLE_NEWS, "fr")
        self.assertEqual(out, "Erste deutsche Neuigkeit.")

    def test_heading_variants(self):
        text = "## German\nGuten Tag.\n\n## EN\nHello.\n"
        self.assertEqual(extract_language_section(text, "de"), "Guten Tag.")
        self.assertEqual(extract_language_section(text, "en"), "Hello.")

    def test_no_headings_returns_full_text(self):
        text = "Nur Fließtext\nohne Headings.\n"
        self.assertEqual(extract_language_section(text, "de"), text.strip())

    def test_missing_section_falls_back_to_first(self):
        text = "## English\nOnly English here.\n"
        self.assertEqual(extract_language_section(text, "de"),
                         "Only English here.")


class TestNewsFileHandling(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.news_path = Path(self.tmpdir.name) / "NEWS.md"
        self._orig_news_file = whats_new.NEWS_FILE
        whats_new.NEWS_FILE = self.news_path

    def tearDown(self):
        whats_new.NEWS_FILE = self._orig_news_file

    def test_read_news_missing_file_returns_empty(self):
        self.assertEqual(read_news("de"), "")

    def test_read_news_selects_language_section(self):
        self.news_path.write_text(SAMPLE_NEWS, encoding="utf-8")
        self.assertEqual(read_news("de"), "Erste deutsche Neuigkeit.")
        self.assertEqual(read_news("en"), "First English news item.")

    def test_read_news_uses_i18n_language_when_none_given(self):
        self.news_path.write_text(SAMPLE_NEWS, encoding="utf-8")
        # Kein explizites lang -> I18nManager.current_lang (Default 'de')
        self.assertEqual(read_news(), "Erste deutsche Neuigkeit.")

    def test_hash_changes_with_content(self):
        self.news_path.write_text("Version 1", encoding="utf-8")
        h1 = news_file_hash()
        self.assertEqual(h1, hashlib.sha256(b"Version 1").hexdigest())
        self.news_path.write_text("Version 2", encoding="utf-8")
        self.assertNotEqual(h1, news_file_hash())

    def test_is_news_current(self):
        self.news_path.write_text("Inhalt", encoding="utf-8")
        digest = news_file_hash()
        self.assertFalse(is_news_current({}))  # kein Key -> anzeigen
        self.assertFalse(is_news_current({"whatsnew_hash": "alt"}))
        self.assertTrue(is_news_current({"whatsnew_hash": digest}))

    def test_is_news_current_missing_file_does_not_raise(self):
        # Dateioesloeschung nach setUp: Hash wirft nicht, Current=False
        self.assertFalse(is_news_current({"whatsnew_hash": "x"}))


class TestDialogAndFlow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        # Deutsche Uebersetzungen laden — prueft nebenbei, dass die
        # whatsnew-Keys in locales/de.json existieren.
        from core.i18n import I18nManager
        I18nManager.get_instance().load_language("de")

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        home = Path(self.tmpdir.name)
        self._orig_dir = storage.CONFIG_DIR
        self._orig_file = storage.CONFIG_FILE
        storage.CONFIG_DIR = home
        storage.CONFIG_FILE = home / "config.json"
        self.addCleanup(setattr, storage, "CONFIG_DIR", self._orig_dir)
        self.addCleanup(setattr, storage, "CONFIG_FILE", self._orig_file)

        self._orig_news_file = whats_new.NEWS_FILE
        whats_new.NEWS_FILE = home / "NEWS.md"
        whats_new.NEWS_FILE.write_text(SAMPLE_NEWS, encoding="utf-8")
        self.addCleanup(
            setattr, whats_new, "NEWS_FILE", self._orig_news_file)

    def _dialog(self, **kwargs):
        return WhatsNewDialog(parent=None, **kwargs)

    def test_ok_with_checkbox_saves_hash(self):
        dlg = self._dialog(news_text="News", news_hash="abc123")
        # Titel + Checkbox-Text kommen aus locales/de.json
        self.assertEqual(dlg.windowTitle(), "Neu in llauncher")
        self.assertEqual(dlg.dont_show_again.text(), "Nicht mehr anzeigen")
        dlg.dont_show_again.setChecked(True)
        dlg._on_ok()
        config = storage.load_config()
        self.assertEqual(config.get("whatsnew_hash"), "abc123")

    def test_ok_without_checkbox_saves_nothing(self):
        dlg = self._dialog(news_text="News", news_hash="abc123")
        dlg.dont_show_again.setChecked(False)
        dlg._on_ok()
        config = storage.load_config()
        self.assertNotIn("whatsnew_hash", config)

    def test_maybe_show_returns_false_when_up_to_date(self):
        digest = news_file_hash()
        storage.save_config({"whatsnew_hash": digest})
        self.assertFalse(maybe_show_whats_new(parent=None))

    def test_maybe_show_returns_false_without_news(self):
        whats_new.NEWS_FILE.write_text("   \n", encoding="utf-8")
        self.assertFalse(maybe_show_whats_new(parent=None))

    def test_maybe_show_builds_dialog_when_news_is_new(self):
        shown = {}

        class FakeDialog(WhatsNewDialog):
            def __init__(self, parent=None, news_text="", news_hash=""):
                super().__init__(parent, news_text, news_hash)
                shown["text"] = news_text
                shown["hash"] = news_hash

            def exec(self):
                shown["executed"] = True
                return 0

        orig = whats_new.WhatsNewDialog
        whats_new.WhatsNewDialog = FakeDialog
        self.addCleanup(setattr, whats_new, "WhatsNewDialog", orig)
        self.assertTrue(maybe_show_whats_new(parent=None))
        self.assertTrue(shown.get("executed"))
        self.assertIn("deutsche Neuigkeit", shown["text"])
        self.assertEqual(shown["hash"], news_file_hash())

    def test_maybe_show_never_raises_on_broken_config(self):
        # Config-Datei muellsynde -> darf den Start nicht stoppen
        storage.CONFIG_FILE.write_text("{kein json", encoding="utf-8")
        # load_config wirft JSONDecodeError — maybe_show faengt es
        self.assertFalse(maybe_show_whats_new(parent=None))


if __name__ == "__main__":
    unittest.main()