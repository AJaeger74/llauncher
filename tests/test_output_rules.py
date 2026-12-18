#!/usr/bin/env python3
"""Tests für die Debug-Output-Regeln (output_rules.py) und deren
Verdrahtung im llauncher-Hauptfenster.

Lauf: python3 -m unittest tests.test_output_rules -v
(headless: QT_QPA_PLATFORM=offscreen wird gesetzt)
"""

import sys
from pathlib import Path

# Make repo-root modules importable when tests run from tests/ directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from runtime.output_rules import OUTPUT_RULES, match_output_rule


class TestOutputRules(unittest.TestCase):
    """Reine Matcher-Tests — ohne Qt."""

    IMAGE_ENCODER_LINE = (
        "[server] error: the image encoder warm-up: out of device memory"
    )

    def test_image_encoder_oom_matches_restart(self):
        self.assertEqual(
            match_output_rule(self.IMAGE_ENCODER_LINE), "restart")

    def test_case_insensitive(self):
        line = "The Image Encoder Warm-Up: Out Of Device Memory"
        self.assertEqual(match_output_rule(line), "restart")

    def test_flexible_spacing(self):
        line = "image encoder warm-up:  out   of   device memory"
        self.assertEqual(match_output_rule(line), "restart")

    def test_unrelated_line_does_not_match(self):
        self.assertIsNone(match_output_rule("loading model ... done"))
        self.assertIsNone(match_output_rule(""))

    def test_rules_structure(self):
        """Jede Regel ist (compiliertes Pattern, Aktions-String)."""
        self.assertTrue(OUTPUT_RULES, "mindestens eine Regel erwartet")
        for pattern, action in OUTPUT_RULES:
            self.assertTrue(hasattr(pattern, "search"),
                            f"Pattern {pattern!r} ist nicht compilert")
            self.assertIsInstance(action, str)


class TestWindowWiring(unittest.TestCase):
    """Headless-Konstruktion des Fensters + Rule-Verdrahtung."""

    def test_window_has_rule_methods_and_guard(self):
        from PyQt6.QtWidgets import QApplication
        from core.i18n import I18nManager
        I18nManager.get_instance().load_language('de')
        from llauncher import llauncher

        app = QApplication.instance() or QApplication([])
        window = llauncher()
        try:
            for name in ('_check_output_rules', '_schedule_auto_restart',
                         '_perform_auto_restart'):
                self.assertTrue(callable(getattr(window, name, None)),
                                f"{name} fehlt am Hauptfenster")

            # Unkritische Zeile: kein Trigger, kein Guard.
            window._check_output_rules("listening on http://127.0.0.1:8080")
            self.assertFalse(getattr(window, '_auto_restarting', False))

            # Treffer-Zeile: Guard setzen (Der Timer selbst feuert erst in
            # der Event-Loop — hier bewusst nicht processEvents(), damit
            # kein echter Server-Start/Testdialog ausgelöst wird).
            window._check_output_rules(
                "[server] error: the image encoder warm-up: "
                "out of device memory")
            self.assertTrue(window._auto_restarting,
                            "Treffer hat _auto_restarting nicht gesetzt")

            # Zweiter Treffer während laufendem Guard: kein Doppel-Trigger
            # (Flag bleibt True, Reason unverändert).
            reason_before = window._auto_restart_reason
            window._check_output_rules(
                "[server] error: the image encoder warm-up: "
                "out of device memory (again)")
            self.assertTrue(window._auto_restarting)
            self.assertEqual(window._auto_restart_reason, reason_before)
        finally:
            window.close()
            app.processEvents()


if __name__ == '__main__':
    unittest.main()