#!/usr/bin/env python3
"""Regressionstests fuer den Neustart nach Sprachwechsel (Einstellungen).

Bug: show_settings_dialog restartete die App mit
    os.execlp(sys.executable, sys.executable, *sys.argv[1:])
— das Skript-Argument (sys.argv[0]) fiel weg. Der restartete Prozess
startete Python ohne Skript (REPL bzw. sofortiger Exit), die GUI kam
nicht zurueck = "Absturz" bei jedem Sprachwechsel.

Fix: build_restart_argv() haelt [executable, skript, args...] und der
Aufruf ist os.execlp(sys.executable, *build_restart_argv()), was dem
Kind sys.argv = [skript, args...] gibt.

Lauf: python3 -m unittest tests.test_settings_restart -v
(headless: QT_QPA_PLATFORM=offscreen)
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# Repo-Wurzel importierbar machen, wenn Tests direkt aus tests/ laufen
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ui.dialogs_mixin import DialogsMixin, build_restart_argv


class _FakeWindow(DialogsMixin):
    """Minimales Fenster fuer show_settings_dialog (kein volles llauncher)."""

    def __init__(self):
        self.closed = False
        self.themed = None

    def close(self):
        self.closed = True

    def apply_theme(self, use_light):
        self.themed = use_light


class _FakeSettingsDialog:
    """SettingsDialog-Ersatz: Sprache wurde gewechselt, Speichern OK."""

    def __init__(self, parent=None, current_light_theme=False,
                 current_language="en", launch_cmd_start="",
                 launch_cmd_finish="", scan_on_download=True):
        self.restart_on_language_change = True

    def exec(self):
        return 1  # QDialog.DialogCode.Accepted

    def get_settings(self):
        # (light_mode, lang, cmd_start, cmd_finish, scan_on_download)
        return (False, "de", "", "", True)


class TestBuildRestartArgv(unittest.TestCase):
    """Reine Helper-Tests — ohne Qt, ohne Dateisystem."""

    def test_script_argument_is_preserved(self):
        argv = build_restart_argv("/usr/bin/python3",
                                  ["llauncher.py", "--preset", "foo"])
        self.assertEqual(argv,
                         ["/usr/bin/python3", "llauncher.py",
                          "--preset", "foo"])

    def test_defaults_use_current_process(self):
        old_argv = sys.argv
        sys.argv = ["llauncher.py", "--preset", "x"]
        try:
            argv = build_restart_argv()
        finally:
            sys.argv = old_argv
        self.assertEqual(argv[0], sys.executable)
        self.assertEqual(argv[1:], ["llauncher.py", "--preset", "x"])

    def test_no_extra_args_still_has_script(self):
        # Der eigentliche Bug: sys.argv[1:] ist leer -> Skript muessen
        # trotzdem Interpreter + Skript im argv stehen.
        argv = build_restart_argv("/py", ["llauncher.py"])
        self.assertEqual(argv, ["/py", "llauncher.py"])
        self.assertTrue(any(a.endswith(".py") for a in argv[1:]),
                        "Skript-Argument fehlt im Restart-argv")


class TestShowSettingsRestart(unittest.TestCase):
    """show_settings_dialog: execlp-Aufruf mit Skript-Argument abfangen."""

    def test_restart_call_includes_script(self):
        with tempfile.TemporaryDirectory(prefix="llauncher-langrestart-") \
                as tmp:
            (Path(tmp) / ".llauncher").mkdir(parents=True, exist_ok=True)
            old_argv = sys.argv
            sys.argv = ["llauncher.py", "--preset", "foo"]
            try:
                with patch.object(Path, "home", return_value=Path(tmp)), \
                        patch("ui.dialogs_mixin.SettingsDialog",
                              _FakeSettingsDialog), \
                        patch("os.execlp") as mock_execlp:
                    win = _FakeWindow()
                    win.show_settings_dialog()
            finally:
                sys.argv = old_argv

        # execlp wurde genau einmal aufgerufen (Language-Change-Restart)
        mock_execlp.assert_called_once()
        call_args = mock_execlp.call_args[0]
        # Form: execlp(PY, PY, skript, args...) — Kind-sys.argv wird
        # [skript, args...] sein (Interpreter als argv[0] consumption).
        self.assertEqual(call_args[0], sys.executable)
        self.assertEqual(call_args[1], sys.executable)
        self.assertEqual(list(call_args[2:]),
                         ["llauncher.py", "--preset", "foo"],
                         "Restart-argv verliert Skript oder Argumente")
        # Fenster wurde geschlossen + Theme angewendet (Restliche Pfade OK)
        self.assertTrue(win.closed)
        self.assertFalse(win.themed)  # light_mode=False aus Fake

    def test_restart_argv_shape_matches_child_sys_argv(self):
        """Die execlp-Form erzeugte exakt das Kind-sys.argv, das der
        empirische Probe-Test (llauncher_mini.py, Form A) bestaetigt hat:
        execlp(PY, PY, skript, args) -> Kind sys.argv = [skript, args]."""
        argv = build_restart_argv(sys.executable,
                                  ["llauncher.py", "--preset", "foo"])
        # os.execlp(sys.executable, *argv) => Kind-OS-argv = argv
        # => Kind sys.argv = argv[1:] = [skript, args...]
        child_sys_argv = argv[1:]
        self.assertEqual(child_sys_argv,
                         ["llauncher.py", "--preset", "foo"])
        self.assertTrue(child_sys_argv[0].endswith(".py"))


if __name__ == "__main__":
    unittest.main()