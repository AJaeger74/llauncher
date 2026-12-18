"""ServerLogMixin — Server-Log-Tailer, Output-Regeln und Auto-Restart."""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal, QEvent, QDate, QTime
from PyQt6.QtGui import QFont, QTextDocument, QIcon, QColor
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QFrame, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPushButton, QScrollArea, QPlainTextEdit, QSlider, QTextEdit, QVBoxLayout, QWidget,
    QTableWidget, QHeaderView, QSplitter,
)

from core.i18n import gettext, translatable, t

from runtime.output_rules import match_output_rule

class ServerLogMixin:
    """Server-Log-Tailer, Output-Regeln und Auto-Restart."""

    def _stop_server_log_tailer(self):
        """Stop the external server-log tailer if it is running."""
        tailer = self._server_log_tailer
        self._server_log_tailer = None
        self._server_log_tailer_pid = None
        if tailer is not None:
            tailer.stop()
            # The loop wakes within one poll interval; terminate() would
            # kill a Python thread mid-decode, so just report a straggler.
            if not tailer.wait(2000):
                sys.stderr.write("[server.log] tailer did not stop in time\n")

    def _on_server_log_line(self, line: str):
        """Debug-console sink for the adopted server's log tailer."""
        debug = getattr(self, 'debug_text', None)
        if debug is not None:
            debug.append(line)
        # Regelbasierte Output-Aktionen auch für adoptierte Server
        # (gleiche Regeln wie beim eigenen Prozess, output_rules.py).
        self._check_output_rules(line)

    def _check_output_rules(self, line: str):
        """Prüft eine Output-Zeile gegen die Regeln aus output_rules.py
        und löst bei Treffer die zugeordnete Aktion aus.

        Läuft im GUI-Thread (beide Output-Slots — on_output des eigenen
        ProcessRunner und der ServerLogTailer adoptierter Server — sind
        GUI-Thread-Empfänger), поэтому UI-Zugriffe sind hier sicher.
        """
        action = match_output_rule(line)
        if action == "restart":
            self._schedule_auto_restart(line)

    def _schedule_auto_restart(self, line: str):
        """Auto-Restart (Stop + Start) nach einem Output-Regel-Treffer.

        Kleiner Verzug, damit die laufende Log-Flut zuerst im Debug-Text
        landet. Die Guard-Flag verhindert Mehrfach-Restarts, solange ein
        Neustart läuft; zurückgesetzt wird sie beim nächsten Start in
        toggle_process (plus Sicherheits-Timer in _perform_auto_restart).
        """
        if getattr(self, '_auto_restarting', False):
            return
        self._auto_restarting = True
        self._auto_restart_reason = line
        QTimer.singleShot(100, self._perform_auto_restart)

    def _perform_auto_restart(self):
        """Führt den durch eine Output-Regel ausgelösten Neustart aus:
        laufenden Server stoppen, dann neu starten (toggle_process
        übernimmt beide Fälle — eigener Prozess und adoptierter
        externer Server)."""
        reason = getattr(self, '_auto_restart_reason', '')
        debug = getattr(self, 'debug_text', None)
        if debug is not None:
            debug.append(gettext("msg_auto_restart_rule"))
            if reason:
                debug.append(f"  Trigger: {reason}")
        runner = getattr(self, 'runner', None)
        running = (runner is not None and runner.isRunning()) \
            or bool(getattr(self, 'external_runner_pid', None))
        try:
            if running:
                self.toggle_process(manual=True)   # stoppt den laufenden Server
            self.toggle_process(manual=True)       # startet ihn neu
        finally:
            # Sicherheitsnetz: Guard zurücksetzen, falls der Neustart
            # hängt — sonst würden spätere Treffer blockiert.
            QTimer.singleShot(600000, lambda: setattr(self, '_auto_restarting', False))

    def _manage_server_log_tailer(self):
        """Show ~/.llauncher/server.log in the debug output for an adopted server.

        After a GUI restart the previously started Basalt/llama-server keeps
        running (detached) and keeps logging to server.log, but only the
        internal ProcessRunner tails that file — so the debug output stayed
        empty. When check_existing_process() adopts an external server and a
        server process currently holds the log open, a ServerLogTailer
        replays its recent content and follows it live. The internal runner
        owns the log while it runs (it truncates the file on start), so the
        tailer is only for the adopted-external case.
        """
        from runtime.process_inspector import find_log_holder
        from runtime.process_runner import ServerLogTailer

        runner = getattr(self, 'runner', None)
        if runner is not None and runner.isRunning():
            self._stop_server_log_tailer()
            self._log_no_holder_pid = None
            return

        pid = getattr(self, 'external_runner_pid', None)
        if pid is None:
            self._stop_server_log_tailer()
            self._log_no_holder_pid = None
            return

        tailer = self._server_log_tailer
        if tailer is not None and tailer.isRunning():
            if self._server_log_tailer_pid == pid:
                return  # already tailing this server's log
            self._stop_server_log_tailer()  # adopted pid changed underneath us
        elif self._log_no_holder_pid == pid:
            return  # known for this pid: nobody holds the log open

        log_path = Path.home() / ".llauncher" / "server.log"
        holder = find_log_holder(log_path)
        if holder is None:
            # No Basalt/llama-server process keeps the log open (e.g. the
            # server was started manually in a terminal) — nothing to show.
            self._log_no_holder_pid = pid
            return

        self._log_no_holder_pid = None
        tailer = ServerLogTailer(log_path)
        tailer.output_signal.connect(self._on_server_log_line)
        self._server_log_tailer = tailer
        self._server_log_tailer_pid = pid
        debug = getattr(self, 'debug_text', None)
        if debug is not None:
            debug.append(f"--- server.log (PID {holder}) ---")
        tailer.start()
