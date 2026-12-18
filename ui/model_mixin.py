"""ModelMixin — Model-Scan, Model-Dropdown und mmproj-Validierung."""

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

from engines.gguf_utils import format_size
from engines.model_inspector import on_model_selected

class ModelMixin:
    """Model-Scan, Model-Dropdown und mmproj-Validierung."""

    def scan_model_files(self):
        """Manueller Security-Scan vorhandener Modell-Dateien.

        Gleiche Pipeline wie der Post-Download-Scan (GgufScanWorker +
        GgufScanResultDialog, Magic-Dispatch .gguf/.basalt) — der User waehlt
        hier nur die Dateien selbst statt neu heruntergeladene zu scannen.
        """
        from PyQt6.QtWidgets import QFileDialog
        start_dir = self.model_directory
        if not start_dir or not Path(start_dir).is_dir():
            start_dir = str(Path.home())
        files, _ = QFileDialog.getOpenFileNames(
            self, gettext("btn_scan_models"), start_dir,
            gettext("filter_model_files"))
        files = [f for f in files if f]
        if not files:
            return
        self._run_manual_model_scan(files)

    def _run_manual_model_scan(self, files: list):
        """Scan laufen lassen: modaler Fortschritt + Cancel, dann Verdict-Dialog.

        Busy-Loop mit processEvents (Pattern aus gguf_scan_dialog); das
        Ergebnis wird direkt vom Worker gelesen (worker.results) statt ueber
        finished_signal — ein queued-Signal-Race vermeiden.
        """
        from PyQt6.QtGui import QGuiApplication
        from PyQt6.QtWidgets import QProgressDialog
        try:
            from ui.gguf_scan_dialog import GgufScanWorker, GgufScanResultDialog
        except Exception as exc:
            QMessageBox.warning(self, gettext("scan_dialog_title"),
                                gettext("msg_scan_unavailable").format(error=str(exc)))
            return

        # Alten Scan-Worker erst abwarten (QThread-Lifecycle)
        old = getattr(self, "_manual_scan_worker", None)
        if old is not None and old.isRunning():
            old.cancel()
            old.wait(3000)

        total_files = len(files)
        prog = QProgressDialog(
            gettext("msg_scanning_model").format(
                index=1, total=total_files, file=Path(files[0]).name),
            gettext("btn_cancel"), 0, 100, self)
        prog.setWindowTitle(gettext("scan_dialog_title"))
        prog.setWindowModality(Qt.WindowModality.WindowModal)
        prog.setMinimumDuration(0)
        prog.setValue(0)

        worker = GgufScanWorker(files, parent=self)
        self._manual_scan_worker = worker

        def on_progress(payload):
            index, done, file_total = payload
            if file_total > 0:
                overall = (index + done / file_total) / total_files
            else:
                overall = index / total_files
            # Queued-Signale können nach Dialog-Zerstörung noch deliveryt
            # werden (z. B. Fenster geschlossen / Auto-Restart-Timer in
            # späterer Event-Loop) — dann ist prog ein gelöschter
            # C++-Zweig und setValue würde in einem Qt-Slot mit qFatal
            # aborten.
            try:
                prog.setValue(min(100, int(overall * 100)))
                if 0 <= index < total_files:
                    prog.setLabelText(gettext("msg_scanning_model").format(
                        index=index + 1, total=total_files,
                        file=Path(files[index]).name))
            except RuntimeError:
                pass  # Dialog bereits zerstört

        worker.progress.connect(on_progress)
        prog.canceled.connect(worker.cancel)
        worker.start()
        # Modal halten, bis der Worker fertig ist (busy loop keeps UI alive)
        while worker.isRunning():
            QGuiApplication.processEvents()
            time.sleep(0.01)
        prog.close()

        results = worker.results  # direkt vom Worker (kein Signal-Race)
        if results:
            dlg = GgufScanResultDialog(self, results,
                                       light_theme=self.light_theme)
            dlg.exec()
            order = {"CLEAN": 0, "INCOMPLETE": 1, "ERROR": 2, "SUSPICIOUS": 3, "MALICIOUS": 4}
            worst = max((r.verdict for r in results),
                        key=lambda v: order.get(v, 0))
            self.debug_text.append(gettext("msg_scan_done").format(
                count=len(results), verdict=worst))

    def find_models(self) -> list[Path]:
        models_dir = Path(self.model_directory)
        if not models_dir.exists():
            return []
        # .gguf (llama.cpp) und .basalt (Basalt-Engine) Modelldateien
        return [f for f in models_dir.iterdir() if f.suffix in (".gguf", ".basalt")]

    def update_model_dropdown(self):
        """Repopulate the model dropdown without triggering on_model_selected()."""
        self.model_combo.blockSignals(True)
        try:
            self.model_combo.clear()
            models = self.find_models()
            for model in models:
                # Get file size via stat (cheaper than full GGUF parse)
                try:
                    file_size = model.stat().st_size
                    size_str = f" ({format_size(file_size)})"
                except Exception:
                    size_str = ""
                # Display name + size, but only store the base name for presets
                display_text = f"{model.name}{size_str}"
                self.model_combo.addItem(display_text)
                # Store clean filename as user data (for preset saving/loading)
                self.model_combo.setItemData(self.model_combo.count() - 1, model.name, role=Qt.ItemDataRole.UserRole)
        finally:
            self.model_combo.blockSignals(False)

    def on_model_selected_from_index(self, idx: int):
        """Handle model selection by index to get clean filename from UserRole."""
        if idx < 0:
            return
        # Get clean filename from UserRole (not display text with size)
        model_name = self.model_combo.itemData(idx, role=Qt.ItemDataRole.UserRole)
        if not model_name:
            model_name = self.model_combo.currentText()
            # Fallback: strip size suffix if present
            if '(' in model_name:
                model_name = model_name.split('(')[0].strip()
        
        on_model_selected(self, model_name)

    def _update_mmproj_validation(self):
        """Validate mmproj path in mmproj_line.

        Missing file  -> text stays red until fixed.
        File restored -> brief green flash (500 ms), then back to normal.
        Empty field   -> normal appearance.
        """
        line = getattr(self, 'mmproj_line', None)
        if line is None:
            return
        text = line.text().strip()
        if not text:
            line.setProperty("mmproj_missing", False)
            line.setStyleSheet("")
            return
        if os.path.exists(text):
            if line.property("mmproj_missing"):
                # Was red, now fixed -> green flash, then back to normal
                line.setProperty("mmproj_missing", False)
                line.setStyleSheet("color: #4CAF50;")
                QTimer.singleShot(500, lambda: self._reset_mmproj_flash(line))
            # else: already valid, keep normal appearance
        else:
            line.setProperty("mmproj_missing", True)
            line.setStyleSheet("color: #ff4444;")

    def _reset_mmproj_flash(self, line):
        """End of green flash: back to normal if file still exists."""
        if line.property("mmproj_missing"):
            return  # became invalid meanwhile, red state wins
        if line.text().strip() and os.path.exists(line.text().strip()):
            line.setStyleSheet("")
