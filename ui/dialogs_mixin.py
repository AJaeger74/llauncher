"""DialogsMixin — Settings-, Fork-, Basalt- und HF-Download-Dialoge."""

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

from core.i18n import I18nManager
from ui.basalt_manager import BasaltManagerDialog
from ui.fork_manager import ForkManagerDialog
from ui.hf_download_dialog import HfDownloadDialog
from ui.settings_dialog import SettingsDialog


def build_restart_argv(executable=None, argv=None):
    """Baut die argv-Liste fuer den app-internen Neustart (z. B. nach
    Sprachwechsel in den Einstellungen).

    Das Skript-Argument (sys.argv[0]) MUSS erhalten bleiben:
    ``os.execlp(PY, PY, *argv)`` erzeugt einen Kindprozess mit
    ``argv = [interpreter, skript, ...]``. Faellt das Skript weg — etwa
    weil nur ``sys.argv[1:]`` uebergeben wird — startet Python ohne
    Skript (interaktiver Modus bzw. sofortiger Exit) und die GUI kommt
    nach dem Neustart nicht zurueck.
    """
    if executable is None:
        executable = sys.executable
    if argv is None:
        argv = sys.argv
    return [executable, *argv]


class DialogsMixin:
    """Settings-, Fork-, Basalt- und HF-Download-Dialoge."""

    def show_settings_dialog(self):
        """Show settings dialog for theme, language and launch commands."""
        # Get current config
        try:
            with open(Path.home() / ".llauncher" / "config.json", 'r') as f:
                import json
                config = json.load(f)
            use_light = config.get("theme") == "light"
            lang = config.get("language", "en")
            launch_cmd_start = config.get("launch_cmd_start", "")
            launch_cmd_finish = config.get("launch_cmd_finish", "")
            scan_on_download = config.get("scan_on_download", True)
        except Exception:
            use_light = False
            lang = "en"
            launch_cmd_start = ""
            launch_cmd_finish = ""
            scan_on_download = True
        
        def reload_language(new_lang):
                """Callback to reload language immediately."""
                from core.i18n import I18nManager, gettext
                I18nManager.get_instance().reload(new_lang)
                self.status_label.setText(gettext("status_ready"))
        
        dialog = SettingsDialog(self, use_light, lang,
                                launch_cmd_start=launch_cmd_start,
                                launch_cmd_finish=launch_cmd_finish,
                                scan_on_download=scan_on_download)
        if dialog.exec() == 1:  # QDialog.DialogCode.Accepted
            new_light, new_lang, cmd_start, cmd_finish, scan_on_download = dialog.get_settings()
            
            # Save settings to config
            try:
                with open(Path.home() / ".llauncher" / "config.json", 'r') as f:
                    config = json.load(f)
                config["theme"] = "light" if new_light else "dark"
                config["language"] = new_lang
                config["launch_cmd_start"] = cmd_start
                config["launch_cmd_finish"] = cmd_finish
                config["scan_on_download"] = scan_on_download
                with open(Path.home() / ".llauncher" / "config.json", 'w') as f:
                    json.dump(config, f, indent=2)
            except Exception:
                pass  # Config-Saving-Fehler ignoriert
            
            # Restart app if language changed (to load new language from config)
            if dialog.restart_on_language_change:
                self.close()
                # Skript-Argument (sys.argv[0]) mitnehmen — sonst startet
                # Python ohne Skript und die GUI kommt nach dem Restart
                # nicht zurueck (build_restart_argv). Form: execlp(PY, PY,
                # skript, args...) => Kind-sys.argv = [skript, args...].
                os.execlp(sys.executable, *build_restart_argv())
            
            # Apply theme
            self.apply_theme(new_light)
            
            # Save settings
            try:
                with open(Path.home() / ".llauncher" / "config.json", 'r') as f:
                    config = json.load(f)
                config["theme"] = "light" if new_light else "dark"
                config["language"] = new_lang
                config["launch_cmd_start"] = cmd_start
                config["launch_cmd_finish"] = cmd_finish
                with open(Path.home() / ".llauncher" / "config.json", 'w') as f:
                    json.dump(config, f, indent=2)
            except Exception:
                pass

    def show_fork_dialog(self):
        """Show fork manager dialog for cloning llama.cpp repos."""
        # Read current theme from config (same pattern as show_settings_dialog)
        try:
            with open(Path.home() / ".llauncher" / "config.json", 'r') as f:
                import json as _json
                config = _json.load(f)
            use_light = config.get("theme") == "light"
        except Exception:
            use_light = False

        dialog = ForkManagerDialog(parent=self, current_light_theme=use_light)
        dialog.exec()

    def show_basalt_dialog(self):
        """Show Basalt install/update dialog (clone+build / pull+build)."""
        # Read current theme from config (same pattern as show_fork_dialog)
        try:
            with open(Path.home() / ".llauncher" / "config.json", 'r') as f:
                import json as _json
                config = _json.load(f)
            use_light = config.get("theme") == "light"
        except Exception:
            use_light = False

        dialog = BasaltManagerDialog(parent=self, current_light_theme=use_light)
        dialog.exec()

    def show_hf_download_dialog(self):
        """Show Hugging Face download dialog."""
        try:
            with open(Path.home() / ".llauncher" / "config.json", 'r') as f:
                import json as _json
                config = _json.load(f)
            use_light = config.get("theme") == "light"
        except Exception:
            use_light = False

        dialog = HfDownloadDialog(parent=self, current_light_theme=use_light)
        dialog.exec()

    def _show_external_args_dialog(self, external_args, model_path=None):
        """Zeigt einen Dialog mit externen Parametern (nicht in APP verwaltet)."""
        from runtime.process_runner import show_external_args_dialog
        
        show_external_args_dialog(external_args, model_path, self)

    def _format_external_args_to_text(self, external_args):
        """Formatiert externe Parameter als Text für das Custom Commands Feld.
        
        Args:
            external_args: Dict mit externen Parametern (key=value oder key=True)
        """
        if not hasattr(self, 'custom_cmd_edit'):
            return
        
        lines = []
        for key, value in external_args.items():
            if value is True:
                # Boolean Flags ohne Wert
                lines.append(key)
            else:
                # Space-getrennt (kein Gleichheitszeichen)
                lines.append(f"{key} {value}")
        
        self.custom_cmd_edit.setText('\n'.join(lines))
