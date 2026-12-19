"""PresetConfigMixin — Preset- und Config speichern/laden/anwenden."""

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

from core.storage import apply_preset, load_config, load_presets, save_presets
from engines.gguf_utils import combo_is_not_found, exe_display_name, find_exe_by_name
from ui.preset_manager import show_preset_load_dialog, show_preset_save_dialog, show_preset_args as preset_show_args

class PresetConfigMixin:
    """Preset- und Config speichern/laden/anwenden."""

    def save_preset(self):
        result = show_preset_save_dialog(
            self,
            self.param_sliders,
            self.PARAM_DEFINITIONS,
            self.llama_cpp_path,
            self.model_directory,
            self.selected_model,
            self.mmproj_line,
        )
        
        if not result:
            return
            
        name, preset = result
        
        if not name or not preset:
            return
        
        # Speichern und Bestätigung
        presets = load_presets()
        presets[name] = preset
        save_presets(presets)

        QMessageBox.information(self, gettext("msg_preset_saved_title"), gettext("msg_preset_saved").format(name=name))

    def load_preset_dialog(self):
        name, preset = show_preset_load_dialog(
            self,
            self.param_sliders,
            self.PARAM_DEFINITIONS,
            self.llama_cpp_path,
            self.model_directory,
            self.selected_model,
            self.mmproj_line,
            self.exe_combo,
        )
        
        if not name:
            return
        
        # Preset anwenden und Kommandozeile anzeigen
        apply_preset(self, preset, name=name)
        self._current_preset = preset
        
        # Re-display VRAM estimate with new preset parameters
        if hasattr(self, '_model_info') and self._model_info:
            self._display_vram_estimate(self._model_info)
        
        preset_show_args(
            self,
            self.debug_text,
            name,
            preset,
            self.param_sliders,
            self.PARAM_DEFINITIONS,
            self.llama_cpp_path,
            self.model_directory,
            self.selected_model,
            self.mmproj_line,
            self.exe_combo,
        )
        
              # Cache-Type Optionen nach Preset-Anwendung aktualisieren
        selected_exec = preset.get("selected_exe") or preset.get("selected_executable")
        if selected_exec:
            exe_full_path = Path(selected_exec)
            # Wenn nicht absolut, mit llama_cpp_path kombinieren
            if not exe_full_path.is_absolute():
                exe_full_path = Path(self.llama_cpp_path) / exe_full_path
            self.update_cache_type_options(str(exe_full_path))
        elif hasattr(self, 'exe_combo'):
            # Fallback: aktuelles exe_combo für alte Presets ohne selected_exe
            exe_name = exe_display_name(self.exe_combo.currentText()).strip()
            if exe_name and not combo_is_not_found(self.exe_combo):
                exe_full_path = str(Path(self.llama_cpp_path) / exe_name)
                self.update_cache_type_options(exe_full_path)

    def load_config(self):
        config = load_config()
        if config:
            exe_path = config.get("llama_cpp_path")
            model_dir = config.get("model_directory")
            selected_model = config.get("selected_model")
            # Backward Compatibility: sowohl alte als auch neue Key unterstützen
            selected_exec = config.get("selected_executable") or config.get("selected_exe")
            
            # Theme loading
            self.light_theme = config.get("theme") == "light"
            
            if exe_path and Path(exe_path).exists():
                self.llama_cpp_path = exe_path
                self.exe_line.setText(exe_path)

            if model_dir and Path(model_dir).exists():
                self.model_directory = model_dir
                self.debug_text.append(t("msg_model_dir_loaded", model_dir=model_dir))
                self.model_line.setText(model_dir)
            if selected_exec:
                # Extrahiere nur den Dateinamen aus dem vollen Pfad für den Vergleich
                exe_filename = Path(selected_exec).name
                idx = find_exe_by_name(self.exe_combo, exe_filename)
                if idx >= 0:
                    self.exe_combo.setCurrentIndex(idx)
                    # Cache-Type Optionen direkt aktualisieren (Signal vielleicht nicht ausgelöst)
                    exe_full_path = str(Path(self.llama_cpp_path) / exe_filename)
                    self.debug_text.append(f"=== Config-Load: Binary {exe_filename!r} ===")
                    self.debug_text.append(f"{gettext('debug_path')} {exe_full_path}")
                    self.update_cache_type_options(exe_full_path)

            if selected_model:
                self.selected_model = selected_model

            basalt_path = config.get("basalt_path")
            if basalt_path:
                self.basalt_path = basalt_path
        
        # Parameter-Panel an das gespeicherte Modell anpassen (Labels +
        # Sichtbarkeit; selected_model wurde oben direkt gesetzt —
        # on_model_selected() feuert beim Config-Load nicht) + KV-Combo
        # fuellen (Basalt-Modus)
        from engines.command_builder import update_engine_param_ui, update_basalt_kv_options
        update_engine_param_ui(self)
        update_basalt_kv_options(self)

    def apply_presets(self):
        presets = load_presets()
        if presets:
            last_preset_name = list(presets.keys())[-1]
            last_preset = presets[last_preset_name]
            apply_preset(self, last_preset, name=last_preset_name)
            self._current_preset = last_preset
            
            # Cache-Type Optionen nach Preset-Anwendung aktualisieren
            selected_exec = last_preset.get("selected_exe") or last_preset.get("selected_executable")
            if selected_exec:
                exe_full_path = Path(self.llama_cpp_path) / selected_exec
                if not exe_full_path.exists():
                    # Absoluter Pfad aus dem Preset (altes Format)
                    exe_full_path = Path(selected_exec)
                self.debug_text.append(f"=== Preset-Apply: Binary {selected_exec!r} ===")
                self.update_cache_type_options(str(exe_full_path))

    def _update_vram_estimate_from_preset(self, preset: dict) -> None:
        """Update live VRAM estimate using the same logic as headless --estimatevram.

        

        Builds a minimal preset‑like dict from the current UI state and feeds it

        to ``estimate_vram_from_preset`` (the shared function that ``--estimatevram``

        uses). The resulting numbers are then written into the debug text widget

        so the live GUI shows exactly the same value that the headless command
        prints.

        """
        try:
            from engines.gguf_utils import estimate_vram_from_preset
            vram = estimate_vram_from_preset(preset)
        except Exception as e:  # pragma: no cover – defensive fallback
            self.debug_text.append(f"[estimate] Error: {e}\n")
            return
        estimated_gb = vram["total_vram_mb"] / 1024
        self.debug_text.append(f"  ┃ {t('debug_vram_section')} {estimated_gb:.2f} GB ({vram['total_vram_mb']:.0f} MB)\n")
