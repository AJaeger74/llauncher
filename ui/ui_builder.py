#!/usr/bin/env python3
"""
ui_builder – UI-Setup für llauncher

Extrahiert init_ui() aus llauncher.py zur besseren Wartbarkeit.
Baute alle Layouts, Sliders, Buttons und Labels auf.
"""

import json
import os
from pathlib import Path
from typing import Optional


def _get_git_branch():
    """Detect current git branch name from .git/HEAD, fallback to 'main'."""
    try:
        git_dir = Path(__file__).resolve().parent.parent / ".git"  # .git liegt in der Repo-Wurzel
        if git_dir.is_file():
            with open(git_dir) as f:
                ref = f.read().strip()  # e.g. "ref: refs/heads/my-branch"
                ref_path = ref.split(" ", 1)[-1]
                head_file = git_dir.parent / ref_path
        else:
            head_file = git_dir / "HEAD"
        with open(head_file) as f:
            ref = f.read().strip()
        if ref.startswith("ref: refs/heads/"):
            return ref.split("refs/heads/")[-1]
    except Exception:
        pass
    return "main"


# ========== THEME STYLES ==========
DARK_THEME = """
QMainWindow { background-color: #2d2d2d; }
QDialog { background-color: #2d2d2d; }
QFrame#PathsFrame { background-color: #3a3a3a; padding: 10px; border-radius: 5px; }
QLabel#StatusLabel { color: #0078d7; font-weight: bold; padding: 10px; min-width: 200px; }
QLabel#StatsLabel { color: #cccccc; padding: 10px; }
QPushButton { background-color: #0078d7; color: white; padding: 10px; border-radius: 3px; }
QPushButton:hover { background-color: #006cc1; }
QPushButton#StopButton { background-color: #ff6600; }
QPushButton#StopButton:hover { background-color: #e65c00; }
QComboBox, QLineEdit { padding: 5px; border-radius: 3px; background-color: #444; color: white; }
QTextEdit { background-color: #1a1a1a; color: #cccccc; }
QScrollArea { background-color: #1e1e1e; border: none; }
"""

LIGHT_THEME = """
QMainWindow { background-color: #f5f5f5; }
QDialog { background-color: #ffffff; }
QFrame#PathsFrame { background-color: #ffffff; padding: 10px; border-radius: 5px; }
QLabel#StatusLabel { color: #0078d7; font-weight: bold; padding: 10px; min-width: 200px; }
QLabel#StatsLabel { color: #333333; padding: 10px; }
QLabel { color: #333333; }
QPushButton { background-color: #0078d7; color: white; padding: 10px; border-radius: 3px; }
QPushButton:hover { background-color: #006cc1; }
QPushButton#StopButton { background-color: #cc5200; }
QPushButton#StopButton:hover { background-color: #b34700; }
QComboBox, QLineEdit { padding: 5px; border-radius: 3px; background-color: #ffffff; color: #333333; border: 1px solid #cccccc; }
QTextEdit { background-color: #ffffff; color: #333333; }
QScrollArea { background-color: #ffffff; border: none; }
"""

# Import i18n gettext function
try:
    from core.i18n import I18nManager, gettext
except ImportError:
    def gettext(key):
        return key

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
    QFormLayout, QFrame, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPushButton, QProgressBar, QScrollArea, QPlainTextEdit, QSlider,
    QTextEdit, QVBoxLayout, QWidget, QTableWidget, QHeaderView, QSplitter,
    QCheckBox,
)

from PyQt6.QtWidgets import QScrollBar


import html as _html
import re as _re

# Terminal-like log colors (llama.cpp severity scheme, tuned for dark theme)
_LOG_COLORS = {
    "error": "#ff6b6b",    # red    — E / errors / failed
    "warn":  "#e5c07b",    # yellow — W / warnings / ⚠
    "info":  None,         # default foreground — I
    "debug": "#7f8c8d",    # gray   — D / internal chatter
    "ok":    "#98c379",    # green  — listening / idle / ✓
    "tag":   "#56b6c2",    # cyan   — command line, [FORK]/[PULL]
}

_SEVERITY_RE = _re.compile(r"^\s*\d+(?:[:.]\d+)*\s+([DIWE])\s")  # e.g. "19:42:53.123 I srv ..."
_ERROR_RE = _re.compile(r"\b(error|failed|exception|traceback)\b", _re.I)
_WARN_RE = _re.compile(r"\b(warn(?:ing)?)\b|\bWARN\b|⚠", _re.I)
_OK_RE = _re.compile(r"listening on |all slots are idle|loaded|✓|⚡")
_DEBUG_RE = _re.compile(r"^ggml_|^common_|slot (print|update)|^ *\"", _re.I)


def classify_log_line(text: str):
    """Map a log line to a color key, mirroring terminal coloring."""
    if text.startswith(("─", "━")) or text.strip() == "":
        return "debug"
    if text.startswith(("[FORK]", "[PULL]")):
        return "tag"
    m = _SEVERITY_RE.match(text)
    if m:
        sev = m.group(1)
        if sev == "E":
            return "error"
        if sev == "W":
            return "warn"
        if sev == "D":
            return "debug"
        # I: still highlight obvious errors inside info lines
        if _ERROR_RE.search(text):
            return "error"
        if _OK_RE.search(text):
            return "ok"
        return "info"
    if _ERROR_RE.search(text):
        return "error"
    if _WARN_RE.search(text):
        return "warn"
    if _OK_RE.search(text):
        return "ok"
    if _DEBUG_RE.search(text):
        return "debug"
    return None  # default


class AutoFollowTextEdit(QTextEdit):
    """QTextEdit that auto-scrolls to bottom when autofollow checkbox is checked.

    Colors appended lines like a terminal (severity-based, llama.cpp style).
    """

    def append(self, text: str) -> None:
        # Always append via HTML: mixing plain-text and HTML appends on Qt
        # leaks the previous paragraph's char format into later plain-text
        # appends (e.g. a yellow line keeps coloring everything after it).
        key = classify_log_line(text)
        color = _LOG_COLORS.get(key) if key else None
        if color:
            inner = f'<span style="color:{color}">{_html.escape(text)}</span>'
        else:
            inner = _html.escape(text)
        super().append(f'<div style="white-space:pre-wrap">{inner}</div>')
        self._check_autofollow()

    def insertPlainText(self, text: str) -> None:
        super().insertPlainText(text)
        self._check_autofollow()

    def _check_autofollow(self) -> None:
        """Scroll to bottom if autofollow checkbox is checked."""
        if hasattr(self, '_autofollow_checkbox') and self._autofollow_checkbox.isChecked():
            scrollbar = self.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())


from engines.gguf_utils import get_cpu_count, combo_is_not_found, exe_display_name, find_exe_by_name
from core.storage import load_config, apply_preset, load_benchmarks
from runtime.gpu_monitor import GPUMonitor, update_gpu_display
from ui.float_slider_sync import create_float_slider, create_int_slider


def build_llauncher_ui(window):
    """
    Baut das komplette UI für llauncher.
    
    Args:
        window: llauncher QMainWindow Instance (wird modifiziert)
    """
    # Grund-Setup
    window.setWindowTitle(f"llauncher {window.VERSION} ({_get_git_branch()})")
    window.setMinimumSize(1000, 800)

    central_widget = QWidget()
    window.setCentralWidget(central_widget)
    main_layout = QVBoxLayout(central_widget)
    main_layout.setSpacing(10)
    main_layout.setContentsMargins(10, 10, 10, 10)

    # Hauptbereich: Linke Spalte (Pfade + Parameter) und Rechte Spalte (Debug Output)
    splitter = QSplitter(Qt.Orientation.Horizontal)
    
    # Splitter als Attribut speichern für späteren Zugriff
    window.splitter = splitter
    
    # ========== LINKE SPALTE ==========
    left_col = QWidget()
    left_layout = QVBoxLayout(left_col)
    left_layout.setSpacing(10)

  # Pfade Section
    paths_frame = QFrame()
    paths_frame.setObjectName("PathsFrame")
    paths_layout = QFormLayout(paths_frame)
    
    window.exe_line = QLineEdit(window.llama_cpp_path)
    window.exe_line.setReadOnly(True)
    browse_exe_btn = QPushButton(gettext("btn_browse_exe"))
    browse_exe_btn.clicked.connect(window.browse_llama_dir)
    
    exe_row = QWidget()
    exe_row_layout = QHBoxLayout(exe_row)
    exe_row_layout.addWidget(window.exe_line)
    exe_row_layout.addWidget(browse_exe_btn)
    
    window.model_line = QLineEdit(window.model_directory)
    window.model_line.setReadOnly(True)
    browse_model_btn = QPushButton(gettext("btn_browse_model"))
    browse_model_btn.clicked.connect(window.browse_model_dir)
    
    model_row = QWidget()
    model_row_layout = QHBoxLayout(model_row)
    model_row_layout.addWidget(window.model_line)
    model_row_layout.addWidget(browse_model_btn)
    
    model_label = QLabel(gettext("lbl_models_label"))
    model_label.setAlignment(Qt.AlignmentFlag.AlignVCenter)
    model_label.setStyleSheet("margin-top: 8px;")
    
    # Header für Executable-Pfad-Zeile (eigener Key statt lbl_exe_label)
    exe_path_header = QLabel(gettext("lbl_exe_directory"))
    exe_path_header.setAlignment(Qt.AlignmentFlag.AlignVCenter)
    exe_path_header.setStyleSheet("margin-top: 8px;")
    # Referenz fürs Engine-switching (command_builder.update_engine_param_ui):
    # im Basalt-Modus wird der Header auf "Basalt directory" umgeschaltet.
    window.exe_dir_header = exe_path_header
    
    paths_layout.addRow(exe_path_header, exe_row)
    paths_layout.addRow(model_label, model_row)
    
    window.exe_combo = QComboBox()
    # find_executables() wird später bei apply_presets() aufgerufen
    window.exe_combo.currentTextChanged.connect(window.on_exe_changed)
    
    window.model_combo = QComboBox()
    window.update_model_dropdown()
    window.model_combo.activated.connect(lambda idx: window.on_model_selected_from_index(idx))
    
    window.mmproj_line = QLineEdit()
    window.mmproj_line.setPlaceholderText(gettext("placeholder_mmproj"))
    window.mmproj_line.textChanged.connect(window._update_mmproj_validation)
    
    paths_layout.addRow(gettext("lbl_exe_select"), window.exe_combo)
    paths_layout.addRow(gettext("lbl_model_select"), window.model_combo)
    paths_layout.addRow(gettext("lbl_mmproj_vision"), window.mmproj_line)
    
    left_layout.addWidget(paths_frame)
 
  # Parameter Sliders Section
    params_scroll = QScrollArea()
    params_scroll.setWidgetResizable(True)
    # Background set dynamically in apply_theme() - hardcoded here removed
    
    params_widget = QWidget()
    window.params_widget = params_widget  # Save reference for theme updates
    params_layout = QFormLayout(params_widget)
    params_layout.setSpacing(8)
    params_layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
    params_layout.setHorizontalSpacing(12)

    window.param_sliders = {}
    # Widget-Referenzen pro Parameter-Zeile fuer die Engine-Umschaltung
    # (command_builder.update_engine_param_ui blendet llama.cpp-only-Zeilen
    # im Basalt-Modus aus): {"label": Label-Widget, "field": Feld-Widget}.
    window.param_row_widgets = {}
    # Build-Reihenfolge: Basalt-eigene Zeilen (BASELT_PARAM_DEFINITIONS)
    # werden über "insert_after" hinter den jeweiligen llama.cpp-Key
    # verankert (--kv hinter Context Size, --max-running an die Position
    # der -np-Zeile). Im Basalt-Modus liegen die ausgeblendeten
    # llama.cpp-only-Zeilen dazwischen — sichtbar steht --max-running so
    # zwischen KV Cache und Temperature; im llama.cpp-Modus sind alle
    # Basalt-Zeilen unsichtbar. Die --kv-Optionen füllt
    # command_builder.update_basalt_kv_options() dynamisch aus dem
    # Basalt-Binary-`--help`; config["options"] ist die Fallback-Liste.
    from core.params import BASELT_PARAM_DEFINITIONS
    basalt_rows_by_anchor = {}
    for basalt_key, basalt_config in BASELT_PARAM_DEFINITIONS.items():
        anchor = basalt_config.get("insert_after", "-c")
        basalt_rows_by_anchor.setdefault(anchor, []).append(basalt_key)
    build_order = {}
    for param_key, config in window.PARAM_DEFINITIONS.items():
        build_order[param_key] = config
        for basalt_key in basalt_rows_by_anchor.get(param_key, ()):
            build_order[basalt_key] = BASELT_PARAM_DEFINITIONS[basalt_key]
    # Sicherheitsnetz: Anker nicht gefunden (Key umbenannt/entfernt) ->
    # Basalt-Zeile ans Ende hängen statt sie zu verlieren.
    for basalt_key, basalt_config in BASELT_PARAM_DEFINITIONS.items():
        if basalt_key not in build_order:
            build_order[basalt_key] = basalt_config
    for param_key, config in build_order.items():
        if config.get("type") == "float_slider":
            # Float-Slider: Ausgelagert nach float_slider_sync.py
            row_widget, slider_dict = create_float_slider(param_key, config)
            
            # Sync mit Debug-Output
            slider_dict["slider"].valueChanged.connect(window.on_param_changed)
            slider_dict["edit"].textChanged.connect(window.on_param_changed)
            
            # Übersetztes Label verwenden (label_key aus JSON resolve via gettext)
            label_text = gettext(config.get("label_key", config.get("label", param_key)))
            label = QLabel(f"{label_text} ({param_key})")
            label.setAlignment(Qt.AlignmentFlag.AlignVCenter)
            label.setStyleSheet("margin-top: 4px;")
            # Tooltip via tooltip_key übersetzen
            tooltip_key = config.get("tooltip_key")
            if tooltip_key:
                label.setToolTip(gettext(tooltip_key))
            
            params_layout.addRow(label, row_widget)
            window.param_sliders[param_key] = slider_dict
            window.param_row_widgets[param_key] = {"label": label, "field": row_widget}
            
        elif config.get("type") == "combo":
            # ComboBox für String-Optionen (cache-type-k/v, flash-attn,
            # Basalt-KV --kv)
            combo = QComboBox()
            for opt in config["options"]:
                combo.addItem(opt)
            # Default-Wert finden und auswählen
            default_idx = combo.findText(config["default"])
            if default_idx >= 0:
                combo.setCurrentIndex(default_idx)
            combo.setFixedHeight(30)
            
           # Debug-Output live aktualisieren wenn Auswahl geändert wird
            combo.currentTextChanged.connect(window.on_param_changed)
            
            # Übersetztes Label verwenden (label_key aus JSON resolve via gettext)
            label_text = gettext(config.get("label_key", config.get("label", param_key)))
            label = QLabel(f"{label_text} ({param_key})")
            label.setAlignment(Qt.AlignmentFlag.AlignVCenter)
            # Tooltip via tooltip_key übersetzen
            tooltip_key = config.get("tooltip_key")
            if tooltip_key:
                label.setToolTip(gettext(tooltip_key))

            if param_key in BASELT_PARAM_DEFINITIONS:
                # Basalt-eigene Zeile: Combo in einen Wrapper legen wie die
                # Slider-Zeilen (_create_slider_row: QWidget + QHBoxLayout
                # ohne explizite Margins -> Style-Default-Margin 9px).
                # Nackte Combos sassen 9px weiter links an der Spaltkante —
                # damit die linke Kante mit Context Size/Temperature & Co.
                # bündig ist, bekommt das Feld denselben Wrapper.
                row_widget = QWidget()
                row_layout = QHBoxLayout(row_widget)
                row_layout.addWidget(combo)
                field_widget = row_widget
            else:
                field_widget = combo

            params_layout.addRow(label, field_widget)
            window.param_sliders[param_key] = {"combo": combo}
            window.param_row_widgets[param_key] = {"label": label, "field": field_widget}
        
        elif config.get("type") == "text_input":
            # Einfaches Textfeld (z.B. --host)
            text_edit = QLineEdit()
            text_edit.setText(config["default"])
            text_edit.setFixedHeight(30)
            
           # Debug-Output live aktualisieren wenn Text geändert wird
            text_edit.textChanged.connect(window.on_param_changed)
            
            # Übersetztes Label verwenden (label_key aus JSON resolve via gettext)
            label_text = gettext(config.get("label_key", config.get("label", param_key)))
            label = QLabel(f"{label_text} ({param_key})")
            label.setAlignment(Qt.AlignmentFlag.AlignVCenter)
            # Tooltip via tooltip_key übersetzen
            tooltip_key = config.get("tooltip_key")
            if tooltip_key:
                label.setToolTip(gettext(tooltip_key))

            params_layout.addRow(label, text_edit)
            window.param_sliders[param_key] = {"edit": text_edit}
            window.param_row_widgets[param_key] = {"label": label, "field": text_edit}
        
        elif config.get("type") == "path_input":
            # Pfad-Eingabe mit Browse-Button (z.B. --slot-save-path)
            row_widget = QWidget()
            row_layout = QHBoxLayout(row_widget)
            
            path_edit = QLineEdit()
            path_edit.setText(config["default"])
            path_edit.setFixedHeight(30)
            path_edit.setStyleSheet("margin-top: -4px;")
            
            browse_btn = QPushButton(gettext("btn_browse_model"))
            # Default-Pfad als Startverzeichnis für Dialog setzen
            default_dir = str(Path(config["default"]).parent)
            browse_btn.setStyleSheet("QPushButton { background-color: #0078d7; color: white; padding: 6px; border-radius: 3px; } QPushButton:hover { background-color: #006cc1; }")
            browse_btn.clicked.connect(lambda p=path_edit, d=default_dir: window.browse_path(p, d))
            
            row_layout.addWidget(path_edit, stretch=1)
            row_layout.addWidget(browse_btn)
            
            # Debug-Output live aktualisieren wenn Text geändert wird
            path_edit.textChanged.connect(window.on_param_changed)
            
            # Übersetztes Label verwenden (label_key aus JSON resolve via gettext)
            label_text = gettext(config.get("label_key", config.get("label", param_key)))
            label = QLabel(f"{label_text} ({param_key})")
            label.setAlignment(Qt.AlignmentFlag.AlignVCenter)
            label.setStyleSheet("margin-top: 4px;")
            
            # Tooltip via tooltip_key übersetzen
            tooltip_key = config.get("tooltip_key")
            if tooltip_key:
                label.setToolTip(gettext(tooltip_key))

            params_layout.addRow(label, row_widget)
            window.param_sliders[param_key] = {"edit": path_edit}
            window.param_row_widgets[param_key] = {"label": label, "field": row_widget}
        
        elif config.get("type") == "file_input":
            # Datei-Eingabe mit Select/Löschen-Buttons (z.B. benchmark_file_path)
            row_widget = QWidget()
            row_layout = QHBoxLayout(row_widget)
            
            file_edit = QLineEdit()
            file_edit.setText(config["default"])
            file_edit.setPlaceholderText(gettext("lbl_no_file_selected"))
            file_edit.setReadOnly(True)
            file_edit.setFixedHeight(30)
            file_edit.setStyleSheet("margin-top: -4px;")
            
            select_btn = QPushButton(gettext("btn_select_file"))
            select_btn.setFixedWidth(80)
            select_btn.setStyleSheet("QPushButton { background-color: #0078d7; color: white; padding: 6px; border-radius: 3px; } QPushButton:hover { background-color: #006cc1; }")
            select_btn.clicked.connect(lambda: window.on_select_benchmark_file(file_edit))
            
            clear_btn = QPushButton(gettext("btn_clear_file"))
            clear_btn.setFixedWidth(30)
            clear_btn.setStyleSheet("QPushButton { background-color: #0078d7; color: white; padding: 6px; border-radius: 3px; } QPushButton:hover { background-color: #006cc1; }")
            clear_btn.clicked.connect(lambda: window.on_clear_benchmark_file(file_edit))
            
            row_layout.addWidget(file_edit, stretch=1)
            row_layout.addWidget(select_btn)
            row_layout.addWidget(clear_btn)
            
             # Debug-Output live aktualisieren wenn Text geändert wird
            file_edit.textChanged.connect(window.on_param_changed)
            
             # Übersetztes Label verwenden
            label_text = gettext(config.get("label_key", config.get("label", param_key)))
            label = QLabel(f"{label_text} ({param_key})")
            label.setAlignment(Qt.AlignmentFlag.AlignVCenter)
            label.setStyleSheet("margin-top: 4px;")
            tooltip_key = config.get("tooltip_key")
            if tooltip_key:
                label.setToolTip(gettext(tooltip_key))
            
            params_layout.addRow(label, row_widget)
            window.param_sliders[param_key] = {"edit": file_edit}
            window.param_row_widgets[param_key] = {"label": label, "field": row_widget}
        
        elif config.get("type") == "slider":
            # Integer-Slider: Ausgelagert nach float_slider_sync.py
            row_widget, slider_dict = create_int_slider(param_key, config)
            
            # Sync mit Debug-Output
            slider_dict["slider"].valueChanged.connect(window.on_param_changed)
            slider_dict["edit"].textChanged.connect(window.on_param_changed)
            
            # Übersetztes Label verwenden (label_key aus JSON resolve via gettext)
            label_text = gettext(config.get("label_key", config.get("label", param_key)))
            label = QLabel(f"{label_text} ({param_key})")
            label.setAlignment(Qt.AlignmentFlag.AlignVCenter)
            label.setStyleSheet("margin-top: 4px;")
            # Tooltip via tooltip_key übersetzen
            tooltip_key = config.get("tooltip_key")
            if tooltip_key:
                label.setToolTip(gettext(tooltip_key))
            
            # Label-Referenz merken: beim Engine-Wechsel (llama.cpp <-> Basalt)
            # schreibt command_builder.update_engine_param_ui() den
            # Flag-Namen hinter das Label (-c <-> --max-context, ...);
            # zusaetzlich geht der Verweis in window.param_row_widgets
            # (unten), damit Basalt-Modus-Zeilen ausgeblendet werden koennen
            slider_dict["label"] = label
            
            # Sonderfall: -ngl (GPU layers) mit "all" Checkbox
            if param_key == "-ngl":
                ngl_all_checkbox = QCheckBox(gettext("lbl_all"))
                ngl_all_checkbox.setToolTip(gettext("tooltip_all_layers"))
                ngl_all_checkbox.setChecked(False)
                
                # Sync: Checkbox → Edit-Feld auf "all" setzen
                def on_ngl_checkbox_toggled(checked, edit=slider_dict["edit"]):
                    if checked:
                        edit.setText("all")
                    
                ngl_all_checkbox.toggled.connect(on_ngl_checkbox_toggled)
                
                # Sync: Edit-Feld → Checkbox aktivieren wenn "all" im Feld steht
                def on_ngl_edit_changed(text, checkbox=ngl_all_checkbox):
                    if text.lower() in ("all", "-1"):
                        checkbox.setChecked(True)
                    
                slider_dict["edit"].textChanged.connect(on_ngl_edit_changed)
                
                # Sync: Slider-Value-Änderung deaktiviert Checkbox automatisch
                def on_ngl_slider_changed(value, checkbox=ngl_all_checkbox):
                    checkbox.setChecked(False)
                
                slider_dict["slider"].valueChanged.connect(on_ngl_slider_changed)
                
                # Initial: Wenn Default "all" ist, Checkbox aktivieren und Edit-Feld setzen
                if str(config.get("default", "")).lower() == "all":
                    ngl_all_checkbox.setChecked(True)
                    slider_dict["edit"].setText("all")
                
                # Layout für Label + Checkbox in einem QWidget verpacken
                label_widget = QWidget()
                label_layout = QHBoxLayout(label_widget)
                label_layout.setContentsMargins(0, 0, 0, 0)
                label_layout.addWidget(label)
                label_layout.addWidget(ngl_all_checkbox)
                label_layout.addStretch()
                
                params_layout.addRow(label_widget, row_widget)
                window.ngl_all_checkbox = ngl_all_checkbox  # Für get_current_args verfügbar
                # Beim Ausblenden (Basalt-Modus) muss die ganze Label-Zeile
                # inkl. "all"-Checkbox weg -> label_widget als Referenz.
                row_label_widget = label_widget
            else:
                params_layout.addRow(label, row_widget)
                row_label_widget = label
            
            window.param_sliders[param_key] = slider_dict
            window.param_row_widgets[param_key] = {"label": row_label_widget, "field": row_widget}
    
    # Separator line for visual separation
    separator = QFrame()
    separator.setFrameShape(QFrame.Shape.HLine)
    separator.setFrameShadow(QFrame.Shadow.Sunken)
    params_layout.addRow(separator)
    
     # Custom Commands text field (external/unmanaged command-line arguments)
    custom_label_text = gettext("lbl_custom_commands")
    custom_hint_text = gettext("hint_custom_commands")
    
    custom_header = QLabel(f"{custom_label_text}:")
    custom_header.setStyleSheet("font-weight: bold; margin-top: -2px;")
    custom_header.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
    
    window.custom_cmd_edit = QTextEdit()
    window.custom_cmd_edit.setPlaceholderText(custom_hint_text)
    window.custom_cmd_edit.setMinimumHeight(60)
    window.custom_cmd_edit.setFont(QFont("Monospace", 9))
    window.custom_cmd_edit.setStyleSheet("margin-top: -2px;")
    window.custom_cmd_edit.setAcceptRichText(False)
    
    # Live update debug output when custom commands change
    window.custom_cmd_edit.textChanged.connect(window.on_param_changed)
    
    params_layout.addRow(custom_header, window.custom_cmd_edit)
    
    window.param_sliders['_custom_commands'] = {"edit": window.custom_cmd_edit}

    params_scroll.setWidget(params_widget)
    left_layout.addWidget(params_scroll)
    
    splitter.addWidget(left_col)
    
   # ========== RECHTE SPALTE: Debug Output ==========
    debug_frame = QFrame()
    debug_layout = QVBoxLayout(debug_frame)
    
    # Progress Bar for token count
    window.bench_progress_bar = QProgressBar()
    window.bench_progress_bar.setRange(0, 100)
    window.bench_progress_bar.setValue(100)  # Start at 100% when idle
    window.bench_progress_bar.setVisible(True)
    window.bench_progress_bar.setStyleSheet("""
        QProgressBar {
            border: 1px solid gray;
            border-radius: 4px;
            text-align: center;
            background: #1a1a1a;
        }
        QProgressBar::chunk {
            background: qlineargradient(x1:0, y1:0.5, x2:1, y2:0.5,
                                        stop:0 #4CAF50, stop:1 #8BC34A);
            border-radius: 3px;
        }
    """)
    debug_layout.addWidget(window.bench_progress_bar)
    
    # ========== HEADER ROW: Debug Output label + Autofollow checkbox ==========
    header_row = QHBoxLayout()
    header_row.setContentsMargins(0, 0, 0, 4)

    debug_label = QLabel(gettext("lbl_debug_output"))
    debug_label.setStyleSheet("font-weight: bold;")
    header_row.addWidget(debug_label)

    header_row.addStretch()

    window.debug_autofollow_label = QLabel(gettext("lbl_autofollow"))
    window.debug_autofollow_checkbox = QCheckBox()
    window.debug_autofollow_checkbox.setCheckable(True)
    window.debug_autofollow_checkbox.setChecked(True)
    header_row.addWidget(window.debug_autofollow_label)
    header_row.addWidget(window.debug_autofollow_checkbox)

    debug_layout.addLayout(header_row)

    # ========== DEBUG TEXT EDIT (auto-scrolls when autofollow is on) ==========
    window.debug_text = AutoFollowTextEdit()
    window.debug_text.setReadOnly(True)
    window.debug_text.setFont(QFont("Monospace", 9))
    window.debug_text.setMinimumWidth(500)
    window.debug_text._autofollow_checkbox = window.debug_autofollow_checkbox
    # Prevent cropping of long debug output
    try:
        window.debug_text.setMaximumBlockCount(15000)
        from PyQt6.QtWidgets import QTextEdit as QPlainTextEdit
        window.debug_text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
    except AttributeError:
        pass  # Mindestbreite erhöhen

    copy_btn = QPushButton(gettext("btn_copy"))
    copy_btn.clicked.connect(window.copy_debug)

    debug_layout.addWidget(window.debug_text, stretch=1)
    debug_layout.addWidget(copy_btn)
    
    splitter.addWidget(debug_frame)
    
    # Splitter-Position setzen (60% links, 40% rechts)
    splitter.setStretchFactor(0, 3)
    splitter.setStretchFactor(1, 2)

    main_layout.addWidget(splitter)

    # ========== STATUS + START/STOP BUTTON ==========
    control_row = QHBoxLayout()

    window.status_label = QLabel(gettext("status_ready"))
    window.status_label.setObjectName("StatusLabel")
    window.status_label.setMinimumWidth(200)

    window.start_stop_btn = QPushButton(gettext("btn_start"))
    window.start_stop_btn.setObjectName("start_stop_btn")
    window.start_stop_btn.clicked.connect(lambda: window.toggle_process(manual=True))
    window.start_stop_btn.setMinimumHeight(40)
    window.start_stop_btn.setStyleSheet("font-size: 16px; padding: 10px;")

    control_row.addWidget(window.status_label)
    control_row.addWidget(window.start_stop_btn, stretch=1)

    main_layout.addLayout(control_row)

    # ========== PRESET BUTTONS + STATISTIKEN ==========
    stats_presets_row = QHBoxLayout()

    window.stats_label = QLabel(gettext("stats_label"))

    # VBR Calibrate button (hoert zu den Buttons; der GPU-Output steht
    # rechts davon — s. addWidget-Reihenfolge unten)
    window.vbr_calibrate_btn = QPushButton(gettext("btn_vbr_calibrate"))
    window.vbr_calibrate_btn.setToolTip(gettext("tooltip_vbr_calibrate"))
    window.vbr_calibrate_btn.setFixedWidth(80)
    window.vbr_calibrate_btn.clicked.connect(window._calibrate_vbr)

    presets_frame = QFrame()
    presets_layout = QHBoxLayout(presets_frame)

    save_btn = QPushButton(gettext("btn_save_preset"))
    save_btn.clicked.connect(window.save_preset)

    load_btn = QPushButton(gettext("btn_load_preset"))
    load_btn.clicked.connect(window.load_preset_dialog)

      # Benchmark Buttons (Standard + Streaming)
    run_bench_btn = QPushButton(gettext("btn_run_benchmark"))
    run_bench_btn.clicked.connect(window.run_benchmark)
    
    run_bench_streaming_btn = QPushButton(gettext("btn_run_benchmark_live"))
    run_bench_streaming_btn.clicked.connect(window.run_benchmark_streaming)
    
    # Edit prompt button
    edit_prompt_btn = QPushButton("✏️")
    edit_prompt_btn.setToolTip(gettext("tooltip_edit_prompt"))
    edit_prompt_btn.setFixedSize(40, 30)
    edit_prompt_btn.setStyleSheet("font-size: 14px;")
    edit_prompt_btn.clicked.connect(window.edit_prompt_dialog)
    
    # Cancel button for running benchmarks (hidden by default)
    window.cancel_bench_btn = QPushButton(gettext("btn_cancel"))
    window.cancel_bench_btn.setEnabled(False)  # Disabled when no benchmark is running
    window.cancel_bench_btn.setStyleSheet("color: red; font-weight: bold;")
    window.cancel_bench_btn.clicked.connect(window.cancel_benchmark)

    check_proc_btn = QPushButton(gettext("btn_check_process"))
    check_proc_btn.setToolTip(gettext("tooltip_check_process"))
    check_proc_btn.clicked.connect(window.on_check_process_click)

    load_args_btn = QPushButton(gettext("btn_load_process_args"))
    load_args_btn.setToolTip(gettext("tooltip_load_process_args"))
    # Explizit show_dialogs=True, damit Dialog immer erscheint wenn externe Args gefunden
    def on_load_args():
        window.load_running_process_args(show_dialogs=True)
    load_args_btn.clicked.connect(on_load_args)

    presets_layout.addWidget(load_btn)
    presets_layout.addWidget(save_btn)
    presets_layout.addWidget(run_bench_btn)
    presets_layout.addWidget(run_bench_streaming_btn)
    presets_layout.addWidget(edit_prompt_btn)
    presets_layout.addWidget(window.cancel_bench_btn)
    presets_layout.addWidget(check_proc_btn)
    presets_layout.addWidget(load_args_btn)
    
    settings_btn = QPushButton(gettext("btn_settings"))
    settings_btn.setToolTip(gettext("tooltip_settings"))
    settings_btn.clicked.connect(window.show_settings_dialog)
    presets_layout.addWidget(settings_btn)

    fork_btn = QPushButton(gettext("btn_fork_llama"))
    fork_btn.setToolTip(gettext("tooltip_fork_llama"))
    fork_btn.clicked.connect(window.show_fork_dialog)
    presets_layout.addWidget(fork_btn)

    basalt_btn = QPushButton(gettext("btn_basalt"))
    basalt_btn.setToolTip(gettext("tooltip_basalt"))
    basalt_btn.clicked.connect(window.show_basalt_dialog)
    presets_layout.addWidget(basalt_btn)

    download_model_btn = QPushButton(gettext("btn_download_model"))
    download_model_btn.setToolTip(gettext("tooltip_download_model"))
    download_model_btn.clicked.connect(window.show_hf_download_dialog)
    presets_layout.addWidget(download_model_btn)

    scan_models_btn = QPushButton(gettext("btn_scan_models"))
    scan_models_btn.setToolTip(gettext("tooltip_scan_models"))
    scan_models_btn.clicked.connect(window.scan_model_files)
    presets_layout.addWidget(scan_models_btn)

    # Buttons links, GPU-Output rechts davon: Das GPU-Label steht als
    # letztes Widget in der Zeile, dahinter folgt der Stretch. Ändert
    # sich die Label-Breite (andere GPU-Werte, CX-Suffix kommt/geht),
    # puffert der Stretch — die Button-Positionen bleiben stabil.
    stats_presets_row.addWidget(presets_frame)
    stats_presets_row.addWidget(window.vbr_calibrate_btn)
    stats_presets_row.addWidget(window.stats_label)
    stats_presets_row.addStretch(1)

    main_layout.addLayout(stats_presets_row)

    # ========== BENCHMARK ERGEBNISSE (volle Breite, ganz unten) ==========
    bench_frame = QFrame()
    bench_layout = QVBoxLayout(bench_frame)

    window.bench_table = QTableWidget()
    window.bench_table.setColumnCount(9)
    window.bench_table.setHorizontalHeaderLabels([
        gettext("bench_table_date"),
        gettext("bench_table_preload_time"),
        gettext("bench_table_preload_tokens"),
        gettext("bench_table_preload_tps"),
        gettext("bench_table_gen_time"),
        gettext("bench_table_gen_tokens"),
        gettext("bench_table_gen_tps"),
        gettext("bench_table_quality"),
        gettext("lbl_command_line"),
    ])

    # Nur Doppelklick auf Qualitätsspalte erlaubt zum Editieren
    window.bench_table.setEditTriggers(QTableWidget.EditTrigger.DoubleClicked)

    # Fixe Spaltenbreiten: Datum, Preload/Gen metrisch schmal, Qualität, Kommandozeile ResizeToContents (Scrollbar wenn zu lang)
    window.bench_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
    window.bench_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
    window.bench_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
    window.bench_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
    window.bench_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
    window.bench_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)
    window.bench_table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Fixed)
    window.bench_table.horizontalHeader().setSectionResizeMode(7, QHeaderView.ResizeMode.Fixed)
    window.bench_table.horizontalHeader().setSectionResizeMode(8, QHeaderView.ResizeMode.ResizeToContents)
    window.bench_table.setColumnWidth(0, 150)  # Datum/Zeit fix
    window.bench_table.setColumnWidth(1, 90)   # Preload Time fix (z.B. "320ms")
    window.bench_table.setColumnWidth(2, 90)   # Preload Tokens fix (z.B. "16")
    window.bench_table.setColumnWidth(3, 90)   # Preload TPS fix (z.B. "50.0")
    window.bench_table.setColumnWidth(4, 90)   # Generation Time fix (z.B. "1,2s")
    window.bench_table.setColumnWidth(5, 90)   # Generation Tokens fix (z.B. "240")
    window.bench_table.setColumnWidth(6, 90)   # Generation TPS fix (z.B. "200.0")
    window.bench_table.setColumnWidth(7, 90)   # Qualität fix (Sehr gut / Gut / Mittel / Schlecht)

    # Smooth pixel-by-pixel horizontal scrolling for command column
    class PixelScrollBar(QScrollBar):
        """QScrollBar that moves 1 pixel per mouse pixel during drag."""

        def mouseMoveEvent(self, event):
            if event.buttons() & Qt.MouseButton.LeftButton:
                # Simple ratio: mouse X / total width -> scroll position
                width = self.width()
                max_val = self.maximum()
                if width > 0 and max_val > 0:
                    ratio = max(0.0, min(1.0, event.pos().x() / width))
                    self.setValue(int(ratio * max_val))
            super().mouseMoveEvent(event)

    # Replace the default horizontal scrollbar
    old_scroll = window.bench_table.horizontalScrollBar()
    old_value = old_scroll.value() if old_scroll else 0
    new_scroll = PixelScrollBar()
    window.bench_table.setHorizontalScrollBar(new_scroll)
    new_scroll.setSingleStep(1)
    new_scroll.setTracking(True)
    new_scroll.setValue(old_value)

    # Kontextmenü für Rechtsklick aktivieren
    window.bench_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
    window.bench_table.customContextMenuRequested.connect(window.show_bench_context_menu)

    # ========== EXPORT BUTTON ==========
    export_btn = QPushButton(gettext("btn_export"))
    export_btn.setStyleSheet("QPushButton { background-color: #0078d7; color: white; padding: 6px; border-radius: 3px; } QPushButton:hover { background-color: #006cc1; }")
    
    def on_export():
        from PyQt6.QtWidgets import QFileDialog
        
        file_path, _ = QFileDialog.getSaveFileName(
            window, gettext("msg_benchmark_exported"),
            str(Path.home() / "Downloads" / "benchmarks.csv"),
            f"CSV (*.csv);;JSON (*.json);;{gettext('filter_all_files')}"
        )
        
        if not file_path:
            return
        
        benchmarks = load_benchmarks()
        
        if file_path.endswith('.csv'):
            import csv
            with open(file_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    gettext("bench_table_date"), gettext("bench_table_quality"), gettext("lbl_command_line"),
                    f"{gettext('bench_table_preload_time')} (s)", gettext("bench_table_preload_tokens"), gettext("bench_table_preload_tps"),
                    f"{gettext('bench_table_gen_time')} (s)", gettext("bench_table_gen_tokens"), gettext("bench_table_gen_tps")
                ])
                for b in benchmarks:
                    writer.writerow([
                        b.get("timestamp", ""),
                        b.get("quality", ""),
                        b.get("full_command", ""),
                        b.get("preload_time", ""),
                        b.get("preload_tokens", ""),
                        b.get("preload_tps", ""),
                        b.get("gen_time", ""),
                        b.get("gen_tokens", ""),
                        b.get("gen_tps", ""),
                    ])
        
        elif file_path.endswith('.json'):
            import json
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(benchmarks, f, ensure_ascii=False, indent=2)
        
        QMessageBox.information(window, gettext("msg_export_success_title"),
                               gettext("msg_benchmark_exported_body").format(path=file_path))

    export_btn.clicked.connect(on_export)

    # AlignLeft statt frueherer MaximumWidth(120): der Laenger-Text
    # "Export Benchmark Results" passt sich der SizeHint an, ohne dass
    # der Button ueber die volle Frame-Breite gezogen wird.
    bench_layout.addWidget(export_btn, stretch=0, alignment=Qt.AlignmentFlag.AlignLeft)
    bench_layout.addWidget(window.bench_table, stretch=1)
    main_layout.addWidget(bench_frame)

    # ========== INITIAL THEME APPLICATION ==========
    window.apply_theme(window.light_theme)

    # ========== GPU-MONITOR SOFORT STARTEN ==========
    window.gpu_monitor = GPUMonitor()
    # _window muss bei der Erstellung gesetzt werden: Engine-Erkennung
    # (Basalt- vs. llama.cpp-/slots-Parsing) und Host/Port-Auflösung lesen
    # den Window-Zustand darüber. Ohne Verdrahtung bleibt _is_basalt()
    # falsch und der llama.cpp-Parser liest Basalt-Payloads leer aus.
    window.gpu_monitor._window = window
    window.gpu_monitor.gpu_update.connect(lambda data: window.update_gpu_display(data))
    window.gpu_monitor.start()


def setup_timers_and_load(window):
    """
    Setzt up die Timer für Prozess-Check und lädt Config/Presets.
    
    Args:
        window: llauncher QMainWindow Instance (wird modifiziert)
    """
    try:
        from core.i18n import I18nManager
        _gettext = I18nManager.get_instance().gettext
    except Exception:
        def _gettext(key):
            return key

    # Timer für sekundliche Prüfung auf externe Prozesse
    window.process_check_timer = QTimer()
    window.process_check_timer.setInterval(1000)  # 1 Sekunde
    window.process_check_timer.timeout.connect(window.check_existing_process)
    window.process_check_timer.start()
    
    # Konfiguration und Dropdowns laden
    # Zuerst Config laden (setzt llama_cpp_path, theme, model_directory aus config.json)
    window.load_config()
    
    # Dann Executables suchen (mit dem aus Config geladenen Pfad)
    window.exe_combo.blockSignals(True)
    try:
        window.find_executables()
    finally:
        # Signale wieder freigeben — sonst ist on_exe_changed fuer den
        # restlichen Lebenszyklus tot (manueller Exe-Wechsel in der Combo
        # lost dann Config-Save, Cache-Type-Update und Modus-Schalt aus)
        window.exe_combo.blockSignals(False)
    
    # Gespeicherte Binary aus Config selektieren (muss NACH find_executables passieren,
    # weil erst dann Items in der ComboBox sind)
    try:
        config_path = Path.home() / ".llauncher" / "config.json"
        with open(config_path, 'r') as f:
            cfg = json.load(f)
        selected_exec = cfg.get("selected_executable") or cfg.get("selected_exe")
        if selected_exec:
            # Extrahiere nur den Dateinamen aus dem vollen Pfad für den Vergleich
            exe_filename = Path(selected_exec).name
            idx = find_exe_by_name(window.exe_combo, exe_filename)
            if idx >= 0:
                window.exe_combo.setCurrentIndex(idx)
            else:
                # Wenn gespeicherte Binary nicht mehr gefunden (z.B. umbenannt), Default setzen
                exe_index = find_exe_by_name(window.exe_combo, "llama-server")
                if exe_index >= 0:
                    window.exe_combo.setCurrentIndex(exe_index)
    except Exception as e:
        window.debug_text.append(f"⚠ {_gettext('msg_binary_load_config_failed').format(error=e)}")
    
    # Fallback-Default: llama-server wenn noch nichts ausgewählt wurde
    if not exe_display_name(window.exe_combo.currentText()):
        exe_index = find_exe_by_name(window.exe_combo, "llama-server")
        if exe_index >= 0:
            window.exe_combo.setCurrentIndex(exe_index)
    
    # Cache-Type K/V Dropdowns nach Startup initialisieren (Signal feuert nicht bei programmatischer Auswahl!)
    exe_name = exe_display_name(window.exe_combo.currentText()).strip()
    if exe_name and not combo_is_not_found(window.exe_combo):
        from engines.gguf_utils import get_binary_path
        exe_full_path = get_binary_path(window)
        try:
            window.update_cache_type_options(exe_full_path)
        except Exception as e:
            window.debug_text.append(f"⚠ {_gettext('msg_cache_type_init_failed').format(error=e)}")
    
    # Model dropdown neu laden
    window.update_model_dropdown()
    
    # Panel-Modus an die (aus Config gewählte) Engine anpassen — eine
    # gespeicherte basalt-Auswahl in der Combo schaltet so direkt in den
    # Basalt-Modus (Labels/Zeilen/Header/Verzeichnis-Feld).
    from engines.command_builder import update_engine_param_ui
    update_engine_param_ui(window)
    
    # Benchmark-Datei aus Config laden und ins UI-Feld setzen
    try:
        config_path = Path.home() / ".llauncher" / "config.json"
        with open(config_path, 'r') as f:
            config = json.load(f)
        benchmark_file_path = config.get("benchmark", {}).get("benchmark_file_path", "")
        if benchmark_file_path and hasattr(window, "param_sliders") and "benchmark_file_path" in window.param_sliders:
            window.param_sliders["benchmark_file_path"]["edit"].setText(benchmark_file_path)
            window.debug_text.append(f"✓ {gettext('lbl_benchmark_file_loaded')}: {benchmark_file_path}")
    except Exception as e:
        window.debug_text.append(f"⚠ {gettext('lbl_error_loading_config')}: {e}")
