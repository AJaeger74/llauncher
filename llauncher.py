#!/usr/bin/env python3
"""
llauncher – GUI für llama.cpp
Ein Mischpult-Style Launcher zur Steuerung von llama.cpp mit Presets, Benchmarking und GPU-Monitoring.
"""

import argparse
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

# Importiere GGUF-Utilities aus separater Datei
from engines.gguf_utils import get_cpu_count, format_size, read_gguf_tensor_count, read_gpu_vram, estimate_vram, get_vbr_degradation_info, get_binary_path
from engines.help_parser import parse_cache_type_options
from core.storage import (
    load_config, save_config, load_presets, save_presets,
    load_benchmarks, save_benchmarks, apply_preset
)
from runtime.gpu_monitor import GPUMonitor, update_gpu_display
from runtime.process_runner import ProcessRunner
from ui.float_slider_sync import DirectClickSlider
from ui.preset_manager import (
    show_preset_save_dialog,
    show_preset_load_dialog,
    show_preset_args as preset_show_args,
    ask_quality_and_save_benchmark,
)
from ui.settings_dialog import SettingsDialog
from ui.fork_manager import ForkManagerDialog
from ui.basalt_manager import BasaltManagerDialog
from ui.hf_download_dialog import HfDownloadDialog

# Import i18n for lazy gettext() loading
from core.i18n import I18nManager, gettext, translatable, t
from benchmark.basalt_log import parse_basalt_done_line, read_basalt_done_metrics  # re-export fuer Tests/Back-compat

from engines.command_builder import get_current_args, build_full_command, on_param_changed
from ui.ui_builder import build_llauncher_ui, setup_timers_and_load
from engines.model_inspector import on_model_selected
from runtime.process_signals import start_gpu_monitor, get_free_gpu_memory
from ui.status_manager import update_status, handle_process_error, reset_progress_bar
from ui.ui_helpers import append_text_to_widget, _append_text_inline, _format_file_size
from runtime.output_rules import match_output_rule


from core.params import get_param_definitions
from PyQt6.QtCore import Qt, pyqtSignal, QDate, QTime, QEvent, QTimer
from PyQt6.QtGui import QFont, QTextDocument
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QPlainTextEdit,
    QSlider,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QTableWidget,
    QHeaderView,
    QSplitter,
)


# ===================================================================
# Basalt-Engine-Log: Prefill-/Generation-Zahlen aus der done-Zeile
# ===================================================================
# Wenn die HTTP-Antwort keine Timings liefert (z. B. übernommener Server
# im Standard-Modus), ist die Engine-Zeile in server.log die einzige
# Quelle:
#   [server] s1 done  pp=9991/0c 1.0s 10164t/s  tg=2046 520.2t/s ...
# Die Zeile erreicht debug_text erst VERSPAETET ueber den Log-Tailer
# (nach on_benchmark_finished), daher wird server.log direkt gelesen.

# Basalt-Engine-Log-Parsing (parse_basalt_done_line / read_basalt_done_metrics)
# liegt jetzt in benchmark/basalt_log.py und wird in den Imports re-exportiert.


# Main-window-Mixins (Responsibility-Gruppen der llauncher-Klasse)
from benchmark.benchmark_mixin import BenchmarkMixin
from runtime.process_mixin import ProcessMixin
from runtime.monitoring_mixin import MonitoringMixin
from runtime.serverlog_mixin import ServerLogMixin
from ui.dialogs_mixin import DialogsMixin
from ui.preset_config_mixin import PresetConfigMixin
from ui.model_mixin import ModelMixin

class llauncher(BenchmarkMixin, MonitoringMixin, ProcessMixin, ServerLogMixin,
                DialogsMixin, PresetConfigMixin, ModelMixin, QMainWindow):
    VERSION = "1.0"

    CONFIG_DIR = Path.home() / ".llauncher"
    CONFIG_FILE = CONFIG_DIR / "config.json"
    PRESETS_FILE = CONFIG_DIR / "presets.json"
    BENCHMARKS_FILE = CONFIG_DIR / "benchmarks.json"

    def __init__(self, preset_name: str = None):
        super().__init__()
        self.llama_cpp_path = str(Path.home() / "llama.cpp")
        if sys.platform == "darwin" and not Path(self.llama_cpp_path).exists():
            binary = shutil.which("llama-server")
            if binary:
                self.llama_cpp_path = str(Path(binary).parent)
        self.model_directory = str(Path.home() / "models")
        self.selected_model: Optional[str] = None
        self.mmproj_path: Optional[str] = None
        self.basalt_path: Optional[str] = None  # Basalt-Binary oder -Root (config-Key `basalt_path`)
        self.selected_executable: Optional[str] = None  # Aktives Engine-Exe (config-Key `selected_executable`; detect_engine leitet die Engine daraus ab)
        self.runner: Optional[ProcessRunner] = None
        self.bench_thread: Optional[QThread] = None  # dedicated thread for benchmarks
        self.gpu_monitor: Optional[GPUMonitor] = None
        self.external_args: Optional[dict] = None  # Externe Parameter vom laufenden Prozess
        self.external_runner_args: Optional[list] = None  # Echte Prozess-Args (für build_full_command)
        self.external_runner_pid: Optional[int] = None
        # Tailer for the log of an ADOPTED external server (the internal
        # ProcessRunner tails the log of servers it started itself).
        self._server_log_tailer = None
        self._server_log_tailer_pid = None
        self._log_no_holder_pid = None  # pid already checked: holds no log
        self._preset_name = preset_name  # CLI preset (wird nach UI-Setup angewendet)
        self._current_preset = None  # aktives Preset-Dict (None = manuell / kein Preset geladen)

        # Theme
        self.light_theme = False

        # Dynamische Parameter definieren
        self.PARAM_DEFINITIONS = get_param_definitions()

        build_llauncher_ui(self)
        if sys.platform == "darwin":
            self.stats_label.setText(gettext("macos_no_gpu_telemetry"))
        setup_timers_and_load(self)

        # CLI-Preset anwenden (wenn angegeben)
        if self._preset_name:
            from core.storage import load_preset_by_name
            preset = load_preset_by_name(self._preset_name)
            if preset:
                apply_preset(self, preset, name=self._preset_name)
                self._current_preset = preset
                self._update_vram_estimate_from_preset(preset)
                self.debug_text.append(t("msg_preset_loaded_cli", name=self._preset_name))
            else:
                self.debug_text.append(t("msg_preset_not_found_cli", name=self._preset_name))

        # Fenster-Geometrie und Splitter-State laden (nach UI-Setup)
        self.restore_geometry()
        self.process_check_timer.setInterval(1000)  # 1 Sekunde
        self.process_check_timer.timeout.connect(self.check_existing_process)
        self.process_check_timer.start()

        # Prüfen ob bereits ein llama-server läuft (vom User gestartet)
        self.check_existing_process()

    def keyPressEvent(self, event):
        """c → Kommandozeile basierend auf aktuellen GUI-Einstellungen (was beim nächsten Start verwendet wird)."""
        if event.key() == Qt.Key.Key_C:
            if hasattr(self, 'debug_text'):
                try:
                    # Baue den Command direkt aus UI-Werten, ignoriere laufenden Prozess
                    command = self._build_ui_command()
                    self.debug_text.append(command)
                except Exception as e:
                    self.debug_text.append(gettext("msg_generic_error").format(error=e))
        super().keyPressEvent(event)

    def _build_ui_command(self) -> str:
        """Baut den Command direkt aus UI-Werten — ohne laufenden Prozess zu berücksichtigen.

        Dies ist der Command, der beim nächsten Modell-Start verwendet wird.
        get_full_args() liefert dieselbe argv-Liste wie der echte Start.
        """
        from engines.command_builder import get_full_args
        return " ".join(get_full_args(self))

    def apply_theme(self, use_light: bool):
        """Apply theme stylesheet based on use_light flag."""
        from ui.ui_builder import DARK_THEME, LIGHT_THEME
        self.light_theme = use_light
        stylesheet = LIGHT_THEME if use_light else DARK_THEME
        self.setStyleSheet(stylesheet)

        # Update params_widget background to match theme
        bg_color = "#ffffff" if use_light else "#1e1e1e"
        color = "#333333" if use_light else "#cccccc"
        border = "border: 1px solid #cccccc;" if use_light else "border: none;"

        # Update params_widget (the inner widget with all parameters)
        if hasattr(self, 'params_widget'):
            self.params_widget.setStyleSheet(f"QWidget {{ background-color: {bg_color}; }}")

        # Apply to all slider edit fields
        for key, slider_dict in getattr(self, 'param_sliders', {}).items():
            if isinstance(slider_dict, dict) and "edit" in slider_dict:
                edit_widget = slider_dict["edit"]
                edit_widget.setStyleSheet(f"QLineEdit {{ padding: 5px; border-radius: 3px; background-color: {bg_color}; color: {color}; {border} }}")
            elif isinstance(slider_dict, dict) and "combo" in slider_dict:
                combo_widget = slider_dict["combo"]
                combo_widget.setStyleSheet(f"QComboBox {{ padding: 5px; border-radius: 3px; background-color: {bg_color}; color: {color}; {border} }}")

        # Update stats label colors to match theme
        if hasattr(self, 'stats_label'):
            if use_light:
                self.stats_label.setStyleSheet("color: #333333; padding: 10px;")
            else:
                self.stats_label.setStyleSheet("color: #cccccc; padding: 10px;")

        # Update progress bar colors to match theme
        if hasattr(self, 'bench_progress_bar'):
            bar_bg = "#e0e0e0" if use_light else "#2d2d2d"
            chunk_start = "#4CAF50" if use_light else "#66bb6a"
            chunk_end = "#8BC34A" if use_light else "#81c784"
            self.bench_progress_bar.setStyleSheet(f"""
                QProgressBar {{
                    border: 1px solid #999999;
                    border-radius: 4px;
                    text-align: center;
                    background: {bar_bg};
                }}
                QProgressBar::chunk {{
                    background: qlineargradient(x1:0, y1:0.5, x2:1, y2:0.5,
                                                stop:0 {chunk_start}, stop:1 {chunk_end});
                    border-radius: 3px;
                }}
            """)

    def on_slider_changed(self, param_key: str, value: int):
        pass

    def on_float_slider_changed(self, param_key: str, value: int):
        # Wert vom Slider in Float umwandeln
        float_value = value / 10.0
        if param_key in self.param_sliders and "edit" in self.param_sliders[param_key]:
            self.param_sliders[param_key]["edit"].setText(f"{float_value:.2f}")

    def on_float_edit_changed(self, param_key: str, text: str):
        # Wert vom Edit-Widget zum Slider umwandeln
        if text and param_key in self.param_sliders and "slider" in self.param_sliders[param_key]:
            try:
                float_value = float(text)
                int_value = int(float_value * 10)
                self.param_sliders[param_key]["slider"].setValue(int_value)
            except ValueError:
                pass

    def on_param_changed(self):
        """Wrapper for command_builder.on_param_changed"""
        from engines.command_builder import on_param_changed as cb_on_param_changed
        cb_on_param_changed(self)

    def get_current_args(self) -> list:
        """Wrapper for command_builder.get_current_args"""
        from engines.command_builder import get_current_args as cb_get_current_args
        return cb_get_current_args(self)

    def build_full_command(self, external_args: dict = None) -> str:
        """Wrapper for command_builder.build_full_command"""
        from engines.command_builder import build_full_command as cb_build_full_command
        return cb_build_full_command(self, external_args)

        # Progress bar stays visible - will be reset by check_existing_process()

    def copy_debug(self):
        self.debug_text.selectAll()
        self.debug_text.copy()

    # ----------------------------------------------------------------------
    # Helper: is there a running llama process that can be reused?
    # ----------------------------------------------------------------------
    def _model_is_already_loaded(self) -> bool:
        """Returns True if the ProcessRunner thread is alive and its command line contains the same executable we would use for a fresh run. This tells us whether we can skip the "-m" flag in the benchmark."""
        runner = getattr(self, "runner", None)
        if runner is None or not runner.isRunning():
            return False
        cmd = getattr(runner, "cmd", "")
        # Engine-abhaengig geloestes Binary (detect_engine); Fallback:
        # klassischer Pfad unter llama_cpp_path/build/bin.
        exe_path = get_binary_path(self) or str(
            Path(self.llama_cpp_path) / "build" / "bin" / "llama-server")
        # Simple check - if the executable part matches we assume it's the same run.
        return exe_path in cmd

    def _append_text_inline(self, text: str):
        """Append text to debug_text - handles both inline and multi-line content."""
        # Debug: Log all received signals
        import sys

        # Use append for reliability with QTextEdit
        self.debug_text.append(text)

    # save_benchmark jetzt in preset_manager.py ausgelagert

    # show_preset_args jetzt in preset_manager.py ausgelagert

    def restore_geometry(self):
        """Fenster-Position, Größe und Splitter-State laden"""
        from ui.ui_persistence import restore_geometry as up_restore
        up_restore(self)

    def resizeEvent(self, event):
        """Speichert Fenster-Geometrie bei jeder Größenänderung"""
        from ui.ui_persistence import save_window_geometry as up_save_geom
        up_save_geom(self)

    def closeEvent(self, event):
        """Fenster-Geometrie und Splitter-State speichern + Timer stoppen"""
        from ui.ui_persistence import save_window_state as up_save_state
        up_save_state(self)
        self.process_check_timer.stop()
        self._stop_server_log_tailer()

        if self.runner and self.runner.isRunning():
            if not self.runner.terminate_process() or not self.runner.wait(3000):
                self.debug_text.append(gettext("msg_server_stop_failed_close"))
                self.process_check_timer.start()
                event.ignore()
                return
        self.runner = None
        if self.gpu_monitor:
            self.gpu_monitor.stop()
        # Laufenden manuellen Modell-Scan stoppen (sonst stirbt der
        # QThread beim Fenster-GC — "destroyed while thread is running")
        _scan_w = getattr(self, "_manual_scan_worker", None)
        if _scan_w is not None and _scan_w.isRunning():
            _scan_w.cancel()
            _scan_w.wait(3000)

        event.accept()


# storage-Imports nur noch für load_config und apply_presets (in Methoden inline)


def _estimate_from_preset(preset_name: str) -> int:
    """Headless VRAM estimation from a preset name.

    Uses estimate_vram_from_preset() from gguf_utils.py (same as GUI)
    to ensure consistent results. No GUI is created.

    Returns 0 on success, 1 on failure.
    """
    from core.storage import load_preset_by_name
    from engines.gguf_utils import estimate_vram_from_preset, read_gpu_vram

    preset = load_preset_by_name(preset_name)
    if preset is None:
        print(f"[estimate] ERROR: Preset '{preset_name}' not found in presets.json")
        # List available presets
        from core.storage import load_presets
        available = list(load_presets().keys())
        if available:
            print(f"  Available presets: {', '.join(available)}")
        return 1

    model_path = preset.get("selected_model", "")
    print(f"[estimate] Model: {model_path}")

    try:
        vram = estimate_vram_from_preset(preset)
    except ValueError as e:
        print(f"[estimate] ERROR: {e}")
        return 1

    estimated_gb = vram["total_vram_mb"] / 1024
    model_gb = vram["model_vram_mb"] / 1024
    cache_gb = vram["cache_vram_mb"] / 1024
    overhead_gb = vram["overhead_mb"] / 1024
    mmproj_size = preset.get("mmproj_path", "")
    params = preset.get("params", {})
    ngl_raw = params.get("-ngl", 0)
    if isinstance(ngl_raw, str) and ngl_raw.lower() == "all":
        ngl = -1
    else:
        ngl = int(ngl_raw)
    ctx_size = params.get("-c", 4096)
    np_slots = params.get("-np", 1)
    cache_type_k = params.get("--cache-type-k", "f16")
    cache_type_v = params.get("--cache-type-v", "f16")

    gpu = read_gpu_vram()
    if gpu:
        total_gb = gpu["total_mb"] / 1024
        free_gb = gpu["free_mb"] / 1024
        print(f"")
        print(f"  VRAM Estimation (GPU total: {total_gb:.1f} GB, free: {free_gb:.1f} GB)")
        print(f"  Model weights:     {model_gb:.2f} GB ({vram['model_vram_mb']:.0f} MB)")
        print(f"  KV cache:          {cache_gb:.2f} GB ({vram['cache_vram_mb']:.0f} MB)")
        if mmproj_size and Path(mmproj_size).exists():
            mmproj_gb = vram["mmproj_vram_mb"] / 1024
            print(f"  mmproj:            {mmproj_gb:.2f} GB ({vram['mmproj_vram_mb']:.0f} MB)")
        print(f"  Overhead:          {overhead_gb:.2f} GB ({vram['overhead_mb']:.0f} MB)")
        print(f"  Total (estimated): {estimated_gb:.2f} GB ({vram['total_vram_mb']:.0f} MB)")

        if estimated_gb <= free_gb:
            print(f"  Status: Fits in GPU memory")
        elif estimated_gb <= total_gb:
            print(f"  Status: Partially fits — system RAM fallback likely")
        else:
            print(f"  Status: Does NOT fit — will exceed GPU VRAM")

    ngl_display = "all" if ngl < 0 else str(ngl)
    cache_display = f"{cache_type_k}/{cache_type_v}"
    print(f"  (ngl={ngl_display}, ctx={ctx_size}, slots={np_slots}, cache={cache_display})")

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="llauncher – PyQt6 GUI für llama.cpp")
    parser.add_argument("--preset", type=str, default=None,
                        help="Name eines Presets aus presets.json, das beim Start automatisch geladen wird")
    parser.add_argument("--estimatevram", action="store_true",
                        help="Headless VRAM estimation from preset — prints result and exits (no GUI)")
    args = parser.parse_args()

    # Headless mode: estimate VRAM and exit
    if args.estimatevram:
        if not args.preset:
            print("[estimate] ERROR: --estimatevram requires --preset")
            print("  Usage: python llauncher.py --preset <name> --estimatevram")
            sys.exit(1)
        sys.exit(_estimate_from_preset(args.preset))

    # Initialize i18n before creating any widgets
    # (I18nManager/gettext/translatable/t sind auf Modulebene importiert)

    i18n = I18nManager.get_instance()

    # Auto-detect language if missing and write it to config
    from core.i18n_util import ensure_language, DEFAULT_LANG
    lang_code = ensure_language()
    print(f"[i18n] Config has 'language': {lang_code}")

    if not i18n.load_language(lang_code):
        i18n.load_language(DEFAULT_LANG)
        lang_code = DEFAULT_LANG

    print(f"[i18n] Active language: {lang_code}")
    print(f"[i18n] Available languages: {i18n.get_available_languages()}")

    if args.preset:
        print(f"[preset] Loading preset: {args.preset}")

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    window = llauncher(preset_name=args.preset)
    window.show()

    # Neuigkeiten-Fenster (NEWS.md) — nach dem Hauptfenster, damit es
    # nicht vor dem Main-Window auftaucht. Nie werfen (ui/whats_new.py).
    from ui.whats_new import maybe_show_whats_new
    maybe_show_whats_new(window)

    sys.exit(app.exec())
