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
from engines.gguf_utils import get_cpu_count, format_size, read_gguf_tensor_count, read_gpu_vram, estimate_vram, get_vbr_degradation_info, EXE_NOT_FOUND, combo_is_not_found, exe_display_name, add_exe_item, find_exe_by_name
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
from core.i18n import I18nManager

from engines.command_builder import get_current_args, build_full_command, on_param_changed
from ui.ui_builder import build_llauncher_ui, setup_timers_and_load
from engines.model_inspector import on_model_selected
from runtime.process_signals import start_gpu_monitor, get_free_gpu_memory
from ui.status_manager import update_status, handle_process_error, reset_progress_bar
from ui.ui_helpers import append_text_to_widget, _append_text_inline, _format_file_size
from runtime.output_rules import match_output_rule



def gettext(key: str) -> str:
    """Lazy-loaded gettext function - waits for i18n initialization."""
    try:
        return I18nManager.get_instance().gettext(key)
    except Exception:
        return key


def translatable(key: str, **kwargs) -> str:
    """Get translated string with optional format arguments.
    
    Usage:
        translatable("msg_preset_saved", name=name)
        translatable("status_gpu_stats", gpu=50, vram=4096, total=8192, temp=65)
    
    Falls Translation fehlt, wird der Key zurückgegeben (mit format args falls vorhanden).
    """
    try:
        translated = I18nManager.get_instance().gettext(key)
        if kwargs:
            return translated.format(**kwargs)
        return translated
    except Exception:
        # Fallback: return key itself, try to format if kwargs provided
        if kwargs:
            return key.format(**kwargs)
        return key


def t(key: str, **kwargs) -> str:
    """Shortcut for translatable()."""
    return translatable(key, **kwargs)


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

_BASALT_DONE_RE = re.compile(
    r'pp=(\d+)/(\d+)c\s+([\d.]+)s\s+([\d.]+)t/s\s+tg=(\d+)\s+([\d.]+)t/s')


def parse_basalt_done_line(line: str):
    """Extrahiert Prefill-/Generation-Zahlen aus einer Basalt-done-Zeile.

    Liefert {"prompt_eval_time_ms", "prefill_tokens", optional
    "eval_time_ms", "gen_tokens"} oder None, wenn die Zeile nicht passt.
    """
    m = _BASALT_DONE_RE.search(line or "")
    if not m:
        return None
    prefill_tokens = int(m.group(1))
    prefill_s = float(m.group(3))
    gen_tokens = int(m.group(5))
    gen_rate = float(m.group(6))
    out = {"prompt_eval_time_ms": prefill_s * 1000,
           "prefill_tokens": prefill_tokens}
    if gen_tokens > 0 and gen_rate > 0:
        out["eval_time_ms"] = gen_tokens / gen_rate * 1000
        out["gen_tokens"] = gen_tokens
    return out


def read_basalt_done_metrics(log_path=None):
    """Letzte Basalt-done-Zeile aus server.log lesen und parsen.

    None, wenn keine Datei existiert oder keine passende Zeile gefunden.
    Nur das Ende der Datei wird gelesen (die gesuchte Zeile steht hinten).
    """
    path = Path(log_path) if log_path else Path.home() / ".llauncher" / "server.log"
    try:
        if not path.is_file():
            return None
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 16384))
            tail = f.read()
    except OSError:
        return None
    result = None
    for line in tail.splitlines():
        parsed = parse_basalt_done_line(line)
        if parsed:
            result = parsed  # letzte Zeile gewinnt
    return result


class llauncher(QMainWindow):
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
                import os
                import sys
                os.execlp(sys.executable, sys.executable, *sys.argv[1:])
            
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

    def on_check_process_click(self):
        """Ruft check_running_processes() auf und zeigt Output im Debug-Fenster."""
        from runtime.process_runner import check_running_processes
        
        try:
            output = check_running_processes()
            self.debug_text.append(output)
        except Exception as e:
            self.debug_text.append(gettext("msg_process_check_failed").format(error=e))

    def _load_running_process_args_silent(self):
        """Lädt Parameter ohne Dialog – für automatischen Start-Lauf."""
        return self.load_running_process_args(show_dialogs=False)

    def load_running_process_args(self, show_dialogs: bool = True):
        """Liest Parameter des laufenden llama-server und lädt sie in die App.
        
        Args:
            show_dialogs: Ob Warnungen/Dialoge angezeigt werden sollen (default: True)
        """
        from runtime.process_runner import read_and_apply_running_args
        
        # Prüfen ob UI-Komponenten initialisiert sind (Schutz vor Race Condition)
        if not hasattr(self, 'param_sliders') or not self.param_sliders:
            return False
        
        # Zuerst check_existing_process() aufrufen, um external_runner_args zu setzen
        self.check_existing_process()
        
        # UI Components Dict zusammenstellen – greift auf param_sliders zu
        ui_components = {
            'model_line': self.model_line if hasattr(self, 'model_line') else None,
            'mmproj_line': self.mmproj_line if hasattr(self, 'mmproj_line') else None,
            # Integer-Slider (param_sliders[key] = {"slider": DirectClickSlider, "edit": QLineEdit})
            'ctx_slider': self.param_sliders.get('-c', {}).get('slider'),
            'ctx_edit': self.param_sliders.get('-c', {}).get('edit'),
            'batch_slider': self.param_sliders.get('-b', {}).get('slider'),
            'batch_edit': self.param_sliders.get('-b', {}).get('edit'),
            'threads_slider': self.param_sliders.get('-t', {}).get('slider'),
            'threads_edit': self.param_sliders.get('-t', {}).get('edit'),
            'gpu_layers_slider': self.param_sliders.get('-ngl', {}).get('slider'),
            'gpu_layers_edit': self.param_sliders.get('-ngl', {}).get('edit'),
            # -ngl "all" Checkbox (wenn vorhanden)
            'ngl_all_checkbox': getattr(self, 'ngl_all_checkbox', None),
            'parallel_slider': self.param_sliders.get('-np', {}).get('slider'),
            'parallel_edit': self.param_sliders.get('-np', {}).get('edit'),
            # Float-Slider (gleiche Struktur)
            'temp_slider': self.param_sliders.get('--temp', {}).get('slider'),
            'temp_edit': self.param_sliders.get('--temp', {}).get('edit'),
            'top_p_slider': self.param_sliders.get('--top-p', {}).get('slider'),
            'top_p_edit': self.param_sliders.get('--top-p', {}).get('edit'),
            'repeat_penalty_slider': self.param_sliders.get('--repeat-penalty', {}).get('slider'),
            'repeat_penalty_edit': self.param_sliders.get('--repeat-penalty', {}).get('edit'),
            # ComboBox (param_sliders[key] = {"combo": QComboBox})
            'cache_type_k_combo': self.param_sliders.get('--cache-type-k', {}).get('combo'),
            'cache_type_v_combo': self.param_sliders.get('--cache-type-v', {}).get('combo'),
            'flash_attn_combo': self.param_sliders.get('--flash-attn', {}).get('combo'),
            # Text Input (param_sliders[key] = {"edit": QLineEdit})
            'host_edit': self.param_sliders.get('--host', {}).get('edit'),
            'save_path_edit': self.param_sliders.get('--slot-save-path', {}).get('edit'),
        }
        
         # Flag setzen um zu verhindern dass on_model_selected() den Slider überschreibt
        self.loading_running_args = True
        
        external_args, model_path, exe_path, pid_found = read_and_apply_running_args(
            self
        )
        
        if not pid_found:
            self.loading_running_args = False  # Reset auch im Fehlerfall
            if show_dialogs:
                QMessageBox.warning(self, translatable("msg_no_running_process_title"),
                                  translatable("msg_no_llama_server_found"))
            return False
        
         # Modell-Pfad aufteilen in Verzeichnis + Dateiname
        if model_path:
            import os
            model_dir = os.path.dirname(model_path)
            model_name = os.path.basename(model_path)
            
            # Setze "Modelle"-Feld (Verzeichnis) und internes Attribut
            if hasattr(self, 'model_line'):
                self.model_line.setText(model_dir)
            
            # Modell-Verzeichnis aktualisieren und ComboBox neu laden
            if hasattr(self, 'model_directory'):
                self.model_directory = model_dir
 
            
            # ComboBox neu füllen mit Modellen aus neuem Verzeichnis
            if hasattr(self, 'model_combo'):
                self.update_model_dropdown()
                
                # Jetzt nach model_name im UserRole suchen
                found_index = -1
                for i in range(self.model_combo.count()):
                    user_data = self.model_combo.itemData(i, role=Qt.ItemDataRole.UserRole)
                    if user_data and user_data == model_name:
                        found_index = i
                        break
                
                if found_index >= 0:
                    self.model_combo.setCurrentIndex(found_index)
                else:
                    # Falls Datei nicht in ComboBox ist, direkt den Dateinamen setzen
                    self.model_combo.setCurrentText(model_name)
                
                # Internes selected_model setzen (wird von get_current_args() benötigt)
                self.selected_model = model_path
        
         # Exe-Pfad setzen (falls vorhanden) - nur Verzeichnis ohne Filename
        if exe_path and hasattr(self, 'exe_line'):
            if model_path and str(model_path).lower().endswith('.basalt'):
                # Basalt-Server: exe_path ist das Venv-Python — daraus kein
                # llama_cpp_path ableiten. read_and_apply_running_args() hat
                # basalt_path auf die Installations-Root gesetzt.
                if getattr(self, 'basalt_path', None):
                    save_config({"basalt_path": self.basalt_path})
            else:
                import os
                norm = exe_path
                while norm.endswith('/llama-server'):
                    norm = os.path.dirname(norm)
                if 'build/bin' in norm:
                    norm = norm.split('build/bin')[0].rstrip('/')
                if 'build/' in norm:
                    norm = norm.split('build/')[0].rstrip('/')
                self.exe_line.setText(norm)
                # llama_cpp_path aktualisieren, damit nächster Start das richtige Binary lädt
                if hasattr(self, 'llama_cpp_path'):
                    self.llama_cpp_path = norm
                    save_config({"llama_cpp_path": norm})

        # exe_combo mit frischer Version-/Build-Zeit neu fuellen und die
        # adoptierte Engine wieder anwaehlen. Der Helper setzt auch
        # Cache-Typen + Engine-Panel fuer die resultierende Auswahl.
        is_basalt = bool(model_path) and \
            str(model_path).lower().endswith('.basalt')
        self._refresh_exe_combo("basalt" if is_basalt else "llama-server")
        
     # Externe Parameter anzeigen (nicht in APP verwaltet) – nur wenn es welche gibt
        if external_args and len(external_args) > 0:
            # Populiere das Custom Commands Feld anstelle eines Dialogs
            self._format_external_args_to_text(external_args)
        
        # Externe Parameter speichern für Debug-Ausgabe und Kommandozeilen-Generierung
        self.external_args = external_args
        
        # Debug-Bereich aktualisieren mit vollständiger Kommandozeile (inkl. externer Args)
        try:
            command = self.build_full_command()
            self.debug_text.setText(command)
        except Exception as e:
            self.debug_text.append(f"⚠️ {gettext('msg_debug_update_failed').format(error=e)}")
        
        if external_args is not None:
            self.debug_text.append(translatable("msg_loaded_params", pid=pid_found, count=len(external_args)))
        
        # Flag zurücksetzen – jetzt darf on_model_selected() wieder normal arbeiten
        self.loading_running_args = False
        
        # Parameter-Panel an das geladene Modell anpassen (Labels +
        # Sichtbarkeit) + KV-Combo fuellen (Basalt-Modus; der von
        # read_and_apply_running_args geroutete --kv-Wert ueberlebt die
        # Neufuellung, wenn er gueltig ist)
        from engines.command_builder import update_engine_param_ui, update_basalt_kv_options
        update_engine_param_ui(self)
        update_basalt_kv_options(self)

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

    def browse_llama_dir(self):
        from engines.command_builder import is_basalt_model, basalt_display_root
        if is_basalt_model(self):
            # Basalt-Modus: Installations-Root waehlen (enthaelt bin/basalt).
            # Der Wert geht nach basalt_path — NICHT nach llama_cpp_path.
            start = basalt_display_root(self) or str(Path.home())
            dialog = QFileDialog(self, gettext("dlg_select_basalt_dir"), start)
            dialog.setFileMode(QFileDialog.FileMode.Directory)
            if dialog.exec():
                selected_paths = dialog.selectedFiles()
                if selected_paths:
                    path = selected_paths[0]
                    self.basalt_path = path
                    save_config({"basalt_path": path})
                    self.exe_line.setText(path)
                    # Detected executables mit dem neuen Basalt-Root
                    # aktualisieren und die basalt-Engine anwaehlen.
                    self._refresh_exe_combo("basalt")
                    self.on_param_changed()
            return
        dialog = QFileDialog(self, gettext("dlg_select_llamacpp_dir"), self.llama_cpp_path)
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        if dialog.exec():
            selected_paths = dialog.selectedFiles()
            if selected_paths:
                path = selected_paths[0]
                self.exe_line.setText(path)
                self.llama_cpp_path = path
                save_config({"llama_cpp_path": path})
                # Detected executables mit dem neuen Verzeichnis
                # aktualisieren und die llama-server-Engine anwaehlen;
                # Cache-Typen und Engine-Panel zieht der Helper nach.
                self._refresh_exe_combo("llama-server")

    def browse_model_dir(self):
        dialog = QFileDialog(self, gettext("dlg_select_model_dir"), self.model_directory)
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        if dialog.exec():
            selected_paths = dialog.selectedFiles()
            if selected_paths:
                path = selected_paths[0]
                self.model_line.setText(path)
                self.model_directory = path
                self.debug_text.append(f"ℹ {gettext('msg_model_dir_changed').format(path=path)}")
                self.update_model_dropdown()

    def find_executables(self):
        exe_dir = Path(self.llama_cpp_path)
        if not exe_dir.exists():
            self.exe_combo.clear()
            # Anzeigetext uebersetzt, stabiler Marker in itemData (EXE_NOT_FOUND)
            self.exe_combo.addItem(gettext("exe_not_found"), EXE_NOT_FOUND)
            self._add_basalt_executable()
            return

        import sys
        print(f"[EXE-DEBUG] find_executables: exe_dir={exe_dir}", file=sys.stderr)
        
        # Show build directory structure
        build_dir = exe_dir / "build"
        if build_dir.exists():
            print(f"[EXE-DEBUG] === Build directory found: {build_dir} ===", file=sys.stderr)
            try:
                build_files = sorted([f.name for f in build_dir.iterdir() if f.is_file()])
                print(f"[EXE-DEBUG]   Build dir files ({len(build_files)}): {build_files[:20]}{'...' if len(build_files) > 20 else ''}", file=sys.stderr)
                build_bin = build_dir / "bin"
                if build_bin.exists():
                    build_bin_files = sorted([f.name for f in build_bin.iterdir() if f.is_file()])
                    print(f"[EXE-DEBUG]   Build/bin files ({len(build_bin_files)})", file=sys.stderr)
                else:
                    print(f"[EXE-DEBUG]   Build/bin does NOT exist", file=sys.stderr)
            except PermissionError:
                print(f"[EXE-DEBUG]   Permission denied: {build_dir}", file=sys.stderr)
        else:
            print(f"[EXE-DEBUG] === No build directory at {build_dir} ===", file=sys.stderr)
        
        executables = set()
        # Check root, build/, and build/bin/ subdirectories
        for search_dir in [exe_dir, exe_dir / "build", exe_dir / "build" / "bin"]:
            print(f"[EXE-DEBUG]   checking {search_dir} exists={search_dir.exists()} is_dir={search_dir.is_dir()}", file=sys.stderr)
            if search_dir.exists() and search_dir.is_dir():
                try:
                    for f in search_dir.iterdir():
                        if f.is_file() and f.name == "llama-server":
                            executables.add(f.name)
                except PermissionError:
                    print(f"[EXE-DEBUG] Keine Leserechte: {search_dir}", file=sys.stderr)

        self.exe_combo.clear()
        for name in sorted(executables):
            # Find full path in search order (root, build/, build/bin/)
            for search_dir in [exe_dir, exe_dir / "build", exe_dir / "build" / "bin"]:
                exe_path = search_dir / name
                if exe_path.exists():
                    add_exe_item(self.exe_combo, name, exe_path=str(exe_path))
                    break
            else:
                add_exe_item(self.exe_combo, name)
        self._add_basalt_executable()

    def _add_basalt_executable(self):
        """Basalt-Binary aus dem Basalt-Root unter 'Detected executables'
        auffuehren (eigener Root — liegt nicht unter llama_cpp_path).

        is_basalt_model() erkennt das Executable 'basalt' und schaltet damit
        das Parameter-Panel auf Basalt um; itemData traegt den volle Pfad.
        """
        try:
            from engines.command_builder import basalt_display_root
            root = basalt_display_root(self)
        except Exception:
            root = ""
        if not root:
            return
        if find_exe_by_name(self.exe_combo, "basalt") >= 0:
            return
        basalt_bin = Path(root) / "bin" / "basalt"
        if basalt_bin.is_file():
            add_exe_item(self.exe_combo, "basalt", exe_path=str(basalt_bin))

    def _refresh_exe_combo(self, select_engine: "str | None" = None):
        """Detected-executables-Combo neu fuellen (inkl. Version/Build-Zeit)
        und optional eine Engine als Auswahl setzen.

        Signale sind blockiert, damit on_exe_changed waehrend des Refreshs
        nicht dazwischenfunkt; Cache-Typ-Optionen und Engine-Panel werden
        fuer die resultierende Auswahl danach nachgezogen. select_engine:
        "basalt" / "llama-server" / None (erste verfuegbare Wahl).
        """
        try:
            self.exe_combo.blockSignals(True)
            try:
                self.find_executables()
                idx = (find_exe_by_name(self.exe_combo, select_engine)
                       if select_engine else -1)
                if idx < 0 and self.exe_combo.count() > 0:
                    idx = 0
                if idx >= 0:
                    self.exe_combo.setCurrentIndex(idx)
            finally:
                self.exe_combo.blockSignals(False)
        except Exception as e:
            try:
                self.debug_text.append(f"⚠ exe_combo-Refresh fehlgeschlagen: {e}")
            except Exception:
                pass
        # Cache-Typen + Engine-UI fuer die resultierende Auswahl nachziehen,
        # da blockSignals on_exe_changed unterdrueckt hat.
        self._sync_exe_dependent_ui()

    def _sync_exe_dependent_ui(self):
        """Cache-Typ-Optionen + Engine-Panel fuer das aktuell gewaehlte
        Executable aktualisieren (Pfad kommt aus dem Combo-itemData)."""
        try:
            if (self.exe_combo.count() > 0
                    and not combo_is_not_found(self.exe_combo)):
                exe_path = self.exe_combo.itemData(
                    self.exe_combo.currentIndex(),
                    role=Qt.ItemDataRole.UserRole)
                if exe_path and Path(exe_path).is_file():
                    self.update_cache_type_options(str(exe_path))
        except Exception:
            pass
        try:
            from engines.command_builder import update_engine_param_ui
            update_engine_param_ui(self)
        except Exception:
            pass

    def on_exe_changed(self, name: str):
        # Guard: Signal kann mit leerem String feuern beim ersten Mal
        if not name or name == "":
            return
        # Signal traegt den (ggf. angereicherten) Anzeigetext — interne
        # Logik arbeitet mit dem klaren Namen.
        name = exe_display_name(name)
        # Guard: Placeholder-Eintrag (keine Engine gefunden) ist keine
        # echte Auswahl — sonst landet ein Fantasie-Pfad in der Config.
        # Der Anzeigetext ist uebersetzt, daher der stable Check ueber den
        # Marker in itemData (bzw. den Marker direkt bei programmatischem
        # Aufruf).
        if name == EXE_NOT_FOUND or combo_is_not_found(self.exe_combo):
            return
        
        import sys
        # exe_line ist die autoritative Quelle (von _switch_to_fork oder browse_llama_dir gesetzt)
        exe_full_path = None
        if hasattr(self, 'exe_line') and self.exe_line.text():
            candidate = Path(self.exe_line.text())
            if candidate.exists() and candidate.is_file():
                exe_full_path = candidate
                print(f"[EXE-CHANGE] exe_line ist Datei: {exe_full_path}", file=sys.stderr)
            else:
                print(f"[EXE-CHANGE] exe_line ist kein File: {candidate} (exists={candidate.exists()}, is_file={candidate.is_file()})", file=sys.stderr)
        
        if exe_full_path is None:
            # itemData des Combo-Eintrags: voller Pfad aus find_executables
            # (llama-server ggf. unter build/bin/, basalt unter <root>/bin/ —
            # liegt NICHT unter llama_cpp_path, daher dort sonst nicht findbar)
            try:
                from PyQt6.QtCore import Qt
                user_path = self.exe_combo.itemData(
                    self.exe_combo.currentIndex(),
                    role=Qt.ItemDataRole.UserRole)
                if user_path and Path(user_path).is_file():
                    exe_full_path = Path(user_path)
                    print(f"[EXE-CHANGE] itemData: {exe_full_path}", file=sys.stderr)
            except Exception as e:
                print(f"[EXE-CHANGE] itemData-Fehler: {e}", file=sys.stderr)
        
        if exe_full_path is None:
            # Fallback: konstruiere Pfad aus llama_cpp_path
            exe_full_path = Path(self.llama_cpp_path) / name
            print(f"[EXE-CHANGE] Fallback: {exe_full_path}", file=sys.stderr)
            # Check build/, then build/bin/
            build_dir = Path(self.llama_cpp_path) / "build" / name
            build_bin = Path(self.llama_cpp_path) / "build" / "bin" / name
            if build_dir.exists():
                exe_full_path = build_dir
                print(f"[EXE-CHANGE] build/ existiert: {exe_full_path}", file=sys.stderr)
            elif build_bin.exists():
                exe_full_path = build_bin
                print(f"[EXE-CHANGE] build/bin/ existiert: {exe_full_path}", file=sys.stderr)
        
        save_config({
            "llama_cpp_path": self.llama_cpp_path,
            "selected_executable": str(exe_full_path),  # Key muss mit load_config() übereinstimmen
        })
        
        # Cache-Type Optionen immer aktualisieren
        self.update_cache_type_options(str(exe_full_path))
        
        # Parameter-Panel an die Engine anpassen (Labels + Sichtbarkeit)
        from engines.command_builder import update_engine_param_ui
        update_engine_param_ui(self)
    
    def update_cache_type_options(self, binary_path: str, preset_values: dict = None):
        """
        Extrahiert dynamisch die allowed values für cache-type-k und cache-type-v
        aus llama-server --help und aktualisiert die ComboBoxen.
        
        preset_values kann cache-type-k/v Werte enthalten, die als Extras in die
        ComboBoxen aufgenommen werden (wenn sie nicht in --help Optionen sind).
        
        Args:
            binary_path: Pfad zum llama-server Binary
            preset_values: Dict mit optional 'cache-type-k' and 'cache-type-v' Keys
        """
        if not Path(binary_path).exists():
            return
        
        # Guard-Flag: verhindert dass on_param_changed während des Refreshs feuert
        self._updating_cache_type = True
        try:
            options = parse_cache_type_options(binary_path)
            
            # BEIDE Combos gleichzeitig blockieren, bevor irgendeine Änderung passiert
            combo_k = self.param_sliders.get('--cache-type-k', {}).get('combo')
            combo_v = self.param_sliders.get('--cache-type-v', {}).get('combo')
            if combo_k:
                combo_k.blockSignals(True)
            if combo_v:
                combo_v.blockSignals(True)
            
            # Cache-Type K ComboBox aktualisieren
            if combo_k:
                saved_k = combo_k.currentText()
                combo_k.clear()
                for opt in options.get('k', ['f16']):
                    combo_k.addItem(opt)
                if saved_k and saved_k not in options.get('k', []):
                    combo_k.addItem(saved_k)
                idx = combo_k.findText(saved_k)
                if idx >= 0:
                    combo_k.setCurrentIndex(idx)
                else:
                    combo_k.setCurrentIndex(0)
            
            # Cache-Type V ComboBox aktualisieren
            if combo_v:
                saved_v = combo_v.currentText()
                combo_v.clear()
                for opt in options.get('v', ['f16']):
                    combo_v.addItem(opt)
                if saved_v and saved_v not in options.get('v', []):
                    combo_v.addItem(saved_v)
                idx = combo_v.findText(saved_v)
                if idx >= 0:
                    combo_v.setCurrentIndex(idx)
                else:
                    combo_v.setCurrentIndex(0)
                    
            # Signale NACHDEM beide Combos vollständig restauriert sind
            if combo_k:
                combo_k.blockSignals(False)
            if combo_v:
                combo_v.blockSignals(False)
                        
        except Exception as e:
            self.debug_text.append(gettext("msg_cache_type_load_failed").format(error=e))
        finally:
            self._updating_cache_type = False
    
    def browse_path(self, line_edit: QLineEdit, start_dir: str):
        dialog = QFileDialog(self, gettext("dlg_select_path"), start_dir)
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        if dialog.exec():
            selected_paths = dialog.selectedFiles()
            if selected_paths:
                line_edit.setText(selected_paths[0])
    
    def on_select_benchmark_file(self, line_edit: QLineEdit):
        """Dateidialog für Benchmark File öffnen"""
        from PyQt6.QtWidgets import QFileDialog
        
        dialog = QFileDialog(self, gettext("dlg_select_benchmark_file"), str(Path.home()))
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        dialog.setNameFilters([gettext("filter_all_files")])
        
        if dialog.exec():
            selected_files = dialog.selectedFiles()
            if selected_files:
                filepath = selected_files[0]
                line_edit.setText(filepath)
                
                # Speichere Dateipfad in Config
                try:
                    config_path = Path.home() / ".llauncher" / "config.json"
                    with open(config_path, 'r') as f:
                        config = json.load(f)
                    if "benchmark" not in config:
                        config["benchmark"] = {}
                    config["benchmark"]["benchmark_file_path"] = filepath
                    with open(config_path, 'w') as f:
                        json.dump(config, f, indent=2)
                except Exception as e:
                    self.debug_text.append(f"⚠️ {gettext('msg_config_save_failed').format(error=e)}")
                
                # Debug-Output mit Dateiinfo
                try:
                    import subprocess
                    import os
                    
                    file_size = os.path.getsize(filepath)
                    size_str = _format_file_size(file_size)
                    
                    # file command ausführen
                    try:
                        file_result = subprocess.run(['file', '-b', filepath], capture_output=True, text=True, timeout=2)
                        file_desc = file_result.stdout.strip() if file_result.returncode == 0 else gettext("msg_unknown")
                    except:
                        file_desc = gettext("msg_unavailable")
                    
                    # MIME Type
                    try:
                        mime_result = subprocess.run(['file', '-b', '--mime-type', filepath], capture_output=True, text=True, timeout=2)
                        mime_type = mime_result.stdout.strip() if mime_result.returncode == 0 else gettext("msg_unknown")
                    except:
                        mime_type = gettext("msg_unavailable")
                    
                    self.debug_text.append(gettext("debug_benchmark_file_saved").format(path=filepath))
                    self.debug_text.append(gettext("debug_arrow_size").format(size=size_str))
                    self.debug_text.append(gettext("debug_arrow_file").format(desc=file_desc))
                    self.debug_text.append(gettext("debug_arrow_mime").format(mime=mime_type))
                    self.debug_text.append(gettext("debug_benchmark_saved_to_config"))
                    
                except Exception as e:
                    self.debug_text.append(f"⚠️ {gettext('msg_file_info_read_failed').format(error=e)}")
    
    def on_clear_benchmark_file(self, line_edit: QLineEdit):
        """Benchmark File Field leeren"""
        line_edit.setText("")
        
        # Lösche Dateipfad aus Config
        try:
            config_path = Path.home() / ".llauncher" / "config.json"
            with open(config_path, 'r') as f:
                config = json.load(f)
            if "benchmark" in config and "benchmark_file_path" in config["benchmark"]:
                del config["benchmark"]["benchmark_file_path"]
                with open(config_path, 'w') as f:
                    json.dump(config, f, indent=2)
        except Exception as e:
            self.debug_text.append(f"⚠️ {gettext('msg_config_update_failed').format(error=e)}")
        
        self.debug_text.append(f"ℹ {gettext('debug_benchmark_file_none')}")
    
    def _format_file_size(self, size_bytes: int) -> str:
        """Größe in lesbarem Format ausgeben"""
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size_bytes < 1024:
                return f"{size_bytes:.1f} {unit}" if unit != 'B' else f"{size_bytes} {unit}"
            size_bytes /= 1024
        return f"{size_bytes:.1f} TB"
    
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

    def _get_vram_estimate_gb(self) -> float:
        """Return estimated VRAM usage in GB based on current model + params.

        Uses estimate_vram_from_preset() (same as headless --estimatevram and
        _display_vram_estimate()) so nemotron_h_moe models get the /slots
        override for actual token usage, giving consistent results everywhere.
        """
        info = getattr(self, '_model_info', None)
        if not info or not info.get('file_size'):
            return 0.0

        params = self._read_vram_params(info)
        ngl = params["ngl"]
        if ngl == 0:
            return 0.0  # CPU mode

        try:
            from engines.gguf_utils import estimate_vram_from_preset

            vbr_cal = getattr(self, '_calibrated_v_bytes', None)
            preset_like = {
                "selected_model": self.selected_model or "",
                "mmproj_path": getattr(self, 'mmproj_line', None) and self.mmproj_line.text().strip() or "",
                "params": {
                    "-c": params["ctx_size"],
                    "-np": params["np_slots"],
                    "-ngl": ngl if ngl < 0 else int(ngl),
                    "--cache-type-k": params["cache_type_k"],
                    "--cache-type-v": params["cache_type_v"],
                    "--host": getattr(self, "param_sliders", {}).get("--host", {}).get("edit", None) and self.param_sliders["--host"]["edit"].text().strip() or "localhost",
                },
            }
            vram = estimate_vram_from_preset(preset_like, calibrated_v_bytes=vbr_cal)
            return vram["total_vram_mb"] / 1024
        except Exception:
            return 0.0

    def update_status_from_slots(self, slots: dict) -> None:
        """Live-Idle/Running-Status aus der /slots-API (GPUMonitor-Poll).

        Log-Marker allein sind nicht zuverlässig: "n_gen =" erscheint erst
        ab ~100 Token, "prompt processing, n_tokens" erst ab 3 s Prefill —
        kurze Requests liefern auf INFO-Level keinen Start-Marker, und der
        Status bliebe fälschlich auf Idle. /slots.is_processing ist
        build-unabhängig und deckt jeden Request ab.

        Greift nur, wenn der eigene Server geladen ist (_server_ready) und
        kein Benchmark läuft — sonst würden Start-/Stop-Status überschrieben.
        """
        if not getattr(self, '_server_ready', False):
            return
        if getattr(self, 'benchmark_running', False):
            return
        processing = bool(slots.get("any_processing", slots.get("is_processing", False)))
        if processing:
            self.status_label.setText(gettext("status_running"))
            self.status_label.setStyleSheet("color: green; font-weight: bold;")
            self._was_idle = False
        else:
            self.status_label.setText(gettext("status_idle"))
            self.status_label.setStyleSheet("color: green; font-weight: bold;")
            self._was_idle = True

    def update_gpu_display(self, data: dict) -> None:
        """Update the GPU stats label with current data + VRAM estimation."""
        # Live-Idle/Running aus /slots — auch ohne NVIDIA-Telemetrie relevant
        # (Slots-Updates können ohne total_mb eintreffen, z.B. macOS).
        slots_data = data.get("slots")
        if slots_data:
            self.update_status_from_slots(slots_data)
        if "total_mb" not in data:
            return  # Slot/API updates can arrive without NVIDIA telemetry.
        power_str = f"{data.get('power_draw', 0.0):.1f}W" if data.get("power_draw") else "--W"
        total_gb = data["total_mb"] / 1024
        used_gb = data["used_mb"] / 1024
        estimated_gb = self._get_vram_estimate_gb()

        if estimated_gb > 0:
            # Compare estimated against free VRAM (not total — overhead is included)
            free_gb = (data["total_mb"] - data["used_mb"]) / 1024
            if estimated_gb <= free_gb:
                status_html = '<span style="color: #66bb6a">✓</span>'
            elif estimated_gb <= total_gb:
                status_html = '<span style="color: #FF9800">⚠</span>'
            else:
                status_html = '<span style="color: #F44336">✗</span>'
            stats = (
                f"GPU: {data['gpu_usage']}% | VRAM: {estimated_gb:.1f}/{free_gb:.1f} GB {status_html} | "
                f"{used_gb:.1f}/{total_gb:.1f} GB | Temp: {data['temp']}°C | Power: {power_str}"
            )
            # Tooltip with estimation details
            self.stats_label.setToolTip(t(
                "tooltip_vram_estimate",
                estimated=estimated_gb, total=total_gb, free=free_gb
            ))
        else:
            stats = (
                f"GPU: {data['gpu_usage']}% | VRAM: {data['used_mb']}/{data['total_mb']}MB | "
                f"Temp: {data['temp']}°C | Power: {power_str}"
            )
            self.stats_label.setToolTip("")

        # Append live context usage from /slots API (only if server is actively processing)
        slots = data.get("slots")
        if slots:
            used = slots.get("used_tokens", 0)
            ctx = slots.get("ctx", 0)
            pct = (used / ctx * 100) if ctx > 0 else 0
            shed_offer = slots.get("shed_offer", 0)
            spec_type = slots.get("spec_type", "")

            # Calculate live B/v from GPU usage
            ctx_parts = [f"CX: {used:,}/{ctx:,} ({pct:.0f}%)"]
            gpu_used_mb = data.get("used_mb", 0)
            info = getattr(self, '_model_info', None)
            if (shed_offer > 0 and used > 0 and gpu_used_mb > 0 and
                    info and info.get("tensor_bytes", 0) > 0):
                vbr = get_vbr_degradation_info(gpu_used_mb, shed_offer, used, info)
                if vbr["bv_avg"] > 0:
                    ctx_parts.append(f"B/v: {vbr['bv_avg']:.3f}")
                    if vbr["layers_degraded"] > 0 and vbr["closest_tier"]:
                        ctx_parts.append(f"({vbr['layers_degraded']:.0f} ≈ {vbr['closest_tier']})")

            if spec_type:
                ctx_parts.append(spec_type)
            ctx_suffix = " | ".join(ctx_parts)
            stats = f"{stats} | {ctx_suffix}"

        self.stats_label.setText(stats)

    def _calibrate_vbr(self):
        """Query /slots API + nvidia-smi for live VBR degradation status.

        Uses shed_offer to count F16 layers, nvidia-smi for actual GPU usage,
        and back-calculates the effective B/v of degraded layers.
        kv_bpv from /slots is the entry type (always F16=16.0), not current state.
        """
        import urllib.request
        import urllib.error

        host = "127.0.0.1"
        port = "8080"

        # Read host/port from UI if set
        from ui.ui_helpers import sanitize_host, host_port

        host_edit = self.param_sliders.get("--host", {}).get("edit")
        if host_edit and host_edit.text().strip():
            host = sanitize_host(host_edit.text().strip())
            port = host_port(host_edit.text().strip())

        url = f"http://{host}:{port}/slots"
        self.debug_text.append(t("msg_vbr_calibrating", url=url))

        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                slots = json.loads(resp.read())
        except (urllib.error.URLError, OSError, json.JSONDecodeError, TimeoutError) as e:
            self.debug_text.append(t("msg_vbr_cal_error", error=str(e)))
            return

        active_slot = None
        for slot in slots:
            # Check for any token activity: prompt, processed, or decoded
            n_prompt = slot.get("n_prompt_tokens", 0)
            n_processed = slot.get("n_prompt_tokens_processed", 0)
            n_decoded = slot.get("next_token", [{}])[0].get("n_decoded", 0)
            if n_prompt > 0 or n_processed > 0 or n_decoded > 0:
                active_slot = slot
                break
        if active_slot is None:
            self.debug_text.append(t("msg_vbr_no_slot"))
            return

        kv_bpv = active_slot.get("kv_bpv", 0)
        n_prompt = active_slot.get("n_prompt_tokens", 0)
        n_processed = active_slot.get("n_prompt_tokens_processed", 0)
        n_decoded_slot = active_slot.get("next_token", [{}])[0].get("n_decoded", 0)
        # Use processed tokens (what's actually in the cache) + decoded
        n_tokens = max(n_processed, n_prompt) + n_decoded_slot

        # shed_offer: bytes freed if all F16 layers degrade to turbo8
        cotenancy = active_slot.get("cotenancy", {})
        shed_offer = cotenancy.get("shed_offer", 0)

        # Get GPU usage from nvidia-smi
        gpu_used_mb = None
        gpu_total_mb = None
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                parts = [p.strip() for p in result.stdout.strip().split(",")]
                gpu_used_mb = int(parts[0])
                gpu_total_mb = int(parts[1])
        except Exception:
            pass

        # K-cache type (q8_0 = 8.5 bpv)
        cache_k = self.param_sliders.get("--cache-type-k", {}).get("combo")
        cache_v = self.param_sliders.get("--cache-type-v", {}).get("combo")
        k_type = cache_k.currentText() if cache_k else "f16"
        v_type = cache_v.currentText() if cache_v else "f16"

        # Model info for back-calculation
        info = getattr(self, '_model_info', None)
        block_count = info.get("block_count", 1) if info else 1
        key_head_count = info.get("key_head_count", 4) if info else 4
        kv_head_dim = info.get("kv_head_dim", 256) if info else 256

        # Debug output header
        self.debug_text.append("")
        self.debug_text.append("  ┃ " + gettext("debug_vbr_analysis_header").format(tokens=n_tokens))
        self.debug_text.append("  ┃ " + gettext("debug_vbr_kv_bpv").format(kv_bpv=kv_bpv))
        if gpu_used_mb is not None:
            self.debug_text.append("  ┃ " + gettext("debug_vbr_gpu_used").format(used=gpu_used_mb/1024, total=gpu_total_mb/1024))

        v_bytes_per_value = 0.0
        layers_degraded = 0
        closest_tier = ""

        if gpu_used_mb is not None and info and info.get("tensor_bytes", 0) > 0 and shed_offer > 0:
            # Use get_vbr_degradation_info for F16/degraded layer split
            vbr = get_vbr_degradation_info(gpu_used_mb, shed_offer, n_tokens, info)
            layers_f16 = vbr["layers_f16"]
            layers_degraded = vbr["layers_degraded"]
            bv_avg = vbr["bv_avg"]
            bv_degraded = vbr["bv_degraded"]
            closest_tier = vbr["closest_tier"]

            self.debug_text.append("  ┃ " + gettext("debug_vbr_f16_layers").format(layers=layers_f16, count=block_count))
            self.debug_text.append("  ┃ " + gettext("debug_vbr_degraded").format(degraded=layers_degraded, count=block_count))

            if bv_avg > 0:
                # Use 1.02 for MoE (more compact tensor packing), 1.05 for others
                alignment_factor = 1.02 if info.get("arch") == "nemotron_h_moe" else 1.05
                cache_mb = gpu_used_mb - info.get("tensor_bytes", 0) * alignment_factor / (1024 * 1024) - 1024
                cache_f16_gb = n_tokens * key_head_count * kv_head_dim * 2.0 * 2 * block_count / (1024**3)
                cache_actual_gb = cache_mb / 1024
                degradation_pct = (1 - cache_actual_gb / cache_f16_gb) * 100 if cache_f16_gb > 0 else 0

                self.debug_text.append("  ┃ " + gettext("debug_vbr_cache_actual").format(actual=cache_actual_gb, f16=cache_f16_gb))
                self.debug_text.append(f"  ┃ Degradation: {degradation_pct:.0%}")
                self.debug_text.append("  ┃ " + gettext("debug_vbr_avg_bv").format(bv=bv_avg))

                if bv_degraded > 0 and closest_tier:
                    self.debug_text.append("  ┃ " + gettext("debug_vbr_degraded_bv").format(bv=bv_degraded, tier=closest_tier))
                    v_bytes_per_value = bv_degraded
                else:
                    v_bytes_per_value = bv_avg

                # --- VBR Simulation using vbr_calc ---
                try:
                    from engines.vbr_calc import simulate_vbr, simulate_vbr_nemotron, effective_degradation
                    total_vram_bytes = gpu_total_mb * 1024 * 1024

                    # Use nemotron-specific wrapper for nemotron_h_moe models
                    if info.get("arch") == "nemotron_h_moe":
                        kv_sim, kv_budget, tiers = simulate_vbr_nemotron(
                            total_vram_bytes, info,
                            active_slot.get("n_ctx", 262144),
                            block_count, key_head_count, kv_head_dim,
                        )
                    else:
                        weights_bytes = info.get("tensor_bytes", 0)
                        kv_sim, kv_budget, tiers = simulate_vbr(
                            total_vram_bytes, weights_bytes,
                            active_slot.get("n_ctx", 262144),
                            block_count, key_head_count, kv_head_dim,
                        )

                    # Count tiers
                    tier_counts = {}
                    for tier in tiers:
                        tier_counts[tier.name] = tier_counts.get(tier.name, 0) + 1
                    tier_summary = ", ".join(f"{k}: {v}" for k, v in sorted(tier_counts.items()))

                    self.debug_text.append(f"  ┃ VBR Simulation:")
                    self.debug_text.append(f"  ┃   Budget: {kv_budget/1024**3:.2f} GB, Cache: {kv_sim/1024**3:.2f} GB")
                    self.debug_text.append("  ┃ " + gettext("debug_vbr_simulation_tiers").format(tiers=tier_summary))

                except ImportError:
                    pass
                except Exception as e:
                    self.debug_text.append("  ┃ " + gettext("debug_vbr_simulation_error").format(error=e))

            else:
                self.debug_text.append("  ┃ " + gettext("debug_vbr_no_cache_data"))
        else:
            # Fallback: use kv_bpv isolation
            k_bpv_map = {"f16": 16.0, "q8_0": 8.5, "q4_0": 6.625, "q5_0": 7.125, "q5_1": 7.625}
            k_bpv = k_bpv_map.get(k_type, 16.0)
            self.debug_text.append("  ┃ " + gettext("debug_vbr_f16_layers").format(layers=block_count, count=block_count))
            self.debug_text.append("  ┃ " + gettext("debug_vbr_degraded").format(degraded=0, count=block_count))
            v_bpv = (kv_bpv * 2) - k_bpv
            v_bytes_per_value = v_bpv / 8.0
            self.debug_text.append(f"  ┃ Fallback: V={v_bpv:.2f} bpv ({v_bytes_per_value:.4f} B/v)")

        # Store calibrated value for use in VRAM estimate
        self._calibrated_v_bytes = v_bytes_per_value

        # Re-run VRAM estimate with calibrated value
        if info:
            self._display_vram_estimate(info)

    def _read_vram_params(self, model_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Read current UI parameter values for VRAM estimation.

        For nemotron_h_moe models, uses actual token count from running server
        instead of slider maximum — cache scales with real tokens, not the
        configured context limit.

        For all other models, uses the slider maximum (original behavior).

        Args:
            model_info: Optional model info dict. If provided and arch is
                nemotron_h_moe, uses actual token count from /slots.

        Returns a dict with ctx_size, ngl, np_slots, cache_type_k, cache_type_v, mmproj_size.
        """
        params: Dict[str, Any] = {
            "ctx_size": 4096,
            "ngl": 0,
            "np_slots": 1,
            "cache_type_k": "f16",
            "cache_type_v": "f16",
            "mmproj_size": 0,
        }

        param_sliders = getattr(self, 'param_sliders', None)
        if not param_sliders:
            return params

        # ctx_size — start with slider value
        c_slider = param_sliders.get("-c", {})
        if c_slider:
            s = c_slider.get("slider")
            if s:
                params["ctx_size"] = s.value()

        # Override ctx_size with actual token count — ONLY for nemotron_h_moe
        if model_info and model_info.get("arch") == "nemotron_h_moe":
            slots_info = self._query_slots_tokens()
            if slots_info and slots_info.get("used_tokens", 0) > 0:
                params["ctx_size"] = slots_info["used_tokens"]

        # ngl
        ngl_slider = param_sliders.get("-ngl", {})
        if ngl_slider:
            s = ngl_slider.get("slider")
            if s:
                params["ngl"] = s.value()
            if hasattr(self, "ngl_all_checkbox") and self.ngl_all_checkbox.isChecked():
                params["ngl"] = -1

        # np_slots
        np_slider = param_sliders.get("-np", {})
        if np_slider:
            s = np_slider.get("slider")
            if s:
                params["np_slots"] = s.value()

        # cache types
        k_combo = param_sliders.get("--cache-type-k", {}).get("combo")
        params["cache_type_k"] = k_combo.currentText() if k_combo else "f16"
        v_combo = param_sliders.get("--cache-type-v", {}).get("combo")
        params["cache_type_v"] = v_combo.currentText() if v_combo else "f16"

        # mmproj
        mmproj = getattr(self, 'mmproj_line', None)
        if mmproj and mmproj.text().strip():
            try:
                p = Path(mmproj.text().strip())
                if p.exists():
                    params["mmproj_size"] = p.stat().st_size
            except Exception:
                pass

        return params

    def _query_slots_tokens(self) -> Optional[Dict[str, Any]]:
        """Query the llama.cpp /slots API for current token usage.

        Returns a dict with ``used_tokens`` (prompt + decoded) or ``None``
        if the server is not reachable.
        """
        try:
            host = "localhost"
            port = "8080"
            from ui.ui_helpers import sanitize_host, host_port
            host_edit = getattr(self, "param_sliders", {}).get("--host", {}).get("edit")
            if host_edit:
                h = host_edit.text().strip()
                if h:
                    host = sanitize_host(h)
                    port = host_port(h)

            result = subprocess.run(
                ["curl", "-s", "--max-time", "2", f"http://{host}:{port}/slots"],
                capture_output=True, text=True, timeout=4,
            )
            if result.returncode != 0 or not result.stdout.strip():
                return None
            slots = json.loads(result.stdout)
            if not slots or not isinstance(slots, list):
                return None
            slot = slots[0]
            prompt = slot.get("n_prompt_tokens", 0)
            decoded = slot.get("next_token", [{}])[0].get("n_decoded", 0)
            return {"used_tokens": prompt + decoded}
        except Exception:
            return None

    def _display_vram_estimate(self, info: dict):
        """Display VRAM estimation in debug output (on model selection).

        Uses estimate_vram_from_preset() (same as headless mode) to ensure
        consistent results. Builds a preset-like dict from the current UI state.
        """
        params = self._read_vram_params(info)
        ngl = params["ngl"]
        ctx_size = params["ctx_size"]
        np_slots = params["np_slots"]
        cache_type_k = params["cache_type_k"]
        cache_type_v = params["cache_type_v"]
        mmproj_size = params["mmproj_size"]

        # Build a preset-like dict from UI state
        preset_like = {
            "selected_model": self.selected_model or "",
            "mmproj_path": getattr(self, 'mmproj_line', None) and self.mmproj_line.text().strip() or "",
            "params": {
                "-c": ctx_size,
                "-np": np_slots,
                "-ngl": ngl if ngl < 0 else int(ngl),
                "--cache-type-k": cache_type_k,
                "--cache-type-v": cache_type_v,
            },
        }

        from engines.gguf_utils import estimate_vram_from_preset
        vbr_cal = getattr(self, '_calibrated_v_bytes', None)
        try:
            vram = estimate_vram_from_preset(preset_like, calibrated_v_bytes=vbr_cal)
        except ValueError:
            # Fallback to direct estimate_vram if preset approach fails
            vram = estimate_vram(
                model_info=info, ngl=ngl, ctx_size=ctx_size,
                np_slots=np_slots, cache_type_k=cache_type_k, cache_type_v=cache_type_v,
                mmproj_size=mmproj_size,
                vbr_calibrated_v_bytes=vbr_cal,
            )

        estimated_gb = vram["total_vram_mb"] / 1024
        model_gb = vram["model_vram_mb"] / 1024
        cache_gb = vram["cache_vram_mb"] / 1024
        mmproj_gb = vram.get("mmproj_vram_mb", 0) / 1024
        overhead_gb = vram.get("overhead_mb", 0) / 1024

        gpu = read_gpu_vram()

        total_gb_text = ""
        fit = ""
        if gpu:
            total_gb = gpu["total_mb"] / 1024
            free_gb = gpu["free_mb"] / 1024
            total_gb_text = t("debug_vram_gpu_info", total_gb=total_gb, free_gb=free_gb)
            if estimated_gb > 0:
                if estimated_gb <= gpu["free_mb"] / 1024:
                    fit = t('debug_vram_fit')
                elif estimated_gb <= total_gb:
                    fit = t('debug_vram_partial')
                else:
                    fit = t('debug_vram_nofit')

        self.debug_text.append("")
        self.debug_text.append(f"  ┃ {t('debug_vram_section')}{total_gb_text}")

        if ngl == 0:
            self.debug_text.append(f"  ┃ {t('debug_vram_cpu_only')}")
        elif estimated_gb > 0 and gpu:
            self.debug_text.append(f"  ┃ {t('debug_vram_model')} {model_gb:.2f} GB ({vram['model_vram_mb']:.0f} MB)")
            self.debug_text.append(f"  ┃ {t('debug_vram_cache')} {cache_gb:.2f} GB ({vram['cache_vram_mb']:.0f} MB)")
            if mmproj_gb > 0:
                self.debug_text.append(f"  ┃ mmproj             {mmproj_gb:.2f} GB ({vram['mmproj_vram_mb']:.0f} MB)")
            self.debug_text.append(f"  ┃ overhead           {overhead_gb:.2f} GB ({vram.get('overhead_mb', 0):.0f} MB)")
            self.debug_text.append(f"  ┃ {t('debug_vram_total')} {estimated_gb:.2f} GB ({vram['total_vram_mb']:.0f} MB)")
            self.debug_text.append(f"  ┃ {fit}")

            ngl_display = "all" if ngl < 0 else str(ngl)
            cache_display = f"{cache_type_k}/{cache_type_v}"
            note = t("debug_vram_ngl_note").format(
                ngl=ngl_display, ctx=ctx_size, slots=np_slots, cache=cache_display
            )
            self.debug_text.append(f"  ┃ {note}")
        else:
            self.debug_text.append(f"  ┃ {t('debug_vram_unavailable')}")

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
    
    def on_benchmark_finished(self, tps, token_count):
        """Handle benchmark completion."""
        import re
        
        # Get last benchmark command from benchmark manager
        if hasattr(self, 'benchmark_manager'):
            full_command = self.benchmark_manager.get_last_benchmark_command()
        else:
            full_command = self.build_full_command()
        
        # Collect metrics from the benchmark runner. The thread lives on the
        # benchmark manager (its own self.bench_thread), NOT on the window —
        # window.bench_thread is never assigned, so reading it here silently
        # dropped all measured values (Basalt: empty table columns).
        json_metrics = {}
        _mgr = getattr(self, 'benchmark_manager', None)
        _runner = getattr(_mgr, 'bench_thread', None) if _mgr is not None else getattr(self, 'bench_thread', None)
        if _runner is not None and hasattr(_runner, '_metrics'):
            json_metrics = _runner._metrics.copy()  # Copy to avoid stale references
        
        # Parse server logs from debug text for accurate timing
        server_log_metrics = {}
        try:
            debug_text = self.debug_text.toPlainText()
            
            # Parse prompt eval time first (must be before 'eval time' to avoid matching partial)
            match = re.search(r'prompt\s+eval\s+time\s*[:=]\s*([\d.]+)\s+ms\s*/\s*(\d+)\s+tokens', debug_text, re.IGNORECASE)
            if match:
                server_log_metrics['prompt_eval_time_ms'] = float(match.group(1))
                server_log_metrics['prefill_tokens'] = int(match.group(2))
            
            # Parse eval time (generation) - check each line to avoid matching "prompt eval"
            lines = debug_text.split('\n')
            for line in lines:
                if 'eval time' in line and not 'prompt eval time' in line:
                    # Skip estimated values - prefer JSON metrics
                    if '[estimated]' in line:
                        continue
                    match = re.search(r'eval\s+time\s*[:=]\s*([\d.]+)\s+ms\s*/\s*(\d+)\s+tokens', line, re.IGNORECASE)
                    if match:
                        server_log_metrics['eval_time_ms'] = float(match.group(1))
                        server_log_metrics['gen_tokens'] = int(match.group(2))
                    break
            
            # Parse total time - skip estimated values
            match = re.search(r'total\s+time\s*[:=]\s*([\d.]+)\s+ms\s*/\s*(\d+)\s+tokens', debug_text, re.IGNORECASE)
            if match and '[estimated]' not in match.group(0):
                server_log_metrics['total_time_ms'] = float(match.group(1))
                server_log_metrics['total_tokens'] = int(match.group(2))
        except Exception as e:
            self.debug_text.append(gettext("msg_server_log_parse_failed").format(error=e) + "\n")
        
        # Basalt-Fallback: Die HTTP-Antwort brachte keine Timings (z. B.
        # übernommener Server im Standard-Modus). Die Engine-Zeile
        # "[server] ... done" in server.log hat die Zahlen — sie erreicht
        # debug_text erst verspätet ueber den Log-Tailer, also die Datei
        # direkt lesen. Nur wenn beide fehlen — sonst hat der HTTP-Wert
        # Vorrang.
        if json_metrics.get('prompt_eval_time') is None \
                and json_metrics.get('eval_time') is None:
            done_m = read_basalt_done_metrics()
            if done_m:
                for k, v in done_m.items():
                    server_log_metrics.setdefault(k, v)
        
        # Debug: show what was parsed
        if server_log_metrics:
            self.debug_text.append(f"[SERVER LOG METRICS PARSED] {server_log_metrics}")
        
        # Initialize details list
        details_lines = []
        
        # Priority: JSON metrics > server log metrics
        # JSON gives accurate HTTP timing; server logs are only used as fallback
        display_metrics = {}
        
        # Use JSON eval_time if available, otherwise server log
        json_eval_time = json_metrics.get('eval_time')
        if json_eval_time is not None and json_eval_time > 0:
            display_metrics['eval_time'] = json_eval_time
        elif server_log_metrics.get('eval_time_ms'):
            display_metrics['eval_time'] = server_log_metrics['eval_time_ms'] / 1000
        
        # Use JSON prompt_eval_time if available, otherwise server log
        json_prompt_eval_time = json_metrics.get('prompt_eval_time')
        if json_prompt_eval_time is not None and json_prompt_eval_time > 0:
            display_metrics['prompt_eval_time'] = json_prompt_eval_time
        elif server_log_metrics.get('prompt_eval_time_ms'):
            display_metrics['prompt_eval_time'] = server_log_metrics['prompt_eval_time_ms'] / 1000
        
        # Use JSON prefill_tokens if available, otherwise server log
        json_prefill_tokens = json_metrics.get('prefill_tokens')
        if json_prefill_tokens is not None and json_prefill_tokens > 0:
            display_metrics['prefill_tokens'] = json_prefill_tokens
        elif server_log_metrics.get('prefill_tokens'):
            display_metrics['prefill_tokens'] = server_log_metrics['prefill_tokens']
        
        # Use JSON total_time if available, otherwise server log
        json_total_time = json_metrics.get('total_time')
        if json_total_time is not None and json_total_time > 0:
            display_metrics['total_time'] = json_total_time
        elif server_log_metrics.get('total_time_ms'):
            display_metrics['total_time'] = server_log_metrics['total_time_ms'] / 1000
        
        # Use JSON total_tokens if available, otherwise server log
        json_total_tokens = json_metrics.get('total_tokens')
        if json_total_tokens is not None and json_total_tokens > 0:
            display_metrics['total_tokens'] = json_total_tokens
        elif server_log_metrics.get('total_tokens'):
            display_metrics['total_tokens'] = server_log_metrics['total_tokens']
        
           # Prompt eval (prefill)
        if display_metrics.get('prompt_eval_time'):
            pe_t = display_metrics['prompt_eval_time'] * 1000  # Convert to ms
            pe_tokens = display_metrics.get('prefill_tokens', 0)
            # Basalt: prompt_ms deckt nur die NEU gelesenen Tokens ab (der
            # gecachte Prefix ist gratis). Die TPS werden deshalb aus prompt_n
            # (Neu-Tokens) berechnet, nicht aus der Gesamtzahl — sonst bläht ein
            # Cache-Hit die Rate ins Millionental. llama.cpp liefert prompt_n
            # nicht -> Fallback auf die Gesamtzahl (unchanged behavior).
            pe_new = json_metrics.get('prefill_tokens_new')
            pe_cached = json_metrics.get('cache_tokens') or 0
            pe_read = pe_new if (pe_new is not None and pe_tokens and pe_new <= pe_tokens) else pe_tokens
            if pe_read > 0:
                pe_per_token_ms = (pe_t / pe_read)
                pe_tps = (pe_read / display_metrics['prompt_eval_time'])
            else:
                pe_per_token_ms = 0
                pe_tps = 0
            if pe_cached and pe_read < pe_tokens:
                details_lines.append(gettext("debug_bench_prompt_eval_cached").format(
                    time=pe_t/1000, tokens=pe_tokens, read=pe_read, cached=pe_cached,
                    ms=pe_per_token_ms, tps=pe_tps))
            else:
                details_lines.append(gettext("debug_bench_prompt_eval").format(
                    time=pe_t/1000, tokens=pe_tokens, ms=pe_per_token_ms, tps=pe_tps))
        
        # Generation time
        if display_metrics.get('eval_time'):
            gen_t = display_metrics['eval_time'] * 1000  # Convert to ms
            # Use JSON completion_tokens or fallback to token_count
            gen_tokens = json_metrics.get('completion_tokens') or server_log_metrics.get('gen_tokens') or token_count
            # Calculate from available data
            if display_metrics.get('eval_time') and gen_tokens > 0:
                gen_per_token_ms = (gen_t / gen_tokens)
                gen_tps = (gen_tokens / display_metrics['eval_time'])
            else:
                gen_per_token_ms = (gen_t / gen_tokens if gen_tokens > 0 else 0) * 1000
                gen_tps = (gen_tokens / gen_t if gen_t > 0 else 0)
            details_lines.append(gettext("debug_bench_gen").format(
                time=gen_t/1000, tokens=gen_tokens, ms=gen_per_token_ms, tps=gen_tps))
        
        # Total - prefer JSON total_time, fallback to server log
        display_total_tokens = display_metrics.get('total_tokens') or (server_log_metrics.get('total_tokens') or token_count)
        if display_metrics.get('total_time'):
            total_t = display_metrics['total_time']
            # Calculate from available data
            if display_metrics.get('total_time') and display_total_tokens > 0:
                total_per_token_ms = (total_t * 1000) / display_total_tokens
                total_tps = display_total_tokens / total_t
            else:
                total_per_token_ms = (total_t * 1000) / display_total_tokens if display_total_tokens > 0 else 0
                total_tps = display_total_tokens / total_t if total_t > 0 else 0
            source = "json" if json_metrics.get('total_time', 0) > 0 else (
                gettext("debug_bench_source_server_log") if server_log_metrics.get('total_time_ms')
                else gettext("debug_bench_source_measured"))
            details_lines.append(gettext("debug_bench_total").format(
                time=total_t, tokens=display_total_tokens, ms=total_per_token_ms,
                tps=total_tps, source=source) + "\n")
        
        # Join lines before using in debug output
        details = "\n".join(details_lines) if details_lines else gettext("msg_no_metrics")
        
        # Debug output for troubleshooting
        self.debug_text.append(f"\n[DEBUG DIALOG DETAILS]\n{details}\n\n[DEBUG JSON METRICS]\n{json_metrics}")
        
        # Use generation TPS from available data (JSON preferred, then server log, then calculated)
        json_eval_time = json_metrics.get('eval_time')
        json_completion_tokens = json_metrics.get('completion_tokens')
        if json_eval_time is not None and json_eval_time > 0 and json_completion_tokens is not None and json_completion_tokens > 0:
            display_tps = json_completion_tokens / json_eval_time
        elif server_log_metrics.get('eval_time_ms') and server_log_metrics.get('gen_tokens'):
            # Server log metrics are more accurate than JSON or HTTP fallback
            display_tps = server_log_metrics['gen_tokens'] / (server_log_metrics['eval_time_ms'] / 1000)
        elif 'gen_tps' in locals() and gen_tps > 0:
            display_tps = gen_tps
        else:
            display_tps = tps
        
        # Pass benchmark data to the dialog with preload/gen metrics
        ask_quality_and_save_benchmark(
            self,
            self.debug_text,
            self.status_label,
            display_tps,
            token_count,
            full_command,
            preload_time=display_metrics.get('prompt_eval_time'),
            preload_tokens=display_metrics.get('prefill_tokens'),
            preload_tps=pe_tps if 'pe_tps' in locals() else None,
            gen_time=display_metrics.get('eval_time'),
            gen_tokens=gen_tokens if 'gen_tokens' in locals() else None,
            gen_tps=gen_tps if 'gen_tps' in locals() else None,
        )
        
        # Disable cancel button and reset status after dialog closes
        if hasattr(self, 'cancel_bench_btn'):
            self.cancel_bench_btn.setEnabled(False)
        self.status_label.setText(gettext("status_ready"))
        
        # Progress bar stays visible - will be reset by check_existing_process()
    
    def on_benchmark_token_update(self, token_count: int):
        """Update progress bar with current token count."""
        if hasattr(self, 'bench_progress_bar'):
            # Use a reasonable max value based on typical benchmark token counts
            # Set max to 1024 tokens, clamp display to avoid overly long bars
            max_tokens = 1024
            display_value = min(token_count, max_tokens)
            self.bench_progress_bar.setValue(display_value)
            # Show token count as tooltip
            self.bench_progress_bar.setToolTip(f"Tokens: {token_count}")
    
    def _run_launch_cmd(self, key: str, command: str) -> int:
        """Führe ein Launch-Command sequenziell aus und gib den Exit-Code zurück.

        Wird synchron (blocking) ausgeführt — bewusst so, damit
        launch_cmd_start VOR dem Modell-Laden (im GUI-Thread, vor runner.start())
        und launch_cmd_finish NACH dem Laden (im Runner-Thread, via on_output)
        läuft, nicht parallel im Hintergrund. Beim finish-Run pausiert nur das
        Einlesen des Server-Outputs; der llama-server selbst läuft weiter.

        Output wird zeilenweise in den Debug-Text geleitet.
        """
        command = (command or "").strip()
        if not command:
            return 0

        label = {"launch_cmd_start": "start", "launch_cmd_finish": "finish"}.get(key, key)
        self.debug_text.append(f"\n[launch_cmd:{label}] $ {command}")
        self.debug_text.ensureCursorVisible()

        try:
            proc = subprocess.Popen(
                command,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except Exception as e:
            self.debug_text.append(f"[launch_cmd:{label}] ERROR: {e}")
            self.debug_text.ensureCursorVisible()
            sys.stderr.write(f"[launch_cmd:{label}] ERROR: {e}\n")
            sys.stderr.flush()
            return -1

        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.rstrip("\n")
                self.debug_text.append(f"  [launch_cmd:{label}] {line}")
                self.debug_text.ensureCursorVisible()
            return_code = proc.wait()
        except Exception as e:
            self.debug_text.append(f"[launch_cmd:{label}] ERROR: {e}")
            self.debug_text.ensureCursorVisible()
            sys.stderr.write(f"[launch_cmd:{label}] ERROR: {e}\n")
            sys.stderr.flush()
            return -1

        self.debug_text.append(f"[launch_cmd:{label}] exit code: {return_code}")
        self.debug_text.ensureCursorVisible()
        sys.stderr.write(f"[launch_cmd:{label}] exit code: {return_code}\n")
        sys.stderr.flush()
        return return_code

    def toggle_process(self, manual: bool = True):
        if hasattr(self, 'external_runner_pid') and self.external_runner_pid:
            # Externer Prozess stoppen über terminate_by_pid (SIGINT×2 → SIGTERM → SIGKILL)
            self.start_stop_btn.setText(gettext("btn_stop"))
            self.status_label.setText(gettext("status_stopping"))
            
            stopped = ProcessRunner.terminate_by_pid(self.external_runner_pid)

            if not stopped:

                self.status_label.setText(gettext("status_failed"))
                self._server_ready = False
                self.status_label.setStyleSheet("color: red; font-weight: bold;")
                self.start_stop_btn.setText(gettext("btn_start"))
                self.start_stop_btn.setObjectName("")
            else:
                self.external_runner_pid = None
                self.external_runner_args = None
                self._stop_server_log_tailer()

                self.status_label.setText(gettext("status_stopped"))
                self._server_ready = False
                self.status_label.setStyleSheet("")
                self.start_stop_btn.setText(gettext("btn_start"))
                self.start_stop_btn.setObjectName("")
            # Reset progress bar to 0% after stopping external process (SIGINT×2 → SIGTERM → SIGKILL)
            if hasattr(self, 'bench_progress_bar'):
                self.bench_progress_bar.setValue(0)
                self.bench_progress_bar.setToolTip(gettext("status_stopped"))
        elif self.runner and self.runner.isRunning():
            # Eigener Prozess stoppen - Button auf "Stoppe..." setzen, Status auch
            self.start_stop_btn.setText(gettext("btn_stop"))
            self.status_label.setText(gettext("status_stopping"))

            # Prozess stoppen (SIGINT → SIGINT → SIGTERM → SIGKILL)
            stopped = self.runner.terminate_process()
            if not stopped or not self.runner.wait(3000):
                self.status_label.setText(gettext("status_failed"))
                self._server_ready = False
                self.debug_text.append(gettext("msg_server_stop_failed_attached"))
                return
            
            # QThread warten bis er fertig ist (max 3 Sekunden für alle Signals)
            start_time = time.time()
            while self.runner.isRunning() and (time.time() - start_time) < 3:
                time.sleep(0.1)
            
            # Runner auf None setzen damit nächstes Starten korrekt funktioniert
            self.runner = None
            
            # Status nach erfolgreichem Stopp auf "Gestoppt" setzen, Button zurücksetzen
            self.status_label.setText(gettext("status_stopped"))
            self._server_ready = False
            self.status_label.setStyleSheet("")  # CSS reset
            self.start_stop_btn.setText(gettext("btn_start"))
            self.start_stop_btn.setObjectName("")
            # Reset progress bar to 0% after stopping internal process
            if hasattr(self, 'bench_progress_bar'):
                self.bench_progress_bar.setValue(0)
                self.bench_progress_bar.setToolTip(gettext("status_stopped"))
        else:
            # Starten - Status zuerst auf "Lade Modell..." setzen
            self.start_stop_btn.setText(gettext("btn_stop"))
            self.start_stop_btn.setObjectName("StartButton")
            self.status_label.setText(gettext("status_loading_model"))
            self.status_label.setStyleSheet("color: orange; font-weight: bold;")
            # /slots-Statuslogik (update_status_from_slots) erst wieder
            # aktivieren, wenn das Load-Signal im Output erscheint.
            self._server_ready = False

            # Auto-Restart-Guard zurücksetzen: jeder (Re)start armt die
            # Output-Regeln (output_rules.py) wieder ein.
            self._auto_restarting = False

            # Launch Commands aus config.json laden (Quelle der Wahrheit)
            try:
                cfg = load_config()
                launch_cmd_start = (cfg.get("launch_cmd_start") or "").strip()
                launch_cmd_finish = (cfg.get("launch_cmd_finish") or "").strip()
            except Exception:
                launch_cmd_start = ""
                launch_cmd_finish = ""

            # Preset-Override: "skip_launch_cmds" im aktiven Preset verhindert,
            # dass beide Skripte laufen (z.B. wenn das Modell zu viel VRAM frisst
            # und die GPU vor dem Start freigespart werden soll).
            if manual and self._current_preset \
                    and self._current_preset.get("skip_launch_cmds") \
                    and (launch_cmd_start or launch_cmd_finish):
                self.debug_text.append(gettext("msg_launch_cmds_skipped_preset"))
                launch_cmd_start = ""
                launch_cmd_finish = ""

            # launch_cmd_finish: läuft EINMAL, wenn "listening on http://" oder
            # "all slots are idle" im Prozess-Output erscheint (Modell geladen).
            # Nur bei manuellem Start. _finish_cmd=None → on_output springt übers.
            self._finish_cmd = launch_cmd_finish if (manual and launch_cmd_finish) else None
            self._finish_cmd_text = launch_cmd_finish

            # launch_cmd_start: sequenziell als ERSTER Schritt des manuellen Starts.
            # Fehler (Exit != 0) werden nur gewarnt — das Modell wird trotzdem geladen.
            if manual and launch_cmd_start:
                code = self._run_launch_cmd("launch_cmd_start", launch_cmd_start)
                if code != 0:
                    self.debug_text.append(gettext("msg_launch_cmd_start_failed").format(code=code))

            # argv-Liste direkt aus UI-Werten bauen — OHNE String-Roundtrip.
            # shlex.split(build_full_command()) würde Werte mit Leerzeichen
            # (z.B. --chat-template-kwargs '{"think": false}') in mehrere
            # argv-Elemente zerhacken, weil die Anzeige-Zeile nicht gequoted ist.
            from engines.command_builder import get_full_args, is_basalt_model, resolve_basalt
            args = get_full_args(self)
            args_str = " ".join(args)  # nur für Logging/Display

            # Modell-Check fuer BEIDE Engines: llama.cpp uebergibt das Modell per
            # `-m` (taucht damit in argv auf), Basalt per positionalem Argument
            # (kein `-m` in der argv-Liste).
            if not args or not self.selected_model:
                QMessageBox.warning(self, "llauncher", gettext("msg_no_model_selected"))
                self.start_stop_btn.setText(gettext("btn_start"))
                self.start_stop_btn.setObjectName("StopButton")
                self.status_label.setText("")
                return

            # Pre-Start Architektur-Check gegen das echte Binary (nur wenn nicht in statischer Liste).
            # Basalt-Modelle sind keine GGUF-Dateien — Check nur fuer llama.cpp.
            if self.selected_model and not is_basalt_model(self):
                try:
                    from engines.gguf_utils import check_model_architecture, get_binary_path, get_model_info as gguf_get_model_info
                    model_info = gguf_get_model_info(self.selected_model)
                    arch = (model_info.get('arch') or 'unknown').strip('\x00 ')
                    binary = get_binary_path(self)
                    # Dry-Run gegen das Binary — dauert max 2s, blockiert aber den UI-Thread
                    # kurz (User wartet eh auf den Start)
                    arch_check = check_model_architecture(arch, binary_path=binary, model_path=self.selected_model)
                    if arch_check:
                        arch_msg = gettext("msg_arch_unsupported").format(arch=arch_check)
                        QMessageBox.warning(self, gettext("msg_arch_unsupported_title"), arch_msg)
                        self.start_stop_btn.setText(gettext("btn_start"))
                        self.start_stop_btn.setObjectName("")
                        self.status_label.setText("")
                        return
                except Exception:
                    pass  # Check fehlgeschlagen → Start trotzdem erlauben
            
            # Crash-Dialog mit 5s Auto-Restart Timer
            class _CrashRestartDialog(QDialog):
                """Modal dialog: ask user to restart crashed process, auto-restart after 5s."""
                def __init__(self, parent, exit_code):
                    super().__init__(parent)
                    self.setWindowTitle(gettext("dialog_crash_title"))
                    self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
                    self.restart_requested = False
                    self._timeout = 5
                    self._remaining = self._timeout

                    layout = QVBoxLayout(self)
                    layout.setSpacing(10)

                    msg = gettext("msg_process_crashed").format(code=exit_code)
                    label = QLabel(msg)
                    label.setWordWrap(True)
                    layout.addWidget(label)

                    self.timer_label = QLabel(gettext("msg_restart_countdown").format(seconds=self._remaining))
                    self.timer_label.setStyleSheet("color: #FF9800; font-weight: bold;")
                    layout.addWidget(self.timer_label)

                    btn_layout = QHBoxLayout()
                    self.restart_btn = QPushButton(gettext("btn_restart"))
                    self.restart_btn.clicked.connect(self._on_restart)
                    btn_layout.addWidget(self.restart_btn)
                    cancel_btn = QPushButton(gettext("btn_cancel"))
                    cancel_btn.clicked.connect(self._on_cancel)
                    btn_layout.addWidget(cancel_btn)
                    layout.addLayout(btn_layout)

                    self.setMinimumWidth(420)
                    self._timer = QTimer(self)
                    self._timer.timeout.connect(self._tick)
                    self._timer.start(1000)

                def _tick(self):
                    self._remaining -= 1
                    if self._remaining <= 0:
                        self._timer.stop()
                        self.restart_requested = True
                        self.accept()
                    else:
                        self.timer_label.setText(gettext("msg_restart_countdown").format(seconds=self._remaining))

                def _on_restart(self):
                    self._timer.stop()
                    self.restart_requested = True
                    self.accept()

                def _on_cancel(self):
                    self._timer.stop()
                    self.restart_requested = False
                    self.reject()

            # Status auf "Fehlgeschlagen" setzen wenn Prozess fehlschlägt
            def on_process_finished(exit_code):
                if started_runner.stop_requested:
                    return
                print(f"[DEBUG on_process_finished] Exit code: {exit_code}")
                if exit_code != 0:
                    self._server_ready = False
                    sys.stderr.write(f"[llauncher] Process exited with code {exit_code}\n")
                    sys.stderr.write(f"[llauncher] Command: {args_str}\n\n")
                    sys.stderr.flush()

                    # Model-load error: Zeige Warnung und setze Modell zurück
                    if getattr(self, '_model_load_error', False):
                        try:
                            # Versuche Architektur aus GGUF zu lesen
                            from engines.gguf_utils import get_model_info as gguf_get_model_info
                            model_path = self.selected_model
                            if model_path:
                                arch = (gguf_get_model_info(model_path).get('arch') or 'unknown').strip('\x00 ')
                                arch_msg = gettext("msg_arch_unsupported").format(arch=arch)
                            else:
                                arch_msg = gettext("msg_model_load_failed")
                        except Exception:
                            arch_msg = gettext("msg_model_load_failed")
                        
                        QMessageBox.warning(
                            self,
                            gettext("msg_model_load_failed_title"),
                            arch_msg,
                        )
                        self.debug_text.append(f"\u26d4 {arch_msg}")
                    
                    # Signale trennen VOR runner=None, damit kein Signal-Handler
                    # mehr auf das ProcessRunner-Objekt zugreift (verhindert
                    # "QThread: Destroyed while thread is still running")
                    if hasattr(self, 'runner') and self.runner:
                        self.runner.finished_signal.disconnect()
                        self.runner.output_signal.disconnect()
                    if hasattr(self, 'runner') and self.runner:
                        self.runner = None

                    # Nicht-Modell-Load Fehler: Crash-Dialog mit Auto-Restart
                    if not getattr(self, '_model_load_error', False):
                        self.status_label.setText(gettext("status_failed"))
                        self.status_label.setStyleSheet("color: red; font-weight: bold;")
                        self.start_stop_btn.setText(gettext("btn_start"))
                        self.start_stop_btn.setObjectName("")
                        if hasattr(self, 'external_runner_pid') and self.external_runner_pid:
                            self.external_runner_pid = None
                        self.external_runner_args = None

                        dialog = _CrashRestartDialog(self, exit_code)
                        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.restart_requested:
                            # Prozess neu starten (manual=False → Launch-Commands
                            # werden NICHT erneut ausgeführt, nur der GUI-Start-Button)
                            self.debug_text.append(gettext("msg_crash_restart"))
                            self.toggle_process(manual=False)
            
            # Output überwachen für "all slots are idle" Signal
           # Output überwachen für "all slots are idle" Signal
            
            # Initialize idle state flag
            if not hasattr(self, '_was_idle'):
                self._was_idle = False

            # Model-load error detection flag
            self._model_load_error = False
            
            def on_output(line):
                # Parse progress from llama.cpp output: "prompt processing progress, n_tokens = 52544, batch.n_tokens = 32, progress = 0.999125"
                progress_match = re.search(r'progress\s*=\s*([0-9.]+)', line)
                if progress_match and hasattr(self, 'bench_progress_bar'):
                    try:
                        progress = float(progress_match.group(1))
                        # Update progress bar (0-1 scale)
                        self.bench_progress_bar.setValue(int(progress * 100))
                        self.bench_progress_bar.setToolTip(f"Progress: {progress:.2%}")
                    except (ValueError, TypeError):
                        pass

                # launch_cmd_finish: läuft EINMAL, wenn das Modell geladen ist
                # ("listening on http://" / "all slots are idle" in der Zeile).
                # Nur wenn bei manuellem Start gesetzt (_finish_cmd != None).
                # Läuft synchron (sequenziell) im Runner-Thread, damit der
                # Output im Debug-Text vor dem Statuswechsel erscheint.
                # NICHT mehr returnen: Die Zeile ist das einzige Load-Signal —
                # nach dem finish muss der Status unten trotzdem auf Idle
                # wechseln, sonst bleibt "Loading model..." stehen.
                _line_already_logged = False
                # Basalt-Ready-Zeile: "[server] ready    http://127.0.0.1:8080/v1 ..."
                _basalt_ready = "ready" in line and "http://" in line
                if getattr(self, '_finish_cmd', None) \
                        and not getattr(self, 'benchmark_running', False) \
                        and ("all slots are idle" in line or "listening on http://" in line
                             or _basalt_ready):
                    # Load-Signal-ZEILE zuerst loggen, dann finish ausführen —
                    # sonst steht der finish-Output im Debug-Text VOR der
                    # "listening on"-Zeile, die beim Lesen im Pipe-Puffer
                    # steckte und erst danach verarbeitet wurde.
                    self.debug_text.append(line)
                    _line_already_logged = True
                    self._finish_cmd = None
                    self._run_launch_cmd("launch_cmd_finish", getattr(self, '_finish_cmd_text', ''))

                # Load-Signal: Server bereit — ab jetzt darf die /slots-Polling-
                # Logik (update_status_from_slots) Running/Idle übernehmen.
                if "listening on http://" in line or "all slots are idle" in line or _basalt_ready:
                    self._server_ready = True

                # Status: Idle/Running nur über verlässliche Marker.
                #
                # ACHTUNG (llama.cpp neuere Builds): "all slots are idle" wird
                # nur noch auf TRACE-Level geloggt (SRV_TRC) — bei Default-
                # Loglevel (INFO) erscheint die Zeile NICHT mehr (bis b6000 war
                # es SRV_INF). Der einzige zuverlässige Idle-Marker war damit
                # weg, und die alte Regel "jede Zeile nach Idle → Running" liess
                # den Status nach beliebigem Log-Noise auf Running hängen.
                #
                # Marker (Stand build ~12359):
                #   Idle:    "listening on http://"  → Modell geladen (SRV_INF)
                #            "total time ="          → Request abgeschlossen
                #            (print_timings, SRV_INF — läuft für JEDEN Request)
                #            "all slots are idle"    → ältere Builds
                #   Running: "prompt processing, n_tokens" (Prefill, SRV_INF)
                #            "n_gen ="                     (Decode alle 3 s, SRV_INF)
                _bench_running = getattr(self, 'benchmark_running', False)
                if not _bench_running and ("all slots are idle" in line
                                           or "listening on http://" in line
                                           or "total time =" in line
                                           or _basalt_ready
                                           or "done  pp=" in line):
                    self.status_label.setText(gettext("status_idle"))
                    self.status_label.setStyleSheet("color: green; font-weight: bold;")
                    self._was_idle = True  # Mark that we're in idle state
                    if hasattr(self, 'bench_progress_bar'):
                        self.bench_progress_bar.setValue(100)
                        self.bench_progress_bar.setToolTip("")
                elif not _bench_running and ("prompt processing, n_tokens" in line
                                             or "n_gen =" in line
                                             or "[server] live |" in line
                                             or " read  pp=" in line):
                    # Echte Verarbeitungszeilen — NICHT jede Zeile: Log-Noise
                    # (Timing-Burst-Reste, Slot-Meldungen) darf den Status
                    # nicht auf Running schalten.
                    self.status_label.setText(gettext("status_running"))
                    self.status_label.setStyleSheet("color: green; font-weight: bold;")
                    self._was_idle = False
                
                # Model-load error detection: "error loading model" / "failed to load model"
                if "error loading model" in line or "failed to load model" in line:
                    self._model_load_error = True

                if not _line_already_logged:
                    self.debug_text.append(line)

                # Regelbasierte Output-Aktionen (output_rules.py): bei
                # Treffer z.B. Auto-Restart bei Image-Encoder-OutOfMemory.
                self._check_output_rules(line)
            
            # Pre-flight: --slot-save-path Verzeichnis prüfen und erstellen
            slot_path = None
            if "--slot-save-path" in args:
                idx = args.index("--slot-save-path")
                if idx + 1 < len(args):
                    slot_path = args[idx + 1]
            
            if slot_path:
                slot_dir = Path(slot_path)
                if not slot_dir.exists():
                    try:
                        slot_dir.mkdir(parents=True, exist_ok=True)
                        sys.stderr.write(f"[llauncher] Created slot-save directory: {slot_path}\n")
                    except OSError as e:
                        sys.stderr.write(f"[llauncher] WARNING: Could not create slot-save directory {slot_path}: {e}\n")
            
            # Prozess starten — bei Basalt der Installations-Root (dort liegen
            # bin/, serve/ und .venv/), sonst das Modell-Verzeichnis. Der
            # llama_cpp_path kann in einer reinen Basalt-Installation nicht
            # existieren; Popen scheitert sonst am nicht-existierenden cwd.
            if is_basalt_model(self):
                _basalt_info = resolve_basalt(self)
                workdir = _basalt_info.get("root") or str(Path(self.model_directory))
            else:
                workdir = str(Path(self.llama_cpp_path))
            # The runner truncates server.log on start and tails it itself —
            # the adopted-server tailer must not double-feed the console.
            self._stop_server_log_tailer()
            self.runner = ProcessRunner(args, workdir)
            started_runner = self.runner
            self.runner.output_signal.connect(on_output)
            self.runner.finished_signal.connect(on_process_finished)
            self.runner.start()

    def on_benchmark_output(self, text: str):
        """Handles benchmark output to prevent line-break issues in streaming mode."""
        if not text:
            return
        # Remove Think blocks and generic XML tags for clean streaming output
        cleaned_text = re.sub(r'</think>', ' ', text)
        cleaned_text = re.sub(r'<\w+>', ' ', cleaned_text)
        # Accumulate text without adding newlines between chunks
        # The benchmark thread already provides properly-formatted output
        self.debug_text.moveCursor(self.debug_text.textCursor().MoveOperation.End)
        self.debug_text.insertPlainText(cleaned_text)
        # Ensure scroll to bottom
        self.debug_text.ensureCursorVisible()

    def _get_free_gpu_memory(self) -> int:
        """Return free GPU memory in MB using nvidia-smi."""
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            free_mb = int(out.strip().splitlines()[0])
            return max(free_mb, 0)
        except Exception:
            # Fallback: assume a safe amount
            return 2048

    def copy_debug(self):
        self.debug_text.selectAll()
        self.debug_text.copy()

    def check_existing_process(self):
        """Prüft ob bereits ein llama-server läuft und passt UI entsprechend an."""
        from runtime.process_inspector import check_existing_process as pi_check
        pi_check(self)
        self._manage_server_log_tailer()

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
    
    def show_bench_context_menu(self, pos):
        """Zeigt Kontextmenü für Benchmark-Tabelle mit 'Kopieren' Option."""
        from PyQt6.QtGui import QClipboard
        
        index = self.bench_table.indexAt(pos)
        if not index.isValid():
            return
        
        row = index.row()
        col = index.column()
        
        # Nur 9. Spalte (Kommandozeile) ist kopierbar
        if col != 8:
            return
        
        command_item = self.bench_table.item(row, 8)
        command = command_item.text()
        
        # Ins Clipboard kopieren
        clipboard = QApplication.clipboard()
        clipboard.setText(command)
        
        # Visuelles Feedback: Zelle kurz weiß umranden
        from PyQt6.QtGui import QBrush, QColor
        
        original_brush = command_item.background()
        
        # Temporären Style für die Zelle setzen (weißer Hintergrund)
        brush = QBrush(QColor(255, 255, 255))
        command_item.setBackground(brush)
        
        # Feedback nach 300ms zurücksetzen
        QTimer.singleShot(300, lambda: command_item.setBackground(original_brush))

    # ----------------------------------------------------------------------
    # Helper: is there a running llama process that can be reused?
    # ----------------------------------------------------------------------
    def _model_is_already_loaded(self) -> bool:
        """Returns True if the ProcessRunner thread is alive and its command line contains the same executable we would use for a fresh run. This tells us whether we can skip the "-m" flag in the benchmark."""
        runner = getattr(self, "runner", None)
        if runner is None or not runner.isRunning():
            return False
        cmd = getattr(runner, "cmd", "")
        exe_path = str(Path(self.llama_cpp_path) / exe_display_name(self.exe_combo.currentText()))
       # Simple check - if the executable part matches we assume it's the same run.
        return exe_path in cmd
    
    def _append_text_inline(self, text: str):
        """Append text to debug_text - handles both inline and multi-line content."""
        # Debug: Log all received signals
        import sys
  
        
        # Use append for reliability with QTextEdit
        self.debug_text.append(text)

    def run_benchmark_streaming(self):
        """Run HTTP-based benchmark in streaming mode for live display."""
        if not hasattr(self, 'benchmark_manager'):
            from benchmark.benchmark_manager import BenchmarkManager
            self.benchmark_manager = BenchmarkManager(self)
        self.benchmark_manager.run_benchmark_streaming()

    def cancel_benchmark(self):
        """Cancel the currently running benchmark."""
        if not hasattr(self, 'benchmark_manager'):
            from benchmark.benchmark_manager import BenchmarkManager
            self.benchmark_manager = BenchmarkManager(self)
        self.benchmark_manager.cancel_benchmark()

    def edit_prompt_dialog(self):
        """Show dialog to edit benchmark prompt."""
        from PyQt6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QLabel, QTextEdit, QPushButton, QMessageBox
        from PyQt6.QtCore import Qt
        
        dialog = QDialog(self)
        dialog.setWindowTitle(gettext("dlg_edit_prompt_title"))
        dialog.setMinimumSize(700, 500)
        
        layout = QVBoxLayout(dialog)
        
        info_label = QLabel(gettext("benchmark_prompt_info"))
        layout.addWidget(info_label)
        
        config_path = Path.home() / ".llauncher" / "config.json"
        current_prompt = ""
        if config_path.exists():
            try:
                with open(config_path, 'r') as f:
                    config = json.load(f)
                current_prompt = config.get("benchmark", {}).get("prompt", "")
            except Exception as e:
                QMessageBox.warning(self, gettext("msg_error_title"), gettext("msg_config_read_failed").format(error=e))
        
        prompt_edit = QTextEdit()
        prompt_edit.setPlainText(current_prompt)
        prompt_edit.setPlaceholderText(gettext("placeholder_benchmark_prompt"))
        layout.addWidget(prompt_edit)
        
        btn_layout = QHBoxLayout()
        save_btn = QPushButton(gettext("save"))
        cancel_btn = QPushButton(gettext("cancel"))
        
        def on_save():
            new_prompt = prompt_edit.toPlainText()
            try:
                with open(config_path, 'r') as f:
                    config = json.load(f)
                if "benchmark" not in config:
                    config["benchmark"] = {}
                config["benchmark"]["prompt"] = new_prompt
                with open(config_path, 'w') as f:
                    json.dump(config, f, indent=2)
                dialog.accept()
            except Exception as e:
                QMessageBox.critical(self, gettext("msg_error_title"), gettext("msg_config_save_failed").format(error=e))
        
        save_btn.clicked.connect(on_save)
        cancel_btn.clicked.connect(dialog.reject)
        
        btn_layout.addWidget(save_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)
        
        dialog.exec()

    def run_benchmark(self):
        """Run HTTP-based benchmark in standard mode."""
        if not hasattr(self, 'benchmark_manager'):
            from benchmark.benchmark_manager import BenchmarkManager
            self.benchmark_manager = BenchmarkManager(self)
        self.benchmark_manager.run_benchmark()

    def _get_model_info(self) -> str:
        """Ermittelt Modellname + Parameter für Benchmark-Tabelle."""
        # 1. Prüfe ob ProcessRunner existiert (neuer Prozess gestartet)
        if self.runner and hasattr(self.runner, 'args') and self.runner.args:
            args = self.runner.args
            model_path = None
            params = []
            
            for i, arg in enumerate(args):
                if arg == "-m" and i + 1 < len(args):
                    model_path = Path(args[i + 1]).name
                elif arg.startswith("-") or arg.startswith("--"):
                    param_name = arg
                    param_value = None
                    if i + 1 < len(args) and not args[i + 1].startswith("-"):
                        param_value = args[i + 1]
                    
                    if param_value:
                        params.append(f"{param_name} {param_value}")
                    else:
                        params.append(param_name)
            
            if model_path:
                return f"{model_path} {' '.join(params)}"
        
        # 2. Prüfe ob Server bereits läuft (HTTP-Ping)
        server_info = fetch_running_model_info()
        if server_info and server_info.get("model_name"):
            params = server_info["params"]
            param_strs = []
            for key, value in params.items():
                param_strs.append(f"--{key} {value}")
            
            return f"{server_info['model_name']} {' '.join(param_strs)}"
        
        # 3. Fallback: UI-Werte (noch nicht geladen)
        model_name = (
            self.model_combo.currentText()
            if self.model_combo.currentText()
            else "Manuell"
        )
        
        args = self.get_current_args()
        params = []
        for i, arg in enumerate(args):
            if arg.startswith("-") or arg.startswith("--"):
                param_name = arg
                param_value = None
                if i + 1 < len(args) and not args[i + 1].startswith("-"):
                    param_value = args[i + 1]
                
                if param_value:
                    params.append(f"{param_name} {param_value}")
                else:
                    params.append(param_name)
        
        return f"{model_name} {' '.join(params)}"

    def _get_running_server_command(self) -> Optional[str]:
        """Liest Kommandozeile von laufendem llama-server Prozess aus /proc."""
        from runtime.process_inspector import get_running_server_command as pi_get_cmd
        return pi_get_cmd(self)
    
    def _finalize_benchmark(self, tps: float = 0.0, tokens: int = 0):
        self.status_label.setText(gettext("status_ready"))
        
        # Zuerst prüfen ob ein Server läuft und dessen Kommandozeile nehmen
        full_command = self._get_running_server_command()
        
        if not full_command:
            # Fallback auf UI-Werte wenn kein Server läuft
            full_command = self.build_full_command()
        
        ask_quality_and_save_benchmark(
            self,
            self.debug_text,
            self.status_label,
            tps,   # actual TPS from benchmark
            str(tokens), # actual token count
            full_command,
        )

    # save_benchmark jetzt in preset_manager.py ausgelagert
    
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

    # show_preset_args jetzt in preset_manager.py ausgelagert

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
    from core.i18n import I18nManager
    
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

    sys.exit(app.exec())
