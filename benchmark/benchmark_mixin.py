"""BenchmarkMixin — Benchmark-Ablauf, Prompt-Dialog und Benchmark-Dateiauswahl."""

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

from benchmark.basalt_log import read_basalt_done_metrics
from ui.preset_manager import ask_quality_and_save_benchmark
from ui.ui_helpers import _format_file_size

class BenchmarkMixin:
    """Benchmark-Ablauf, Prompt-Dialog und Benchmark-Dateiauswahl."""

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

    def run_benchmark(self):
        """Run HTTP-based benchmark in standard mode."""
        if not hasattr(self, 'benchmark_manager'):
            from benchmark.benchmark_manager import BenchmarkManager
            self.benchmark_manager = BenchmarkManager(self)
        self.benchmark_manager.run_benchmark()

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
        from engines.model_info_fetcher import fetch_running_model_info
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

    def _format_file_size(self, size_bytes: int) -> str:
        """Größe in lesbarem Format ausgeben"""
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size_bytes < 1024:
                return f"{size_bytes:.1f} {unit}" if unit != 'B' else f"{size_bytes} {unit}"
            size_bytes /= 1024
        return f"{size_bytes:.1f} TB"
