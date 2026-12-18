"""ProcessMixin — Prozess-Start/Stop, Exe-/Verzeichnis-Handling und Uebernehmen laufender Prozess-Args."""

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

from core.storage import load_config, save_config
from engines.gguf_utils import EXE_NOT_FOUND, add_exe_item, combo_is_not_found, exe_display_name, find_exe_by_name
from engines.help_parser import parse_cache_type_options
from runtime.process_runner import ProcessRunner

class ProcessMixin:
    """Prozess-Start/Stop, Exe-/Verzeichnis-Handling und Uebernehmen laufender Prozess-Args."""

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

    def check_existing_process(self):
        """Prüft ob bereits ein llama-server läuft und passt UI entsprechend an."""
        from runtime.process_inspector import check_existing_process as pi_check
        pi_check(self)
        self._manage_server_log_tailer()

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

    def _load_running_process_args_silent(self):
        """Lädt Parameter ohne Dialog – für automatischen Start-Lauf."""
        return self.load_running_process_args(show_dialogs=False)

    def on_check_process_click(self):
        """Ruft check_running_processes() auf und zeigt Output im Debug-Fenster."""
        from runtime.process_runner import check_running_processes
        
        try:
            output = check_running_processes()
            self.debug_text.append(output)
        except Exception as e:
            self.debug_text.append(gettext("msg_process_check_failed").format(error=e))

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

    def browse_path(self, line_edit: QLineEdit, start_dir: str):
        dialog = QFileDialog(self, gettext("dlg_select_path"), start_dir)
        dialog.setFileMode(QFileDialog.FileMode.Directory)
        if dialog.exec():
            selected_paths = dialog.selectedFiles()
            if selected_paths:
                line_edit.setText(selected_paths[0])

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
