#!/usr/bin/env python3
"""Process management and inspection for llauncher"""

import codecs
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
import shlex
import psutil
from PyQt6.QtCore import QThread, pyqtSignal, Qt

try:
    from core.i18n import I18nManager
    gettext = I18nManager.get_instance().gettext
except Exception:
    def gettext(key):
        return key


# Poll interval (seconds) while tailing the server log for the debug console
LOG_TAIL_POLL_S = 0.25

# Max bytes of existing log content replayed when adopting an already-running
# server; anything older is skipped and only new lines are followed.
LOG_TAIL_BACKREAD_BYTES = 256 * 1024


class ServerLogTailer(QThread):
    """Tails a server log file into the debug console.

    Complements ProcessRunner's own tailing for the case where the launcher
    did not start the server: after a GUI restart, the previously started
    Basalt/llama-server keeps running (detached) and keeps logging to
    ~/.llauncher/server.log. check_existing_process() adopts it, and this
    tailer replays its recent content (last LOG_TAIL_BACKREAD_BYTES, ending
    at a line boundary) and then follows it live until stop() is called.
    """
    output_signal = pyqtSignal(str)

    def __init__(self, path, poll_s: float = LOG_TAIL_POLL_S):
        super().__init__()
        self._path = Path(path)
        self._poll_s = poll_s
        self._stop_event = threading.Event()

    def stop(self):
        """Wake the poll loop; run() finishes within one poll interval."""
        self._stop_event.set()

    def run(self):
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        partial = ""
        offset = 0
        try:
            reader = open(self._path, "rb")
        except OSError:
            return
        try:
            # Replay recent history first: jump backread bytes behind EOF
            # and drop the partial line at the jump target.
            try:
                size = reader.seek(0, os.SEEK_END)
                if size > LOG_TAIL_BACKREAD_BYTES:
                    reader.seek(size - LOG_TAIL_BACKREAD_BYTES)
                    reader.readline()
                    offset = reader.tell()
                else:
                    reader.seek(0)   # size probe moved us to EOF; start over
            except OSError:
                pass
            while not self._stop_event.is_set():
                data = reader.read()
                if data:
                    offset += len(data)
                    lines = (partial + decoder.decode(data)).split("\n")
                    partial = lines.pop()
                    for line in lines:
                        self.output_signal.emit(line.strip())
                else:
                    # Nothing new: notice truncation underneath us (e.g. a
                    # fresh internal launch) and start over. Only catches
                    # truncations that a poll observes before new data pushes
                    # the size past the old offset — the GUI lifecycle stops
                    # this tailer before any internal launch, so the gap is
                    # theoretical.
                    try:
                        if os.fstat(reader.fileno()).st_size < offset:
                            reader.seek(0)
                            offset = 0
                            partial = ""
                            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                    except OSError:
                        break
                self._stop_event.wait(self._poll_s)
            tail = partial + decoder.decode(b"", final=True)
            if tail.strip():
                self.output_signal.emit(tail.strip())
        finally:
            reader.close()
            self.quit()


class ProcessRunner(QThread):
    output_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(int)

    def __init__(self, args: list[str], workdir: str):
        super().__init__()
        self.args = args
        self.workdir = workdir
        self._process = None
        self.stop_requested = False
        self._detach_event = threading.Event()
        self._log_path = None

    def start(self):
        """Start the process. Delegates to QThread's native threading."""
        super().start()

    def run(self) -> None:
        """Run the actual process in QThread's execution thread.

        stdout/stderr go to ~/.llauncher/server.log — NOT to a GUI-owned
        pipe. The child holds its own fd, so detaching at GUI close
        (force_exit) cannot break its output: with the old pipe setup the
        read end died with the GUI and Basalt's per-request progress logs
        then hit a BrokenPipeError, aborting every chat stream ("Stream
        connection lost ... session is gone") while the server was still
        running. The file is tailed here for the debug console and doubles
        as a post-mortem log of the last launch."""
        log_file = None
        try:
            # Resolved at call time (not module level) so tests that patch
            # Path.home keep the log inside their isolated home.
            log_dir = Path.home() / ".llauncher"
            log_dir.mkdir(parents=True, exist_ok=True)
            self._log_path = log_dir / "server.log"
            log_file = open(self._log_path, "wb")   # truncate: log of the last launch
        except OSError as e:
            self.output_signal.emit(f"WARNING: server log not writable ({e}); output not captured")
            self._log_path = None

        try:
            self._process = subprocess.Popen(
                self.args,
                stdout=log_file if log_file is not None else subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
                cwd=self.workdir,
                start_new_session=True,
            )
        except Exception as e:
            self.output_signal.emit(f"ERROR: {e}")
            self.finished_signal.emit(-1)
            return
        finally:
            if log_file is not None:
                # The child inherited its own fd; closing our copy is what
                # lets the log survive GUI teardown untouched.
                log_file.close()

        # Tail the log file until the child exits or we detach.
        reader = None
        if self._log_path is not None:
            try:
                reader = open(self._log_path, "rb")
            except OSError:
                reader = None
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        partial = ""
        try:
            while True:
                proc = self._process
                if proc is None:
                    break                       # detached via force_exit()
                data = reader.read() if reader is not None else b""
                if data:
                    lines = (partial + decoder.decode(data)).split("\n")
                    partial = lines.pop()       # last piece may be incomplete
                    for line in lines:
                        self.output_signal.emit(line.strip())
                if proc.poll() is not None:
                    # Child exited: one more read for its final buffered bytes.
                    if reader is not None:
                        data = reader.read()
                        if data:
                            lines = (partial + decoder.decode(data)).split("\n")
                            partial = lines.pop()
                            for line in lines:
                                self.output_signal.emit(line.strip())
                    break
                self._detach_event.wait(LOG_TAIL_POLL_S)
            tail = partial + decoder.decode(b"", final=True)
            if tail.strip():
                # trailing line without newline (readline() returned it too)
                self.output_signal.emit(tail.strip())

            if self._process:
                returncode = self._process.wait()
                self.finished_signal.emit(returncode)
            else:
                # Detached via force_exit() — don't emit an error, just finish
                self.finished_signal.emit(-2)
        except Exception as e:
            self.output_signal.emit(f"ERROR: {e}")
            self.finished_signal.emit(-1)
        finally:
            if reader is not None:
                reader.close()
            # Garantiert dass QThread-EventLoop gestoppt wird, bevor
            # run() zurückkehrt und das QThread-Objekt zerstört wird.
            # Verhindert "QThread: Destroyed while thread is still running".
            self.quit()

    def get_pid(self):
        """PID des laufenden Prozesses zurueckgeben"""
        if self._process and self._process.pid:
            return self._process.pid
        return None

    def get_args_from_proc(self) -> list[str]:
        """Return arguments of the running process on Linux and macOS."""
        pid = self.get_pid()
        if not pid:
            return []
        try:
            return psutil.Process(pid).cmdline()[1:]
        except psutil.Error:
            return []

    @staticmethod
    def terminate_by_pid(pid: int, timeout_sec: float = 3.0) -> bool:
        """Escalate signals and confirm termination without Linux /proc."""
        if pid is None:
            return True
        if pid <= 0 or pid == os.getpid():
            return False
        try:
            process = psutil.Process(pid)
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
                process.send_signal(sig)
                deadline = time.monotonic() + max(timeout_sec, 0.1)
                while True:
                    # Do not use Process.wait(): it can reap our Popen child
                    # before the runner thread has collected its exit code.
                    if not process.is_running() or process.status() == psutil.STATUS_ZOMBIE:
                        return True
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(0.05)
        except psutil.NoSuchProcess:
            return True
        except psutil.AccessDenied:
            return False
        return False

    def force_exit(self):
        """Detach from the process — don't kill it.

        The child's stdout/stderr point at ~/.llauncher/server.log (its own
        fd), not at a GUI-owned pipe: there is nothing to break, the child
        keeps logging after we let go. Just wake the tail loop and drop the
        reference so run() finishes without an error code.

        stop_requested marks the -2 finish as intentional: the GUI's
        on_process_finished guard then skips the crash dialog + auto-restart
        (which would loop forever — the detached server still holds the port,
        so every restart attempt dies with a bind error)."""
        self.stop_requested = True
        self._detach_event.set()
        if self._process and self._process.poll() is None:
            # Clear reference so run() loop sees None immediately
            self._process = None

    def terminate_process(self) -> bool:
        self.stop_requested = True
        if not self._process or self._process.poll() is not None:
            return True
        pid = self._process.pid
        print(f"Stopping process {pid}...")
        return self.terminate_by_pid(pid)


def find_llama_processes():
    """Find running server processes (llama-server or Basalt serve.server).

    Basalt: `basalt serve` re-exect as `python -m serve.server ...` — that
    process owns the HTTP API and the --port/--alias flags. The engine child
    (`basalt --serve --model ... --vision ...`) is a subprocess of the server
    and is deliberately NOT matched: adopting it would parse engine flags as
    server parameters (Load Process Args) and miss --port/--alias entirely.
    Shells mentioning a server in their arguments are not matched either.
    """
    pids = []
    try:
        for process in psutil.process_iter(['pid', 'name', 'cmdline']):
            try:
                info = process.info
                args = info['cmdline'] or []
                if not args:
                    continue
                executable = Path(args[0]).name
                if executable in ('llama-server', 'llama-server.exe'):
                    pids.append(info['pid'])
                elif len(args) >= 3 and args[1] == '-m' and args[2] == 'serve.server':
                    # Basalt server: `python -m serve.server ...`
                    pids.append(info['pid'])
            except psutil.Error:
                continue
    except (psutil.Error, OSError):
        # macOS may deny process enumeration inside a sandbox.
        pass
    return pids


def _find_basalt_root(model_path, exe_path, engine_bin=None):
    """Derive the Basalt installation root (the dir holding bin/basalt) from a
    running Basalt server. None if absent.

    Priority - the RUNNING server's own install beats where its model file
    happens to live (models are often pooled in a different installation):
      1. engine_bin: the server's --engine-bin, i.e. <root>/bin/basalt
      2. exe_path:   the running executable / venv python
      3. model_path: the model file location (<root>/models/X.basalt)
    First candidate whose <dir>/bin/basalt exists wins.
    """
    candidates = []
    if engine_bin:
        eb = Path(engine_bin)
        # <root>/bin/basalt -> root ist zwei Ebenen hoeher; <root>/bin auch
        candidates.append(eb.parent.parent)
        candidates.append(eb.parent)
    for p in (exe_path, model_path):
        if not p:
            continue
        d = Path(p).parent
        for _ in range(3):
            candidates.append(d)
            d = d.parent
    for d in candidates:
        try:
            if (d / 'bin' / 'basalt').is_file():
                return str(d)
        except OSError:
            continue
    # Nichts auf der Platte verifizierbar - strukturelle Root aus engine_bin.
    if engine_bin:
        root = Path(engine_bin).parent.parent
        if str(root) not in ('.', ''):  # nackter Name ('basalt') -> keine Root
            return str(root)
    return None


def check_running_processes():
    """Prueft ob ein llama-server Prozess laeuft und zeigt Details an."""
    pids = find_llama_processes()
    if not pids:
        return gettext("msg_no_llama_process")
    result = []
    for pid in pids:
        try:
            args = psutil.Process(pid).cmdline()
            result.append(f"PID {pid}: {shlex.join(args)}")
        except psutil.Error:
            result.append(f"PID {pid}: {gettext('msg_permission_denied')}")
    return '\n'.join(result)


def read_running_llama_args() -> tuple[dict, str, str, "str | None", int]:
    """Liest Parameter aus einem laufenden llama-server Prozess."""
    pids = find_llama_processes()
    if not pids:
        return None, None, None, None, False

    for pid in pids:
        try:
            process = psutil.Process(pid)
            args = process.cmdline()

            if len(args) < 2:
                continue

            exe_path = process.exe()
            model_path = None
            param_dict = {}
            engine_bin = None

            # Basalt server (`python -m serve.server ...`): the module prefix
            # is no argument, and --engine-bin is an internal wrapper path.
            start = 1
            if len(args) >= 3 and args[1] == '-m' and args[2] == 'serve.server':
                start = 3

            i = start
            while i < len(args):
                arg = args[i]
                if arg == '--engine-bin' and i + 1 < len(args):
                    # Interner Wrapper-Pfad, kein Server-Parameter - aber der
                    # direkteste Hinweis auf die Installations-Root.
                    engine_bin = args[i + 1]
                    i += 2
                    continue
                elif arg == '-m' and i + 1 < len(args):
                    model_path = args[i + 1]
                    param_dict['-m'] = args[i + 1]
                    i += 2
                elif arg == '--model' and i + 1 < len(args):
                    model_path = args[i + 1]
                    param_dict['--model'] = args[i + 1]
                    i += 2
                elif arg == '--mmproj' and i + 1 < len(args):
                    param_dict['--mmproj'] = args[i + 1]
                    i += 2
                elif arg.startswith('-') or arg.startswith('--'):
                    if i + 1 < len(args):
                        next_arg = args[i + 1]

                        # Lange Flags (--foo) sind immer Boolean-Flags ohne Wert
                        if next_arg.startswith('--'):
                            param_dict[arg] = True
                            i += 1

                        # Negative Zahlen (-1, -2) SIND Werte, keine Flags
                        elif next_arg.startswith('-') and next_arg.lstrip('-').isdigit():
                            param_dict[arg] = next_arg
                            i += 2

                        # Andere Parameter mit '-' (z.B. -c) die keine Zahlen sind -> Boolean
                        elif next_arg.startswith('-'):
                            param_dict[arg] = True
                            i += 1

                        # Normaler Wert (keine Flag, keine negative Zahl)
                        else:
                            param_dict[arg] = next_arg
                            i += 2
                    else:
                        param_dict[arg] = True
                        i += 1
                else:
                    i += 1

            return param_dict, model_path, exe_path, engine_bin, True
        except psutil.Error:
            continue

    return None, None, None, None, False


def show_external_args_dialog(external_args, model_path, parent_window):
    """Zeigt einen Dialog mit externen Parametern."""
    from PyQt6.QtWidgets import QDialog, QVBoxLayout, QLabel, QPushButton, QTextEdit
    from PyQt6.QtGui import QFont
    from PyQt6.QtCore import Qt

    # i18n via I18nManager. (Der fruehere lokale t()-Helper las den
    # Config-Key 'locale' — der reale Key heisst 'language' — und fiel
    # damit immer auf die deutsche Datei zurueck.)
    try:
        from core.i18n import I18nManager
        _gettext = I18nManager.get_instance().gettext
    except Exception:
        def _gettext(key):
            return key

    dialog = QDialog(parent_window)
    dialog.setWindowTitle(_gettext('dialog_external_args_title'))
    layout = QVBoxLayout(dialog)
    
    # Title label
    title_label = QLabel(_gettext('msg_external_args'))
    title_label.setStyleSheet("font-weight: bold; font-size: 12pt;")
    layout.addWidget(title_label)

    text = QTextEdit()
    text.setReadOnly(True)

    # Monospace font fuer bessere Lesbarkeit
    mono_font = QFont()
    mono_font.setFamily("Monospace")
    mono_font.setPointSize(9)
    text.setFont(mono_font)

    for key, value in external_args.items():
        # Boolean Flags ohne "= True" anzeigen, negative Zahlen mit =
        if value is True:
            text.append(f"  {key}")
        elif isinstance(value, str) and value.startswith('-') and value.lstrip('-').isdigit():
            # Negative Zahl als Wert (z.B. -n = -1)
            text.append(f"  {key} = {value}")
        else:
            text.append(f"  {key} = {value}")
    layout.addWidget(text)

    close_btn = QPushButton(_gettext('btn_close'))
    close_btn.clicked.connect(dialog.accept)
    layout.addWidget(close_btn)

    # Dialog-groesse verdoppeln (mindestens 500x400)
    dialog.setMinimumSize(500, 400)
    dialog.resize(600, 500)

    dialog.exec()


def read_and_apply_running_args(window, ui_components=None, param_keys=None):
    """
    Liest laufende llama-server Prozesse und wendet Parameter auf UI an.

    Args:
        window: llauncher Hauptfenster mit Slider- und Edit-Widgets
        ui_components: Optionaler ui_components dict ( fuer Kompatibilitaet)
        param_keys: Optionaler param_keys set ( fuer Kompatibilitaet)

    Returns:
        tuple: (external_args, model_path, exe_path, pid_found)
               external_args: Nur Parameter, die nicht in PARAM_DEFINitions sind
    """
    import os
    param_definitions = getattr(window, 'PARAM_DEFINITIONS', {})

    PARAM_ALIAS_MAP = {
        '--ctx-size': '-c',
        '--batch-size': '-b',
        '--parallel': '-np',
        '--cache-type-k': '-ctk',
        '--cache-type-v': '-ctv',
        '--flash-attn': '-fa',
        '--ubatch-size': None,  # External, unmanaged parameter
    }

    # Reverse map: short aliases -> long form (for normalization)
    ALIAS_TO_LONG_MAP = {
        '-c': '--ctx-size',
        '-b': '--batch-size',
        '-np': '--parallel',
        '-ctk': '--cache-type-k',
        '-ctv': '--cache-type-v',
        '-fa': '--flash-attn',
        '-m': '--model',
        '-n': '--predict-prev',  # -n for predict-prev context
        '--mmproj': '--mmproj',  # mmproj stays as-is
    }

    external_args, model_path, exe_path, engine_bin, pid_found = read_running_llama_args()

    if external_args is None:
        return [], None, None, False

    is_basalt = bool(model_path) and str(model_path).lower().endswith('.basalt')

    # Der --engine-bin des laufenden Servers ist das direkteste Signal fuer
    # seine Installations-Root; er bleibt aus den externen/custom args raus.
    if is_basalt:
        # Die Installation des LAUFENDEN Servers schlaegt, wo seine Modelldatei
        # liegt - Modelle stecken oft in einem shared pool unter einer anderen
        # Basalt-Installation.
        root = _find_basalt_root(model_path, exe_path, engine_bin=engine_bin)
        if root and hasattr(window, 'basalt_path'):
            window.basalt_path = root
    elif exe_path and hasattr(window, 'exe_line'):
        # llama.cpp: exe_line zeigt nur Basis-Verzeichnis (ohne build/bin/...)
        norm = exe_path
        while norm.endswith('/llama-server'):
            norm = os.path.dirname(norm)
        if 'build/bin' in norm:
            norm = norm.split('build/bin')[0].rstrip('/')
        if 'build/' in norm:
            norm = norm.split('build/')[0].rstrip('/')
        window.exe_line.setText(norm)

    if model_path:
        if hasattr(window, 'model_line'):
            model_dir = os.path.dirname(model_path)
            if model_dir:
                window.model_line.setText(model_dir)

        if hasattr(window, 'model_combo'):
            model_name = os.path.basename(model_path)
            # Suche nach model_name im UserRole (nicht im Display-Text mit Groessenangabe!)
            found_index = -1
            for i in range(window.model_combo.count()):
                user_data = window.model_combo.itemData(i, role=Qt.ItemDataRole.UserRole)
                if user_data and user_data == model_name:
                    found_index = i
                    break

            if found_index >= 0:
                window.model_combo.setCurrentIndex(found_index)
            else:
                window.model_combo.setCurrentText(model_name)

    # Cache-Type Optionen VOR dem Parameter-Loop laden, damit die Comboboxen
    # die vollständigen Optionen haben, wenn die Werte angewendet werden
    if exe_path and hasattr(window, 'update_cache_type_options'):
        preset_cache = {}
        if '--cache-type-k' in external_args:
            preset_cache['cache-type-k'] = external_args['--cache-type-k']
        if '--cache-type-v' in external_args:
            preset_cache['cache-type-v'] = external_args['--cache-type-v']
        if preset_cache:
            window.update_cache_type_options(str(exe_path), preset_cache)

    managed_args = {}
    normalized_args = {}

    # First, apply ALL parameters to their respective widgets (managed + unmanaged)
    for key, value in external_args.items():
        # Skip cont-batching - this is an internal llama.cpp flag
        if key == '--cont-batching':
            continue

        # Basalt: --max-running aus dem adoptierten Server in den
        # Max-Running-Slider spiegeln (Widget ist beim Start die einzige
        # Quelle fuer --max-running; ein abweichender Custom-Eintrag
        # würde sonst vom Dedupe verschluckt, ohne dass der Slider es
        # zeigt). setValue clamped auf 1..64; der Sync-Handler schreibt
        # das Edit-Feld.
        if is_basalt and key == '--max-running':
            mr_sliders = getattr(window, 'param_sliders', None)
            mr_data = mr_sliders.get('--max-running') if isinstance(mr_sliders, dict) else None
            mr_slider = mr_data.get('slider') if isinstance(mr_data, dict) else None
            try:
                mr_value = int(value)
            except (TypeError, ValueError):
                mr_value = None
            if mr_slider is not None and mr_value is not None:
                mr_slider.setValue(mr_value)
                managed_args['--max-running'] = value
                continue

        # Basalt: --kv kommt aus dem KV-Combo (command_builder._basalt_kv_args
        # sendet es nur bei Abweichung vom Default fp16). Ein adoptierter
        # Server traegt seinen echten --kv-Wert — der wird ins Combo
        # gespiegelt statt als externe Custom-Arg zu landen.
        if is_basalt and key == '--kv' and isinstance(value, str):
            kv_param_sliders = getattr(window, 'param_sliders', None)
            kv_slider_data = kv_param_sliders.get('--kv') if isinstance(kv_param_sliders, dict) else None
            kv_combo = kv_slider_data.get('combo') if isinstance(kv_slider_data, dict) else None
            if kv_combo is not None:
                try:
                    kv_combo.blockSignals(True)
                    if kv_combo.findText(value) < 0:
                        kv_combo.addItem(value)
                    kv_combo.setCurrentText(value)
                finally:
                    kv_combo.blockSignals(False)
                managed_args['--kv'] = value
                continue

        # Basalt: --max-context ist das Aequivalent von llama.cpp -c und
        # wird direkt in den Context-Size-Slider geschrieben (statt als
        # externe Custom-Arg zu landen). Beim Start ist der Slider die
        # einzige Quelle fuer --max-context (command_builder.get_current_args).
        if is_basalt and key == '--max-context':
            param_sliders_dict = getattr(window, 'param_sliders', {}).get('-c', {})
            slider = param_sliders_dict.get('slider') if isinstance(param_sliders_dict, dict) else None
            edit = param_sliders_dict.get('edit') if isinstance(param_sliders_dict, dict) else None
            try:
                int_value = int(value) if not isinstance(value, bool) else None
            except (ValueError, TypeError):
                int_value = None
            if slider is not None and edit is not None and int_value is not None:
                try:
                    # Maximum ggf. anheben, damit Qt den Wert beim setValue nicht clamped
                    if int_value > slider.maximum():
                        slider.setMaximum(int_value)
                    slider.setValue(int_value)
                    edit.setText(str(int_value))
                    max_width = len(str(int_value)) * 9 + 15
                    edit.setMinimumWidth(max_width)
                    edit.setMaximumWidth(max_width)
                except Exception:
                    pass
            managed_args['--max-context'] = value
            continue

        # Debug logging for batch-size handling
        if key == '--batch-size' or key == '-b':
            print(f"[DEBUG] Processing batch-size: key={key}, value={value}")

      # First try standard mapping (--param -> -param)
        mapped_key = PARAM_ALIAS_MAP.get(key) or key
        
        # If mapped_key still has --, check reverse map (-param -> --param)
        if mapped_key.startswith('--'):
            mapped_key = ALIAS_TO_LONG_MAP.get(mapped_key, mapped_key)
         # Also check if short form (e.g., -ctk, -fa, -md) needs to be converted to long form
        elif mapped_key.startswith('-'):
            # Short flag -> try to convert to long form via ALIAS_TO_LONG_MAP
            mapped_key = ALIAS_TO_LONG_MAP.get(mapped_key, mapped_key)

        # Handle special parameters that are managed but NOT in PARAM_DEFINITIONS
        if key == '-m' or key == '--model' or key == '--mmproj':
            if key in ('-m', '--model'):
                # model handling (skip setting widgets, already handled earlier)
                continue
            elif key == '--mmproj':
                # mmproj is managed via mmproj_line but not in PARAM_DEFINITIONS
                if hasattr(window, 'mmproj_line'):
                    window.mmproj_line.setText(value)
                managed_args[key] = value
                continue

       # Determine the actual key to use in param_definitions (for slider/combo params)
        actual_key = key if key in param_definitions else mapped_key if mapped_key in param_definitions else None
        
        print(f"[DEBUG] Processing param: key={key}, value={value}, mapped={mapped_key}, actual={actual_key}, in_defs={key in param_definitions}")

        if actual_key:
            if actual_key in ('-c', '-n', '-t', '-b', '-ngl', '-np') or key in ('-c', '-n', '-t', '-b', '-ngl', '-np'):
                print(f"[DEBUG] Trying to set {actual_key} with value={value}")

                # Use param_sliders dict instead of direct attributes (widget attributes don't exist)
                param_sliders_dict = getattr(window, 'param_sliders', {}).get(actual_key, {})
                slider = param_sliders_dict.get('slider') if isinstance(param_sliders_dict, dict) else None
                edit = param_sliders_dict.get('edit') if isinstance(param_sliders_dict, dict) else None

                print(f"[DEBUG] Found slider={slider is not None}, edit={edit is not None}")

                if slider and edit:
                    # Special handling for -ngl "all" or "-1" (both mean all layers on GPU)
                    if actual_key == '-ngl' and value in ('all', '-1'):
                        window.ngl_all_checkbox.setChecked(True)
                        slider.setValue(0)
                        edit.setText('all')
                        print(f"[DEBUG] Set -ngl to 'all', checkbox checked")
                    else:
                        try:
                            int_value = int(value)
                            # Maximum ggf. anheben, damit Qt den Wert beim setValue nicht clamped
                            current_max = slider.maximum()
                            if int_value > current_max:
                                slider.setMaximum(int_value)
                            slider.setValue(int_value)
                            edit.setText(value)
                            # Edit-Widget Breite anpassen für den neuen Wert
                            max_width = len(str(int_value)) * 9 + 15
                            edit.setMinimumWidth(max_width)
                            edit.setMaximumWidth(max_width)
                            print(f"[DEBUG] Successfully set {actual_key} to {value}")
                        except ValueError as e:
                            print(f"[DEBUG] ValueError setting {actual_key}: {e}")
                            pass  # Skip invalid int values
                else:
                    print(f"[DEBUG] WARNING: Could not find slider/edit for {actual_key}, param_sliders={list(getattr(window, 'param_sliders', {}).keys())}")
                managed_args[actual_key] = value
                # Also add to normalized_args with long form for external display
                if key.startswith('--'):
                    normalized_args[key] = value
                continue

            elif actual_key and actual_key.startswith('--'):
                param_sliders = getattr(window, 'param_sliders', {})
                slider_data = param_sliders.get(actual_key, {})
                
                print(f"[DEBUG] Combo/edit param: key={key}, actual_key={actual_key}, slider_data keys={list(slider_data.keys()) if slider_data else 'EMPTY'}")

                if slider_data:
                    combo = slider_data.get('combo')
                    if combo:
                        idx = combo.findText(value)
                        if idx >= 0:
                            combo.setCurrentIndex(idx)
                        else:
                            combo.setCurrentText(value)
                        managed_args[actual_key] = value
                        print(f"[DEBUG] Set combo {actual_key} to {value}")
                        continue

                    edit = slider_data.get('edit')
                    if edit and not slider_data.get('slider'):
                        edit.setText(value)
                        managed_args[actual_key] = value
                        print(f"[DEBUG] Set edit {actual_key} to {value}")
                        continue
                    else:
                        slider = slider_data.get('slider')

                        if slider and edit:
                            try:
                                float_val = float(value)
                                slider.setValue(int(float_val * 100))
                                edit.setText(value)
                            except ValueError:
                                pass  # Skip invalid float values
                            managed_args[actual_key] = value
                            print(f"[DEBUG] Set float_slider {actual_key} to {value}")
                            continue

    # After processing all parameters, build normalized_args with unmapped params
    for key, value in external_args.items():
        # Check if this parameter or its mapped form was managed
        mapped_key = PARAM_ALIAS_MAP.get(key) or key
        if mapped_key.startswith('--'):
            mapped_key = ALIAS_TO_LONG_MAP.get(mapped_key, mapped_key)
        elif mapped_key.startswith('-'):
            mapped_key = ALIAS_TO_LONG_MAP.get(mapped_key, mapped_key)
        
        if key not in managed_args and mapped_key not in managed_args:
            # Keep original key format for external display
            normalized_args[key] = value

    # Filter out managed parameters AND special parameters (mmproj, model)
    # Note: --mmproj is managed via mmproj_line but not in PARAM_DEFINITIONS
    excluded_keys = ('-m', '--model', '--mmproj')  # Always exclude these from external display
    external_only = {k: v for k, v in normalized_args.items()
                     if k not in excluded_keys}

    # -n (Max Tokens) Maximum an das (ggf. angehobene) -c Maximum koppeln
    from ui.float_slider_sync import sync_max_tokens_limit
    sync_max_tokens_limit(window)

    return external_only, model_path, exe_path, pid_found
