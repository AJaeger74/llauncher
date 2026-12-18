#!/usr/bin/env python3
"""Tests für ServerLogTailer + find_log_holder (Log des adoptierten Servers zeigen).

Szenario: GUI-Neustart, während ein Basalt/llama-server weiterläuft (aus der
früheren GUI detachiert) und nach ~/.llauncher/server.log loggt.
check_existing_process() adoptiert ihn — der Debug-Output soll den Log zeigen:
recent history replayen, dann live folgen.

  T1  Tailer replayt bestehenden Inhalt, folgt live, stop() beendet sauber
  T2  Backread-Cap: älterer Inhalt (> Cap) wird übersprungen, Zeilengrenze hält
  T3  Truncation underneath → Tailer startet neu und liefert neuen Inhalt
  T4  find_log_holder: PID mit offener Datei ja, andere PID/gestorbene PID nein
  T5  Integration (echte Methoden, Fake-Window): adoptierter externer Server,
      der den Log hält → Debug-Output bekommt Marker + Log-Zeilen
  T6  Negativfall: adoptierter Server hält den Log NICHT → kein Tailer, kein Marker
"""

import sys
from pathlib import Path

# Make repo-root modules importable when tests run from tests/ directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

from runtime.process_runner import ServerLogTailer, LOG_TAIL_BACKREAD_BYTES
from runtime.process_inspector import find_log_holder


def wait_until(pred, timeout=5.0, app=None):
    """Poll pred(); pump the Qt loop when given — the tailer's signals are
    delivered QUEUED to the connecting thread (verified), so a bare sleep
    would never see them."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        if app is not None:
            app.processEvents()
        time.sleep(0.02)
    return pred()


class ThreadSafeDebug:
    """QTextEdit-Ersatz mit Lock: bei SimpleNamespace-Fensern wird das Signal
    direkt (Tailer-Thread) zugestellt, nicht queued über die GUI-Loop."""

    def __init__(self):
        self._lock = threading.Lock()
        self._lines = []

    def append(self, line):
        with self._lock:
            self._lines.append(line)

    def toPlainText(self):
        with self._lock:
            return "\n".join(self._lines)


def t1_replay_and_follow(app):
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "server.log"
        log.write_text("line-1\nline-2\nline-3\n")
        tailer = ServerLogTailer(log, poll_s=0.05)
        lines = []
        tailer.output_signal.connect(lines.append)
        tailer.start()
        assert wait_until(lambda: len(lines) >= 3, app=app), f"Bestandener Inhalt fehlte: {lines}"
        assert lines[:3] == ["line-1", "line-2", "line-3"], lines
        with open(log, "a") as f:
            f.write("line-4\n")
        assert wait_until(lambda: len(lines) >= 4, app=app), f"Live-Nachlauf fehlte: {lines}"
        assert lines[3] == "line-4", lines
        tailer.stop()
        assert tailer.wait(3000), "Tailer-Thread nicht sauber beendet"
        app.processEvents()
    print("T1 OK: Replay + Live-Follow + sauberer Stop")


def t2_backread_cap(app):
    filler = "y" * 199 + "\n"          # exakt 200 Bytes pro Zeile
    count = LOG_TAIL_BACKREAD_BYTES // 200 + 400
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "server.log"
        with open(log, "w") as f:
            for _ in range(count - 1):
                f.write(filler)
            f.write("END-OF-FILE\n")   # eindeutige letzte Zeile
        size = log.stat().st_size
        tailer = ServerLogTailer(log, poll_s=0.05)
        lines = []
        tailer.output_signal.connect(lines.append)
        tailer.start()
        assert wait_until(lambda: "END-OF-FILE" in lines, timeout=10, app=app), \
            f"Tailer hat EOF nicht erreicht ({len(lines)} Zeilen)"
        # Älterer Inhalt muss übersprungen sein (Backread-Cap) ...
        assert len(lines) < count, f"{len(lines)} von {count} Zeilen replayed — Cap wirkungslos"
        # ... und die Replay-Grenze hält Zeilengrenzen (kein Halbe-Zeile-Müll).
        assert all(l == "y" * 199 or l == "END-OF-FILE" for l in lines), \
            "Backread sprang mitten in eine Zeile"
        tailer.stop()
        assert tailer.wait(3000)
        app.processEvents()
    print(f"T2 OK: Backread-Cap ({size} Bytes → {len(lines)} Zeilen replayed)")


def t3_truncation_reset(app):
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "server.log"
        log.write_text("old-1\nold-2\nold-3\n")   # 21 Bytes
        tailer = ServerLogTailer(log, poll_s=0.05)
        lines = []
        tailer.output_signal.connect(lines.append)
        tailer.start()
        assert wait_until(lambda: len(lines) >= 3, app=app), lines
        # Truncation mit KÜRZEREM Nachfüll-Inhalt (12 < 21 Bytes): der
        # Tailer muss die Schrumpfung bemerken und bei 0 neu starten.
        with open(log, "wb") as f:
            f.write(b"new-1\nnew-2\n")
        assert wait_until(lambda: "new-1" in lines and "new-2" in lines, app=app), \
            f"Neuer Inhalt nach Truncation fehlte: {lines}"
        assert lines[:3] == ["old-1", "old-2", "old-3"], lines
        tailer.stop()
        assert tailer.wait(3000)
        app.processEvents()
    print("T3 OK: Truncation-Reset liefert neuen Inhalt")


def t4_find_log_holder(app):
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "server.log"
        logf = open(log, "wb")
        holder = subprocess.Popen(["/bin/sh", "-c", "exec sleep 5"],
                                  stdout=logf, stderr=subprocess.DEVNULL)
        other = subprocess.Popen(["/bin/sh", "-c", "exec sleep 5"],
                                 stdout=subprocess.DEVNULL)
        try:
            time.sleep(0.3)   # exec abwarten
            assert find_log_holder(log, [holder.pid]) == holder.pid, \
                "Holder PID nicht erkannt"
            assert find_log_holder(log, [other.pid]) is None, \
                "Falsche PID als Holder gemeldet"
            assert find_log_holder(log, [holder.pid, other.pid]) == holder.pid
            assert find_log_holder(log, []) is None
        finally:
            for p in (holder, other):
                p.terminate()
                p.wait(timeout=3)
            logf.close()
        # Nach dem Tod: NoSuchProcess → None, kein Crash.
        assert find_log_holder(log, [holder.pid]) is None
        app.processEvents()
    print("T4 OK: find_log_holder erkennt (und verwirft) Holder korrekt")


def _fake_window():
    """Minimaler Fenster-Ersatz für die Methoden-Aufrufe in T5/T6.

    Die echten (ungebundenen) Klassen-Methoden werden als Lambdas auf das
    SimpleNamespace verdrahtet, damit interne self._...()-Auflösungen greifen.
    """
    import llauncher as llmod
    win = SimpleNamespace(
        runner=None,
        external_runner_pid=None,
        external_runner_args=None,
        benchmark_running=False,
        start_stop_btn=Mock(),
        status_label=Mock(),
        debug_text=ThreadSafeDebug(),
        _server_log_tailer=None,
        _server_log_tailer_pid=None,
        _log_no_holder_pid=None,
    )
    self_t = cast(llmod.llauncher, win)   # duck-typed fake for the methods below
    win.check_existing_process = lambda: llmod.llauncher.check_existing_process(self_t)
    win._manage_server_log_tailer = lambda: llmod.llauncher._manage_server_log_tailer(self_t)
    win._stop_server_log_tailer = lambda: llmod.llauncher._stop_server_log_tailer(self_t)
    win._on_server_log_line = lambda line: llmod.llauncher._on_server_log_line(self_t, line)
    # _on_server_log_line ruft _check_output_rules auf — ohne diese
    # Verdrahtung crasht der Fake mit AttributeError, sobald der Tailer
    # eine Zeile durchschickt.
    win._check_output_rules = lambda line: llmod.llauncher._check_output_rules(self_t, line)
    return win


def t5_adopted_server_shows_log(app):
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        (home / ".llauncher").mkdir()
        log = home / ".llauncher" / "server.log"
        bin_dir = Path(tmp) / "bin"
        bin_dir.mkdir()
        dummy = bin_dir / "llama-server"
        dummy.write_text(
            "#!/bin/sh\n"
            "echo 'srv listening on http://127.0.0.1:9999'\n"
            "trap 'exit 0' INT TERM\n"
            "while :; do sleep 0.2; done\n"
        )
        dummy.chmod(0o755)
        logf = open(log, "wb")
        proc = subprocess.Popen([str(dummy)], stdout=logf,
                                stderr=subprocess.STDOUT, start_new_session=True)
        win = _fake_window()
        try:
            with patch("runtime.process_inspector.find_llama_processes",
                       return_value=[proc.pid]), \
                    patch.object(Path, "home", return_value=home):
                win.check_existing_process()
                assert win.external_runner_pid == proc.pid, "Adoption fehlgeschlagen"
                assert wait_until(
                    lambda: "srv listening on http://127.0.0.1:9999"
                            in win.debug_text.toPlainText(), app=app), \
                    f"LogZeilen fehlen im Debug-Output:\n{win.debug_text.toPlainText()}"
                dt = win.debug_text.toPlainText()
                assert f"--- server.log (PID {proc.pid}) ---" in dt, dt
                tailer = win._server_log_tailer
                assert tailer is not None and tailer.isRunning(), "Tailer läuft nicht"
                # Zweiter Aufruf darf keinen zweiten Tailer starten.
                win.check_existing_process()
                assert win._server_log_tailer is tailer, "Tailer wurde dupliziert"
                # Echter Stop-Pfad beendet den Tailer sauber.
                win._stop_server_log_tailer()
                assert not tailer.isRunning(), "Tailer after stop noch am Laufen"
                assert win._server_log_tailer is None
        finally:
            proc.terminate()
            proc.wait(timeout=3)
            logf.close()
            app.processEvents()
    print("T5 OK: adoptierter externer Server → Log im Debug-Output")


def t6_adopted_server_without_log(app):
    with tempfile.TemporaryDirectory() as tmp:
        home = Path(tmp)
        (home / ".llauncher").mkdir()
        log = home / ".llauncher" / "server.log"
        log.write_text("alter Inhalt aus einer früheren Sitzung\n")
        bin_dir = Path(tmp) / "bin"
        bin_dir.mkdir()
        dummy = bin_dir / "llama-server"
        dummy.write_text("#!/bin/sh\ntrap 'exit 0' INT TERM\nwhile :; do sleep 0.2; done\n")
        dummy.chmod(0o755)
        # Server läuft, hält den Log aber NICHT offen (z. B. manuell im
        # Terminal gestartet) → es darf nichts angezeigt werden.
        proc = subprocess.Popen([str(dummy)], stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, start_new_session=True)
        win = _fake_window()
        try:
            with patch("runtime.process_inspector.find_llama_processes",
                       return_value=[proc.pid]), \
                    patch.object(Path, "home", return_value=home):
                win.check_existing_process()
                assert win.external_runner_pid == proc.pid
                time.sleep(0.4)   # einem eventuellen (falschen) Tailer Zeit
                app.processEvents()
                assert win._server_log_tailer is None, \
                    "Tailer gestartet, obwohl niemand den Log hält"
                dt = win.debug_text.toPlainText()
                assert "server.log" not in dt and "alter Inhalt" not in dt, dt
                assert win._log_no_holder_pid == proc.pid
        finally:
            proc.terminate()
            proc.wait(timeout=3)
            app.processEvents()
    print("T6 OK: ohne Log-Holder kein Tailer, kein Marker")


def main():
    from PyQt6.QtWidgets import QApplication
    from core.i18n import I18nManager
    I18nManager.get_instance().load_language("en")   # sonst "missing in de"-Warnungen
    app = QApplication(sys.argv)
    t1_replay_and_follow(app)
    t2_backread_cap(app)
    t3_truncation_reset(app)
    t4_find_log_holder(app)
    t5_adopted_server_shows_log(app)
    t6_adopted_server_without_log(app)
    print("\nALLE TESTS OK")


if __name__ == "__main__":
    main()