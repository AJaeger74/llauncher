#!/usr/bin/env python3
"""Smoke test: launch_cmd_start/finish sequentielle Ausführung (offscreen, echtes Start-Fluss).

Übt den REALEN toggle_process()-Pfad aus:
  config.json -> launch_cmd_start (vorher, blocking) -> get_full_args -> ProcessRunner
  -> on_output "listening on http://" -> launch_cmd_finish -> fertig

Fälle:
  T2  Normalfall: Reihenfolge PRE → (server läuft) → POST, server lief.
  T3  pre mit exit 1 → Warnung, server startet trotzdem, POST läuft danach.
  T4  manual=False (Crash-Restart) → keine Launch-Commands.
  T5  Preset mit skip_launch_cmds → keine Launch-Commands (manueller Start).

Kein echtes Modell/Binary nötig: Dummy-Binary + monkeygepatchte Arch-Checks.
"""

import sys
from pathlib import Path

# Make repo-root modules importable when tests run from tests/ directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json
import os
import sys
import tempfile
import textwrap
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

WORK = Path(tempfile.mkdtemp(prefix="llauncher_test_"))
MARKER = WORK / "order.txt"


def mark(name):
    with open(MARKER, "a") as f:
        f.write(f"{name}\n")


def reset_marker():
    MARKER.write_text("")


def read_marker():
    return MARKER.read_text().splitlines()


def main():
    # ── Setup: Dummy-Binary am exakten Ort, den get_current_args erwartet ──
    bin_dir = WORK / "llama.cpp" / "build" / "bin"
    bin_dir.mkdir(parents=True)
    dummy = bin_dir / "llama-server"
    dummy.write_text(textwrap.dedent("""\
        #!/bin/sh
        echo "llama.cpp version 0.0.0"
        echo "load_model: loading weights from dummy..."
        echo "compute_type: CPU"
        echo "load_model: model loaded in 0.5s"
        echo "srv  listening on http://127.0.0.1:8080"
        # Simulierter Request: Verarbeitungszeilen, dann Timing-Burst,
        # der mit "total time =" endet (Ende-Marker wie bei echtem Server).
        sleep 0.5
        echo "slot 0 : prompt processing, n_tokens =    100, progress = 0.50, t = 1.00 s / 100.00 tokens per second"
        sleep 0.3
        echo "slot 0 : n_gen =    150, tg =  12.00 t/s, tg_3s =  12.00 t/s"
        sleep 0.3
        echo "slot 0 : prompt eval time =    1000.00 ms /    100 tokens (   10.00 ms per token,   100.00 tokens per second)"
        echo "slot 0 :        eval time =    2000.00 ms /    150 tokens (   13.33 ms per token,    75.00 tokens per second)"
        echo "slot 0 :      total time =    3000.00 ms /    250 tokens"
        echo "slot 0 : graphs reused =        10"
        # auf SIGINT/SIGTERM warten, dann clean exit 0
        trap 'exit 0' INT TERM
        while :; do sleep 0.2; done
    """))
    dummy.chmod(0o755)

    PRE = WORK / "pre.sh"; POST = WORK / "post.sh"; PRE_FAIL = WORK / "pre_fail.sh"
    # Marker werden BEI AUFAHRT des Scripts geschrieben (nicht bei Anlage!)
    PRE.write_text(f"#!/bin/sh\necho pre-running\necho PRE >> {MARKER}\nexit 0\n")
    POST.write_text(f"#!/bin/sh\necho post-running\necho POST >> {MARKER}\nexit 0\n")
    PRE_FAIL.write_text(f"#!/bin/sh\necho pre-failing\necho PRE_FAIL >> {MARKER}\nexit 1\n")
    for s in (PRE, POST, PRE_FAIL):
        s.chmod(0o755)

    cfg_file = Path.home() / ".llauncher" / "config.json"
    backup = cfg_file.read_text() if cfg_file.exists() else None

    def restore_config():
        """config.json auf den Zustand vor dem Test zurücksetzen."""
        try:
            if backup is not None:
                cfg_file.write_text(backup)
            elif cfg_file.exists():
                c = json.loads(cfg_file.read_text())
                for k in ("launch_cmd_start", "launch_cmd_finish"):
                    c.pop(k, None)
                cfg_file.write_text(json.dumps(c, indent=2))
        except Exception:
            pass

    # SIGINT/SIGTERM während eines modalen Dialogs → finally läuft nicht,
    # der Handler stellt die Config trotzdem wieder her.
    def _sig_restore(signum, frame):
        restore_config()
        sys.exit(128 + signum)
    import signal
    signal.signal(signal.SIGINT, _sig_restore)
    signal.signal(signal.SIGTERM, _sig_restore)

    def set_cfg(start, finish):
        cfg = json.loads(backup) if backup else {}
        cfg["launch_cmd_start"] = start
        cfg["launch_cmd_finish"] = finish
        cfg_file.write_text(json.dumps(cfg, indent=2))

    from PyQt6.QtWidgets import QApplication, QDialog
    app = QApplication(sys.argv)

    # i18n sauber laden (Test-Artefakt sonst: leeres Dict → "missing in de" für alle Keys)
    from core.i18n import I18nManager
    I18nManager.get_instance().load_language("en")

    # ── T1: SettingsDialog Sektion + 5-Tupel ─────────────────────────────
    from ui.settings_dialog import SettingsDialog
    dlg = SettingsDialog(None, False, "en",
                         launch_cmd_start="a b", launch_cmd_finish="c d")
    assert dlg.cmd_start_edit.text() == "a b"
    assert dlg.cmd_finish_edit.text() == "c d"
    light, lang, cs, cf, scan = dlg.get_settings()
    assert (cs, cf) == ("a b", "c d"), (cs, cf)
    assert scan is True, "scan_on_download Default muss True sein"
    print("T1 OK: SettingsDialog Sektion + get_settings 5-Tupel")

    # ── Window (echter Build) + Arch-Checks wegpatchen ───────────────────
    import llauncher as llmod
    win = llmod.llauncher()
    win.show()

    # Hermetisch gegen Live-Dienste: der GPU-Monitor pollt alle 2 s /slots
    # gegen den Port aus der Dummy-Startup-Zeile (8080). Läuft dort ein
    # echter Server, überschreibt dessen echter is_processing-Zustand den
    # vom Dummy simulierten Running→Idle-Wechsel (T2 wurde damit
    # environmentabhängig rot — Pitfall "Unit test result flips with the
    # environment"). Der Monitor wird separat in test_gpu_monitor_basalt.py
    # getestet; hier ist er nur Störfaktor. stop() ist idempotent.
    _mon = getattr(win, 'gpu_monitor', None)
    if _mon is not None:
        _mon.stop()

    from engines import gguf_utils
    gguf_utils.get_model_info = lambda *a, **k: {"arch": "llama"}
    gguf_utils.check_model_architecture = lambda *a, **k: None
    # (Dummy-Binary exitet auf SIGINT mit 0 → kein Crash-Dialog beim Stoppen.)

    win.llama_cpp_path = str(WORK / "llama.cpp")
    win.exe_line.setText(win.llama_cpp_path)
    # Es gibt keine Exe-Combo mehr — Engine folgt detect_engine.
    # llama-server ist der Default; apply_engine_mode fuellt Engine-Display
    # und Cache-Typen aus dem gelosten Binary.
    win.selected_executable = str(WORK / "llama.cpp" / "build" / "bin" / "llama-server")
    win.apply_engine_mode()
    win.selected_model = "dummy-llama.gguf"

    # Frischen Start-Zustand erzwingen: beim Window-Init kann
    # check_existing_process() einen realen llama-server adoptiert haben
    # (external_runner_pid). Der Test will IMMER den internen Start-Pfad.
    win.runner = None
    win.external_runner_pid = None
    win.external_runner_args = None

    def wait_runner_idle(timeout=15):
        t0 = time.time()
        while time.time() - t0 < timeout:
            app.processEvents()
            time.sleep(0.05)
            if not (win.runner and win.runner.isRunning()):
                break

    def stop_and_cleanup():
        if win.runner and win.runner.isRunning():
            win.runner.terminate_process()
            t0 = time.time()
            while win.runner.isRunning() and time.time() - t0 < 5:
                app.processEvents(); time.sleep(0.05)
        win.runner = None
        app.processEvents()

    def fresh_start():
        """Frischen Start-Zustand erzwingen, OHNE dass der 1s-Timer
        dazwischen einen Prozess neu adoptieren kann."""
        win.process_check_timer.stop()
        app.processEvents()
        win.runner = None
        win.external_runner_pid = None
        win.external_runner_args = None

    try:
        # ── T2: Normalfall — PRE vor Prozess, POST nach load ─────────────
        fresh_start()
        reset_marker()
        set_cfg(str(PRE), str(POST))
        win.toggle_process(manual=True)
        # finish feuert asynchron im Runner-Thread; warten bis POST da ist
        t0 = time.time()
        while "POST" not in read_marker() and time.time() - t0 < 15:
            app.processEvents(); time.sleep(0.05)
        seq = read_marker()
        assert seq == ["PRE", "POST"], f"Reihenfolge falsch: {seq}"
        # finish darf erst NACH dem "listening on"-Output erscheinen (Bug-Regression)
        dt = win.debug_text.toPlainText()
        pos_listen = dt.find("listening on http://")
        pos_finish = dt.find("[launch_cmd:finish]")
        assert pos_listen != -1 and pos_finish != -1, (pos_listen, pos_finish)
        assert pos_finish > pos_listen, f"finish vor load-Signal: listen@{pos_listen}, finish@{pos_finish}"
        # Regression: Status darf nicht auf "Loading model..." hängen bleiben,
        # nur weil launch_cmd_finish konfiguriert ist (früher: return im
        # on_output-Zweig übersprang den Idle-Statuswechsel).
        from core.i18n import gettext as _tr
        loading_txt = _tr("status_loading_model")
        t0 = time.time()
        while win.status_label.text() == loading_txt and time.time() - t0 < 10:
            app.processEvents(); time.sleep(0.05)
        assert win.status_label.text() != loading_txt, \
            f"Status hängt auf '{loading_txt}' nach launch_cmd_finish"

        # Regression 2: Request-Simulation im Dummy — Status muss während der
        # Verarbeitung auf "Running" gehen und nach dem Timing-Burst
        # ("total time =") wieder auf "Idle". Früher hing er auf Running,
        # weil "all slots are idle" in neuen llama.cpp-Builds nur noch
        # TRACE-Level ist und die alte Regel "jede Zeile → Running" gab.
        seen_running = False
        t0 = time.time()
        while "total time =" not in win.debug_text.toPlainText() and time.time() - t0 < 15:
            if win.status_label.text() == _tr("status_running"):
                seen_running = True
            app.processEvents(); time.sleep(0.05)
        for _ in range(20):
            app.processEvents(); time.sleep(0.05)
        assert seen_running, "Status war während des simulierten Requests nie 'Running'"
        assert win.status_label.text() == _tr("status_idle"), \
            f"Status nach Request-Ende: '{win.status_label.text()}' (erwartet Idle)"
        print("T2 OK:", seq, "(finish nach load-Signal, Running→Idle-Zyklus OK)")
        stop_and_cleanup()

        # ── T3: pre exit 1 → Warnung, Modell startet trotzdem, finish läuft ─
        fresh_start()
        reset_marker()
        set_cfg(str(PRE_FAIL), str(POST))
        win.toggle_process(manual=True)
        t0 = time.time()
        while "POST" not in read_marker() and time.time() - t0 < 15:
            app.processEvents(); time.sleep(0.05)
        seq = read_marker()
        assert seq == ["PRE_FAIL", "POST"], f"Reihenfolge falsch: {seq}"
        debug_text = win.debug_text.toPlainText()
        assert "launch_cmd_start" in debug_text and "1" in debug_text
        print(f"T3 OK: pre exit 1 → Warnung, Start trotzdem: {seq}")
        stop_and_cleanup()

        # ── T4: manual=False → keine Launch-Commands ─────────────────────
        fresh_start()
        reset_marker()
        set_cfg(str(PRE), str(POST))
        win.toggle_process(manual=False)
        t0 = time.time()
        while win.runner and win.runner.isRunning() and time.time() - t0 < 15:
            app.processEvents(); time.sleep(0.05)
        app.processEvents()
        seq = read_marker()
        assert seq == [], f"Skripte liefen trotz manual=False: {seq}"
        print("T4 OK: manual=False → keine Launch-Commands")
        stop_and_cleanup()

        # ── T5: Preset mit skip_launch_cmds → keine Launch-Commands ───────
        fresh_start()
        reset_marker()
        set_cfg(str(PRE), str(POST))
        win._current_preset = {"skip_launch_cmds": True}
        win.toggle_process(manual=True)
        # Warten bis das Load-Signal im Debug-Output steht (finish hätte
        # asynchron danach feuern können) + kurze Nachlaufzeit.
        t0 = time.time()
        while "listening on http://" not in win.debug_text.toPlainText() \
                and time.time() - t0 < 15:
            app.processEvents(); time.sleep(0.05)
        for _ in range(40):
            app.processEvents(); time.sleep(0.05)
        seq = read_marker()
        assert seq == [], f"Skripte liefen trotz skip_launch_cmds: {seq}"
        dt = win.debug_text.toPlainText()
        assert "skip_launch_cmds" in dt, "Skip-Info im Debug-Output fehlt"
        print("T5 OK: skip_launch_cmds → keine Launch-Commands, Info geloggt")
        win._current_preset = None
        stop_and_cleanup()

        # Intentional stop must not open the crash/restart dialog after SIGKILL.
        dummy.write_text("#!/bin/sh\ntrap '' INT TERM\necho 'srv listening on http://127.0.0.1:8080'\nwhile :; do sleep 0.2; done\n")
        fresh_start()
        set_cfg("", "")
        win.toggle_process(manual=True)
        deadline = time.monotonic() + 5
        while not win.runner.get_pid() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.05)
        time.sleep(0.2)  # Allow the child's signal traps to be installed.
        from unittest.mock import patch
        with patch.object(QDialog, "exec", return_value=QDialog.DialogCode.Rejected) as dialog_exec:
            win.toggle_process()
            app.processEvents()
            assert win.runner is None, "Stop did not release the finished runner"
            dialog_exec.assert_not_called()
        print("T6 OK: intentional forced stop does not restart")

        # ── T7: /slots-Statuslogik (update_status_from_slots) ─────────────
        # Kurze Requests liefern keine Log-Start-Marker — Running/Idle muss
        # daher aus /slots.is_processing kommen. Guards: _server_ready und
        # benchmark_running müssen eingreifen.
        win._server_ready = True
        win.benchmark_running = False
        win.update_status_from_slots({"any_processing": True})
        assert win.status_label.text() == _tr("status_running"), win.status_label.text()
        win.update_status_from_slots({"any_processing": False})
        assert win.status_label.text() == _tr("status_idle"), win.status_label.text()
        # Fallback auf Einzel-Slot-Feld (alt):
        win.update_status_from_slots({"is_processing": True})
        assert win.status_label.text() == _tr("status_running"), win.status_label.text()
        # Benchmark-Lauf: Statuslogik darf nicht eingreifen
        win.benchmark_running = True
        win.update_status_from_slots({"any_processing": False})
        assert win.status_label.text() == _tr("status_running"), "Benchmark-Guard fehlgeschlagen"
        # Server nicht bereit (Start-/Stop-Fluss): auch nicht eingreifen
        win.benchmark_running = False
        win._server_ready = False
        win.update_status_from_slots({"any_processing": False})
        assert win.status_label.text() == _tr("status_running"), "_server_ready-Guard fehlgeschlagen"
        print("T7 OK: /slots-Statuslogik (Running/Idle + Guards)")

        # ── T8: GUI-Schliessen (Detach) → kein Crash-Dialog / kein Restart ───
        # Regression: force_exit() emitted -2 ohne "absichtlich"-Markierung;
        # on_process_finished hielt das für einen Crash → Crash-Dialog →
        # Auto-Restart alle 5 s, während der detachete Server den Port hält
        # → jeder Versuch endet mit Bind-Fehler (Exit 2) → Dialog erneut
        # → Endlosschleife bis das Terminal geschlossen wird.
        dummy.write_text("#!/bin/sh\ntrap '' INT TERM\necho 'srv listening on http://127.0.0.1:8080'\nwhile :; do sleep 0.2; done\n")
        fresh_start()
        set_cfg("", "")
        win.toggle_process(manual=True)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if win.runner and win.runner.get_pid():
                break
            app.processEvents()
            time.sleep(0.05)
        time.sleep(0.2)  # Allow the child's signal traps to be installed.
        runner_ref = win.runner   # Sender muss für Signal-Zustellung leben bleiben
        assert runner_ref is not None, "Dummy-Server lief nicht (kein Runner)"
        child_pid = runner_ref.get_pid()
        from unittest.mock import patch as _patch
        with _patch.object(QDialog, "exec", return_value=QDialog.DialogCode.Rejected) as dialog_exec:
            win.close()   # closeEvent → save_window_state → force_exit (Detach)
            t0 = time.monotonic()
            while runner_ref.isRunning() and time.monotonic() - t0 < 5:
                app.processEvents()
                time.sleep(0.05)
            for _ in range(20):   # das gepollte -2-Signal zustellen lassen
                app.processEvents()
                time.sleep(0.05)
            assert not runner_ref.isRunning(), "Runner-Thread nach Detach nicht beendet"
            dialog_exec.assert_not_called()
        # Der detachete Kind-Prozess überlebt das Schliessen (gewollt) — für
        # den Test wieder abschiessen (ignoriert INT/TERM, nur SIGKILL wirkt).
        if child_pid:
            from runtime.process_runner import ProcessRunner
            ProcessRunner.terminate_by_pid(child_pid, timeout_sec=2.0)
        print("T8 OK: GUI-Schliessen detachiert ohne Crash-Dialog/Restart-Schleife")

        print("\nALLE TESTS OK")
    finally:
        restore_config()
        win.close()
        app.processEvents()


if __name__ == "__main__":
    main()
