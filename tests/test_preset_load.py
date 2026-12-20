#!/usr/bin/env python3
"""Dedizierter Test fuer apply_preset() (llama.cpp-Route) aus core/storage.py.

Verifiziert mit der ECHTEN llauncher-UI (offscreen, temporaeres Home):
  T1  Basis-Preset: Pfade (llama_cpp_path, model_directory), Modell- und
      Exe-Auswahl, mmproj, Custom Commands, Splitter-Sizes.
  T2  Slider-Reihenfolge: -c-Wert ueber dem alten Slider-Max wird NICHT
      geclampt (Maximum wird vor dem Wert gesetzt); Preset -c ueber der
      Modell-Kontextlaenge hebt das Maximum an.
  T3  Integer-/Float-Slider, Combos und Textfelder aus params.
  T4  Sonderfall -ngl "all": Checkbox an, Edit "all", Slider 0,
      Command laeuert "-ngl all".
  T5  benchmark_file_path wird vom Preset NICHT ueberschrieben.
  T6  Unbekannte Param-Keys werden uebersprungen (kein Crash, kein Command).
  T7  loading_preset-Flag ist nach dem Load zurueckgesetzt.
  T8  Modell nicht im Dropdown: Warnung im Debug-Panel, kein Crash.
  T9  Altes/leeres Preset (ohne custom_commands/mmproj): Felder werden
      geleert, Load läuft durch.
  T10 Basalt-Session -> llama-Preset: Engine schaltet auf llama-server
      (Display, Header, exe_line, Panel-Labels, Command).
  T11 llama-Session -> Basalt-Preset: Engine schaltet zurueck auf basalt.

Das echte ~/.llauncher wird NICHT angefasst (temporaeres Home via Patch).
Ein ggf. laufender Server auf :8080 wird ueber gestoppte Timer und
gepatchtes check_existing_process gemieden.

Run: QT_QPA_PLATFORM=offscreen .venv/bin/python tests/test_preset_load.py
"""

import sys
from pathlib import Path

# Make repo-root modules importable when tests run from tests/ directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import struct
import tempfile
from unittest.mock import patch

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"PASS  {name}")
    else:
        FAILURES.append(name)
        print(f"FAIL  {name}: {detail}")


def make_gguf(path, ctx=32768):
    """Minimale GGUF-Datei, die read_gguf_context_length() versteht.

    Layout: Magic + Version + Padding, dann ein KV-Eintrag
    'general.context_length' mit Typ uint64 (10) und 8-Byte-Wert —
    genau das Muster, das engines/gguf_utils.py per Direct-Search liest.
    """
    data = bytearray()
    data += b"GGUF"
    data += struct.pack("<I", 3)   # Version
    data += b"\x00" * 60           # Padding (Tensor-Anzahl etc.)
    key = b"general.context_length"
    data += struct.pack("<Q", len(key)) + key
    data += struct.pack("<I", 10)  # Typ: uint64
    data += struct.pack("<Q", ctx)
    Path(path).write_bytes(bytes(data))


def make_fake_llama_server(llama_dir):
    """Fake-Binary mit --help-Output, aus dem die Cache-Typen geparst werden."""
    exe = Path(llama_dir) / "llama-server"
    exe.write_text(
        "#!/bin/sh\n"
        "echo 'usage: llama-server [options]'\n"
        "echo ''\n"
        "echo '--cache-type-k TYPE'\n"
        "echo '    allowed values: f32, f16, bf16, q8_0, q4_0, q4_1 (default: f16)'\n"
        "echo ''\n"
        "echo '--cache-type-v TYPE'\n"
        "echo '    allowed values: f32, f16, bf16, q8_0, q4_0, q4_1 (default: f16)'\n"
    )
    exe.chmod(0o755)
    return exe


def main():
    with tempfile.TemporaryDirectory(prefix='llauncher-preset-') as tmp, \
            patch.object(Path, 'home', return_value=Path(tmp)):
        from PyQt6.QtWidgets import QApplication
        from core.i18n import I18nManager
        I18nManager.get_instance().load_language('de')
        from llauncher import llauncher
        from core.storage import apply_preset
        from engines.command_builder import get_full_args
        from engines.gguf_utils import detect_engine

        tmpdir = Path(tmp)
        llama_dir = tmpdir / 'llama.cpp'
        models_dir = tmpdir / 'models'
        llama_dir.mkdir(parents=True)
        models_dir.mkdir(parents=True)
        make_fake_llama_server(llama_dir)
        model = models_dir / 'Probe-7B.gguf'
        make_gguf(model, ctx=32768)
        alien_model = tmpdir / 'other' / 'Alien-70B.gguf'
        alien_model.parent.mkdir(parents=True)
        make_gguf(alien_model, ctx=16384)

        app = QApplication([])
        # check_existing_process adoption-faehig machen: kein echter
        # Server auf :8080 darf den Preset-Test verstecken.
        with patch.object(llauncher, 'check_existing_process',
                          lambda self: None):
            window = llauncher()
        try:
            window.show()
            app.processEvents()
            # Echten Server/GPU-Polling vermeiden.
            window.process_check_timer.stop()
            mon = getattr(window, 'gpu_monitor', None)
            if mon is not None:
                mon.stop()

            # Vorab-Zustand fuer T5: Benchmark-Datei muss beim Load
            # unangetastet bleiben.
            window.param_sliders["benchmark_file_path"]["edit"].setText("/tmp/keep-me.pdf")

            # ── Haupt-Preset (llama.cpp-Route) ─────────────────────────
            preset = {
                "name": "E2E llama.cpp",
                "llama_cpp_path": str(llama_dir),
                "model_directory": str(models_dir),
                "selected_model": str(model),
                "selected_exe": str(llama_dir / "llama-server"),
                "mmproj_path": str(models_dir / "mmproj.gguf"),
                "params": {
                    "-c": 16384,
                    "-n": 2048,
                    "-t": 4,
                    "-b": 512,
                    "-ngl": "all",
                    "--temp": 1.2,
                    "--top-p": 0.9,
                    "--flash-attn": "on",
                    "--cache-type-k": "q8_0",
                    "--cache-type-v": "q4_0",
                    "--host": "0.0.0.0",
                    "benchmark_file_path": "/tmp/should-not-win.pdf",
                    "--unknown-flag": 5,
                },
                "custom_commands": "--port 8080\n--alias probe",
                "splitter_sizes": [400, 600],
            }
            apply_preset(window, preset, name="E2E llama.cpp")
            app.processEvents()

            # T1 — Pfade und Auswahl
            check("llama_cpp_path uebernommen",
                  window.llama_cpp_path == str(llama_dir), window.llama_cpp_path)
            check("exe_line zeigt Pfad",
                  window.exe_line.text() == str(llama_dir), window.exe_line.text())
            check("model_directory uebernommen",
                  window.model_directory == str(models_dir), window.model_directory)
            check("model_line zeigt Pfad",
                  window.model_line.text() == str(models_dir), window.model_line.text())
            check("selected_model auf Preset-Modell",
                  window.selected_model == str(model.resolve()),
                  f"{window.selected_model} != {model.resolve()}")
            check("engine_display zeigt llama-server",
                  "llama-server" in window.engine_display.text(),
                  window.engine_display.text())
            check("selected_executable auf Preset-Exe",
                  window.selected_executable == str(llama_dir / "llama-server"),
                  str(window.selected_executable))
            check("mmproj_line gefuellt",
                  window.mmproj_line.text() == str(models_dir / "mmproj.gguf"),
                  window.mmproj_line.text())
            check("custom_cmd_edit gefuellt",
                  window.custom_cmd_edit.toPlainText() == "--port 8080\n--alias probe",
                  repr(window.custom_cmd_edit.toPlainText()))
            sizes = window.splitter.sizes()
            ratio_ok = (len(sizes) >= 2 and sizes[0] + sizes[1] > 0
                        and abs(sizes[0] / (sizes[0] + sizes[1]) - 0.4) < 0.15)
            check("splitter_sizes angewendet (40:60)", ratio_ok, str(sizes))

            # T2 — Slider-Reihenfolge: Wert ueber altem Max (8192) nicht geclampt
            c_slider = window.param_sliders["-c"]["slider"]
            check("-c Wert 16384 ueber_nommen (nicht geclampt auf 8192)",
                  c_slider.value() == 16384, str(c_slider.value()))
            check("-c Maximum auf Modell-Kontext 32768 gehoben",
                  c_slider.maximum() == 32768, str(c_slider.maximum()))

            # T3 — uebrige Slider/Combos/Textfelder
            check("-n Wert 2048", window.param_sliders["-n"]["slider"].value() == 2048,
                  str(window.param_sliders["-n"]["slider"].value()))
            check("-t Wert 4", window.param_sliders["-t"]["slider"].value() == 4,
                  str(window.param_sliders["-t"]["slider"].value()))
            check("-b Wert 512", window.param_sliders["-b"]["slider"].value() == 512,
                  str(window.param_sliders["-b"]["slider"].value()))
            check("--temp Edit 1.20",
                  window.param_sliders["--temp"]["edit"].text() == "1.20",
                  window.param_sliders["--temp"]["edit"].text())
            check("--top-p Edit 0.90",
                  window.param_sliders["--top-p"]["edit"].text() == "0.90",
                  window.param_sliders["--top-p"]["edit"].text())
            check("--flash-attn Combo 'on'",
                  window.param_sliders["--flash-attn"]["combo"].currentText() == "on",
                  window.param_sliders["--flash-attn"]["combo"].currentText())
            check("--cache-type-k Combo 'q8_0'",
                  window.param_sliders["--cache-type-k"]["combo"].currentText() == "q8_0",
                  window.param_sliders["--cache-type-k"]["combo"].currentText())
            check("--cache-type-v Combo 'q4_0'",
                  window.param_sliders["--cache-type-v"]["combo"].currentText() == "q4_0",
                  window.param_sliders["--cache-type-v"]["combo"].currentText())
            check("--host Edit 0.0.0.0",
                  window.param_sliders["--host"]["edit"].text() == "0.0.0.0",
                  window.param_sliders["--host"]["edit"].text())

            # T4 — -ngl "all"
            check('-ngl "all": Checkbox an', window.ngl_all_checkbox.isChecked(),
                  "Checkbox nicht angekreuzt")
            check('-ngl "all": Edit zeigt "all"',
                  window.param_sliders["-ngl"]["edit"].text() == "all",
                  window.param_sliders["-ngl"]["edit"].text())
            check('-ngl "all": Slider 0',
                  window.param_sliders["-ngl"]["slider"].value() == 0,
                  str(window.param_sliders["-ngl"]["slider"].value()))

            # T5 — benchmark_file_path ueberschrieben?
            check("benchmark_file_path unangetastet",
                  window.param_sliders["benchmark_file_path"]["edit"].text() == "/tmp/keep-me.pdf",
                  window.param_sliders["benchmark_file_path"]["edit"].text())

            # T6/T7 — Command-Build und Flag-Reset
            args = get_full_args(window)
            def has_pair(flag, value):
                return flag in args and args.index(flag) + 1 < len(args) \
                    and args[args.index(flag) + 1] == value
            check("Command: -c 16384", has_pair("-c", "16384"), str(args))
            check("Command: -n 2048", has_pair("-n", "2048"), str(args))
            check("Command: -t 4", has_pair("-t", "4"), str(args))
            check("Command: -b 512", has_pair("-b", "512"), str(args))
            check("Command: -ngl all", has_pair("-ngl", "all"), str(args))
            check("Command: --temp 1.20", has_pair("--temp", "1.20"), str(args))
            check("Command: --top-p 0.90", has_pair("--top-p", "0.90"), str(args))
            check("Command: --flash-attn on", has_pair("--flash-attn", "on"), str(args))
            check("Command: --cache-type-k q8_0", has_pair("--cache-type-k", "q8_0"), str(args))
            check("Command: --cache-type-v q4_0", has_pair("--cache-type-v", "q4_0"), str(args))
            check("Command: --host 0.0.0.0", has_pair("--host", "0.0.0.0"), str(args))
            check("Command: Custom-Commands (--port 8080)",
                  has_pair("--port", "8080"), str(args))
            check("Command: Custom-Commands (--alias probe)",
                  has_pair("--alias", "probe"), str(args))
            check("Command: --slot-save-path gesetzt",
                  "--slot-save-path" in args, str(args))
            check("Command: benchmark_file_path NICHT im Command",
                  "benchmark_file_path" not in args and "/tmp/should-not-win.pdf" not in args,
                  str(args))
            check("Command: unbekannter Flag fehlt",
                  "--unknown-flag" not in args, str(args))
            check("loading_preset nach Load zurueckgesetzt",
                  window.loading_preset is False, str(window.loading_preset))

            # ── Preset mit Modell ausserhalb des Dropdowns (T8/T9) ─────
            apply_preset(window, {
                "name": "Alien minimal",
                "llama_cpp_path": str(llama_dir),
                "model_directory": str(models_dir),
                "selected_model": str(alien_model),
                "params": {"-c": 8192},
            }, name="Alien minimal")
            app.processEvents()
            debug_text = window.debug_text.toPlainText()
            check("Modell ausserhalb Dropdowns: Warnung im Debug-Panel",
                  "Alien-70B.gguf" in debug_text, debug_text[-400:])
            check("Alien-Preset: custom_cmd_edit geleert (altes Preset ohne Key)",
                  window.custom_cmd_edit.toPlainText() == "",
                  repr(window.custom_cmd_edit.toPlainText()))
            check("Alien-Preset: mmproj_line geleert",
                  window.mmproj_line.text() == "", window.mmproj_line.text())
            check("Alien-Preset: -c 8192 uebernommen",
                  window.param_sliders["-c"]["slider"].value() == 8192,
                  str(window.param_sliders["-c"]["slider"].value()))
            check("Alien-Preset: -c Maximum auf Modell-Kontext 16384",
                  window.param_sliders["-c"]["slider"].maximum() == 16384,
                  str(window.param_sliders["-c"]["slider"].maximum()))

            # ── Leeres Preset: kein Crash (T9) ──────────────────────────
            apply_preset(window, {}, name="Leer")
            app.processEvents()
            check("Leeres Preset: kein Crash, Flag zurueckgesetzt",
                  window.loading_preset is False, str(window.loading_preset))

            # ── Preset -c ueber Modell-Kontext: Maximum hebt an (T2b) ───
            apply_preset(window, {
                "name": "Riesiger Kontext",
                "llama_cpp_path": str(llama_dir),
                "model_directory": str(models_dir),
                "selected_model": str(model),
                "params": {"-c": 65536},
            }, name="Riesiger Kontext")
            app.processEvents()
            check("-c 65536 ueber Modell-Kontext: Wert uebernommen",
                  window.param_sliders["-c"]["slider"].value() == 65536,
                  str(window.param_sliders["-c"]["slider"].value()))
            check("-c 65536 ueber Modell-Kontext: Maximum 65536",
                  window.param_sliders["-c"]["slider"].maximum() == 65536,
                  str(window.param_sliders["-c"]["slider"].maximum()))

            # ── T10: Basalt-Session -> llama-Preset schaltet die Engine ──
            # Regression: apply_preset leitet den kompletten Engine-Zustand
            # aus dem Preset ab. Ein vorher aktiver Basalt-Zustand
            # (basalt_path, basalt-Exe, .basalt-Modell) darf die Engine
            # eines llama-Presets nicht mehr dominieren.
            basalt_root = tmpdir / "basalt-install"
            (basalt_root / "bin").mkdir(parents=True)
            basalt_bin = basalt_root / "bin" / "basalt"
            basalt_bin.write_text(
                "#!/bin/sh\necho 'basalt 0.7.3 (fake)'\n"
                "echo 'usage: basalt serve [options]'\n")
            basalt_bin.chmod(0o755)
            basalt_model = basalt_root / "models" / "Probe-4B.basalt"
            basalt_model.parent.mkdir(parents=True)
            basalt_model.write_bytes(b"")

            window.basalt_path = str(basalt_root)
            window.selected_executable = str(basalt_bin)
            window.selected_model = str(basalt_model)
            window.apply_engine_mode()
            app.processEvents()
            check("T10 Vor-Zustand: Basalt-Modus aktiv",
                  window.engine_display.text().startswith("basalt"),
                  window.engine_display.text())

            apply_preset(window, {
                "name": "Llama nach Basalt",
                "llama_cpp_path": str(llama_dir),
                "model_directory": str(models_dir),
                "selected_model": str(model),
                "params": {"-c": 4096},
            }, name="Llama nach Basalt")
            app.processEvents()
            check("T10 llama-Preset nach Basalt-Session: Engine llama-server",
                  detect_engine(window) == "llama-server", detect_engine(window))
            check("T10 llama-Preset: Display zeigt llama-server",
                  window.engine_display.text().startswith("llama-server"),
                  window.engine_display.text())
            check("T10 llama-Preset: Header llama.cpp Verzeichnis:",
                  window.exe_dir_header.text() == "llama.cpp Verzeichnis:",
                  window.exe_dir_header.text())
            check("T10 llama-Preset: exe_line = Preset-Pfad",
                  window.exe_line.text() == str(llama_dir), window.exe_line.text())
            check("T10 llama-Preset: -c Label llama.cpp-Variante",
                  window.param_row_widgets["-c"]["label"].text() == "Kontextgröße (-c)",
                  window.param_row_widgets["-c"]["label"].text())
            args = get_full_args(window)
            check("T10 llama-Preset: Command startet mit llama-server",
                  bool(args) and Path(args[0]).name == "llama-server", str(args[:2]))
            check("T10 llama-Preset: Preset-Modell uebernommen",
                  window.selected_model == str(model.resolve()), window.selected_model)

            # ── T11: llama-Session -> Basalt-Preset schaltet zurueck ────
            apply_preset(window, {
                "name": "Basalt nach Llama",
                "basalt_path": str(basalt_root),
                "model_directory": str(basalt_root / "models"),
                "selected_model": str(basalt_model),
                "params": {"-c": 8192},
            }, name="Basalt nach Llama")
            app.processEvents()
            check("T11 Basalt-Preset: Engine basalt",
                  detect_engine(window) == "basalt", detect_engine(window))
            check("T11 Basalt-Preset: Display zeigt basalt",
                  window.engine_display.text().startswith("basalt"),
                  window.engine_display.text())
            check("T11 Basalt-Preset: Header Basalt-Verzeichnis:",
                  window.exe_dir_header.text() == "Basalt-Verzeichnis:",
                  window.exe_dir_header.text())
            args = get_full_args(window)
            check("T11 Basalt-Preset: Command = basalt serve <modell>",
                  len(args) >= 2 and Path(args[0]).name == "basalt"
                  and args[1] == "serve", str(args[:3]))
        finally:
            window.close()
            app.processEvents()

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURES: {FAILURES}")
        sys.exit(1)
    print("ALLE PROBEN OK")
    sys.exit(0)


if __name__ == '__main__':
    main()