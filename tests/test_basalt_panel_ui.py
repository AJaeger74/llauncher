#!/usr/bin/env python3
"""Offscreen-E2E-Test fuer das Basalt-Parameter-Panel (echte Qt-Widgets).

Verifiziert mit der ECHTEN llauncher-UI:
1. Basalt-Modell waehlen -> Labels zeigen Basalt-Flag-Namen,
   llama.cpp-only-Zeilen sind ausgeblendet (isVisible False).
2. Abweichender Sampling-Slider -> Basalt-Flag im Command (get_full_args).
3. Zurueck zu .gguf -> Labels zurueck, Zeilen wieder sichtbar.

Das echte ~/.llauncher wird NICHT angefasst (temporaeres Home + Patch).
Der laufende Basalt-Server auf :8080 wird ueber gestoppte Timer
(process_check_timer, gpu_monitor) gemieden.

Run: QT_QPA_PLATFORM=offscreen .venv/bin/python tests/test_basalt_panel_ui.py
"""

import sys
from pathlib import Path

# Make repo-root modules importable when tests run from tests/ directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import sys
import tempfile
from pathlib import Path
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


def main():
    with tempfile.TemporaryDirectory(prefix='llauncher-panel-') as tmp, \
            patch.object(Path, 'home', return_value=Path(tmp)):
        from PyQt6.QtWidgets import QApplication
        from core.i18n import I18nManager
        I18nManager.get_instance().load_language('de')
        from llauncher import llauncher
        from engines.command_builder import (get_full_args, update_engine_param_ui,
                                     BASELT_HIDDEN_PARAMS, BASELT_PARAM_LABELS)

        tmpdir = Path(tmp)
        # Fake-Basalt-Installation + Modellverzeichnis
        install = tmpdir / 'basalt-install'
        (install / 'models').mkdir(parents=True)
        (install / 'bin').mkdir()
        (install / '.venv' / 'bin').mkdir(parents=True)
        basalt_model = install / 'models' / 'Probe.basalt'
        basalt_model.write_bytes(b'not really a basalt pack')
        (install / 'bin' / 'basalt').write_bytes(b'#!/bin/sh\nexit 0\n')
        (install / '.venv' / 'bin' / 'python3').write_bytes(b'')
        gguf_model = install / 'models' / 'probe.gguf'
        gguf_model.write_bytes(b'GGUF' + b'\x00' * 64)

        app = QApplication([])
        window = llauncher()
        try:
            window.show()
            app.processEvents()
            # Echten Server auf :8080 vermeiden: Timer stoppen, damit weder
            # Adoption noch /slots-Polling den Zustand verstecken.
            window.process_check_timer.stop()
            mon = getattr(window, 'gpu_monitor', None)
            if mon is not None:
                mon.stop()

            # Modellverzeichnis auf die Fake-Installation setzen
            window.model_directory = str(install / 'models')
            window.update_model_dropdown()
            app.processEvents()

            # --- Basalt-Modell waehlen ---
            idx = -1
            from PyQt6.QtCore import Qt
            for i in range(window.model_combo.count()):
                if window.model_combo.itemData(i, role=Qt.ItemDataRole.UserRole) == basalt_model.name:
                    idx = i
                    break
            check("basalt model in dropdown", idx >= 0, f"count={window.model_combo.count()}")
            if idx >= 0:
                window.model_combo.setCurrentIndex(idx)
                window.on_model_selected_from_index(idx)
                app.processEvents()

            check("selected_model is .basalt",
                  str(window.selected_model).endswith('.basalt'), str(window.selected_model))

            # 1a) Labels zeigen Basalt-Namen
            rows = window.param_row_widgets
            label_ok = all(
                rows[k]['label'].text().endswith(f"({flag})")
                for k, flag in BASELT_PARAM_LABELS.items() if k in rows
            )
            check("labels show Basalt flag names", label_ok,
                  {k: rows[k]['label'].text() for k in BASELT_PARAM_LABELS if k in rows})

            # 1b) llama.cpp-only-Zeilen ausgeblendet (Label UND Feld)
            hidden_ok = all(
                not rows[k]['label'].isVisible() and not rows[k]['field'].isVisible()
                for k in BASELT_HIDDEN_PARAMS if k in rows
            )
            check("llama-only rows hidden in Basalt mode", hidden_ok,
                  {k: (rows[k]['label'].isVisible(), rows[k]['field'].isVisible())
                   for k in BASELT_HIDDEN_PARAMS if k in rows})

            # Kontrollgruppe: nicht versteckte Zeilen bleiben sichtbar
            visible_ok = all(
                rows[k]['label'].isVisible()
                for k in rows if k not in BASELT_HIDDEN_PARAMS
            )
            check("non-llama-only rows stay visible", visible_ok)

            # 1c) Directory-Feld: Header zeigt "Basalt-Verzeichnis", das Feld
            #     den Installations-Root (aus dem Modellpfad abgeleitet)
            check("dir header switches to Basalt directory",
                  window.exe_dir_header.text() == "Basalt-Verzeichnis:",
                  window.exe_dir_header.text())
            check("dir field shows Basalt install root",
                  window.exe_line.text() == str(install),
                  window.exe_line.text())

            # 1d) KV-Combo (--kv): im Basalt-Modus sichtbar und gefuellt
            #     (Fallback-Liste — das Fake-Binary hat kein --help-Output)
            kv_row = window.param_row_widgets.get('--kv')
            check("kv row visible in Basalt mode",
                  kv_row is not None and kv_row['label'].isVisible() and kv_row['field'].isVisible(),
                  f"row={kv_row is not None}")
            kv_combo = window.param_sliders.get('--kv', {}).get('combo')
            check("kv combo populated (fallback options)",
                  kv_combo is not None and kv_combo.count() >= 5
                  and kv_combo.itemText(0) == 'fp16'
                  and 'nvfp4' in [kv_combo.itemText(i) for i in range(kv_combo.count())],
                  [kv_combo.itemText(i) for i in range(kv_combo.count())] if kv_combo else None)
            # Zeilen-Reihenfolge: KV-Combo direkt hinter Context Size — im
            # Basalt-Modus damit sichtbar zwischen Context Size und
            # Temperature (die llama-only-Zeilen dazwischen sind ausgeblendet)
            row_keys = list(window.param_row_widgets.keys())
            check("kv row built right after -c",
                  '--kv' in row_keys and row_keys.index('--kv') == row_keys.index('-c') + 1,
                  str(row_keys[:5]))
            ctx_y = window.param_row_widgets['-c']['label'].y()
            kv_y = window.param_row_widgets['--kv']['label'].y()
            temp_y = window.param_row_widgets['--temp']['label'].y()
            check("kv row visually between Context Size and Temperature",
                  ctx_y < kv_y < temp_y, f"y: ctx={ctx_y} kv={kv_y} temp={temp_y}")
            # Ausrichtung: KV-Combo liegt im Wrapper wie die Slider-Zeilen —
            # linke Kante bündig mit dem Context-Size-Slider (ein nacktes
            # Combo sass 9px weiter links an der Spaltkante)
            from PyQt6.QtWidgets import QSlider
            parent_w = window.params_widget
            kv_x = kv_combo.mapTo(parent_w, kv_combo.pos()).x()
            c_field = window.param_row_widgets['-c']['field']
            c_slider = next((c for c in c_field.children()
                             if isinstance(c, QSlider)), None)
            check("kv combo left edge aligned with Context Size slider",
                  c_slider is not None
                  and kv_x == c_slider.mapTo(parent_w, c_slider.pos()).x(),
                  f"kv={kv_x} ctx={c_slider.mapTo(parent_w, c_slider.pos()).x() if c_slider else None}")

            # 1e) Max-Running-Zeile: sichtbar im Basalt-Modus, an der
            #     Position der -np-Zeile (build_order: insert_after "-np")
            #     — sichtbar zwischen KV Cache und Temperature
            mr_row = window.param_row_widgets.get('--max-running')
            check("max-running row visible in Basalt mode",
                  mr_row is not None and mr_row['label'].isVisible() and mr_row['field'].isVisible(),
                  f"row={mr_row is not None}")
            check("max-running row built at the -np position",
                  '--max-running' in row_keys and row_keys.index('--max-running') == row_keys.index('-np') + 1,
                  str(row_keys[:8]))
            mr_y = window.param_row_widgets['--max-running']['label'].y()
            check("max-running visually between KV Cache and Temperature",
                  kv_y < mr_y < temp_y, f"y: kv={kv_y} mr={mr_y} temp={temp_y}")

            # 2) Sampling-Sliderabweichung -> Basalt-Flag im Command
            # (Edit-Widget liegt in param_sliders, nicht in param_row_widgets)
            temp_sliders = window.param_sliders.get('--temp')
            check("--temp slider present", isinstance(temp_sliders, dict) and 'edit' in temp_sliders)
            if isinstance(temp_sliders, dict) and temp_sliders.get('edit') is not None:
                temp_sliders['edit'].setText('1.20')
                app.processEvents()
            args = get_full_args(window)
            check("--temperature 1.20 in command",
                  '--temperature' in args and args[args.index('--temperature') + 1] == '1.20',
                  str(args))
            check("--temp (llama name) NOT in command", '--temp' not in args, str(args))
            check("-c (llama name) NOT in command", '-c' not in args, str(args))
            check("--max-context in command", '--max-context' in args, str(args))
            check("no llama-only flags leak",
                  not any(f in args for f in ('-n', '-t', '-b', '-ngl', '--flash-attn',
                                              '--slot-save-path', '--cache-type-k',
                                              '--cache-type-v', '-np')), str(args))

            # 2b) KV-Combo: Abweichung -> --kv im Command; auf Default fp16
            #     -> kein --kv (Basalts modell-eigene Defaults bleiben wirksam)
            kv_combo.setCurrentText('int8')
            app.processEvents()
            args = get_full_args(window)
            check("--kv int8 in command on deviation",
                  '--kv' in args and args[args.index('--kv') + 1] == 'int8', str(args))
            kv_combo.setCurrentText('fp16')
            app.processEvents()
            args = get_full_args(window)
            check("no --kv at default fp16", '--kv' not in args, str(args))

            # 2c) Max-Running-Slider: Abweichung -> --max-running im
            #     Command; auf Default 64 -> kein --max-running (Basalt's
            #     eigenes Default "the model's most" greift)
            mr_slider = window.param_sliders['--max-running']['slider']
            mr_slider.setValue(4)
            app.processEvents()
            args = get_full_args(window)
            check("--max-running 4 in command on deviation",
                  '--max-running' in args and args[args.index('--max-running') + 1] == '4', str(args))
            mr_slider.setValue(64)
            app.processEvents()
            args = get_full_args(window)
            check("no --max-running at default 64", '--max-running' not in args, str(args))

            # 3) Zurueck zu .gguf -> Labels + Sichtbarkeit zurueck
            idx_gguf = -1
            for i in range(window.model_combo.count()):
                if window.model_combo.itemData(i, role=Qt.ItemDataRole.UserRole) == gguf_model.name:
                    idx_gguf = i
                    break
            check("gguf model in dropdown", idx_gguf >= 0)
            if idx_gguf >= 0:
                window.model_combo.setCurrentIndex(idx_gguf)
                window.on_model_selected_from_index(idx_gguf)
                app.processEvents()
            label_back = all(
                rows[k]['label'].text().endswith(f"({k})")
                for k in BASELT_PARAM_LABELS if k in rows
            )
            check("labels back to llama names", label_back,
                  {k: rows[k]['label'].text() for k in BASELT_PARAM_LABELS if k in rows})
            visible_back = all(
                rows[k]['label'].isVisible() and rows[k]['field'].isVisible()
                for k in BASELT_HIDDEN_PARAMS if k in rows
            )
            check("llama-only rows visible again", visible_back)
            check("dir header back to llama.cpp directory",
                  window.exe_dir_header.text() == "llama.cpp Verzeichnis:",
                  window.exe_dir_header.text())
            check("dir field back to llama_cpp_path",
                  window.exe_line.text() == window.llama_cpp_path,
                  window.exe_line.text())
            check("kv row hidden in llama mode",
                  not window.param_row_widgets['--kv']['label'].isVisible())
            check("max-running row hidden in llama mode",
                  not window.param_row_widgets['--max-running']['label'].isVisible())

            # Debug-Panel zeigt Engine-Marker im Basalt-Modus noch einmal
            window.model_combo.setCurrentIndex(idx)
            window.on_model_selected_from_index(idx)
            app.processEvents()
            debug_text = window.debug_text.toPlainText()
            check("debug panel shows 'Engine: basalt serve'",
                  'Engine: basalt serve' in debug_text, debug_text[:300])

            # 4) Basalt-Preset-Load: `basalt_path` -> window.basalt_path,
            #    Directory-Feld zeigt den Root; llama_cpp_path bleibt
            #    unangetastet (Basalt-Presets tragen keinen llama_cpp_path)
            llama_path_before = window.llama_cpp_path
            from core.storage import apply_preset
            window.basalt_path = None
            apply_preset(window, {
                "name": "E2E Basalt",
                "basalt_path": str(install),
                "model_directory": str(install / "models"),
                "selected_model": str(basalt_model),
                "params": {},
                "custom_commands": "--port 8080\n--kv nvfp4\n--max-running 2",
            })
            app.processEvents()
            check("apply_preset sets basalt_path",
                  window.basalt_path == str(install), str(window.basalt_path))
            check("apply_preset shows Basalt root in dir field",
                  window.exe_line.text() == str(install), window.exe_line.text())
            check("apply_preset leaves llama_cpp_path untouched",
                  window.llama_cpp_path == llama_path_before,
                  f"{window.llama_cpp_path} != {llama_path_before}")
            check("apply_preset routes custom --kv to combo",
                  window.param_sliders['--kv']['combo'].currentText() == 'nvfp4',
                  window.param_sliders['--kv']['combo'].currentText())
            check("apply_preset routes custom --max-running to slider",
                  window.param_sliders['--max-running']['slider'].value() == 2,
                  str(window.param_sliders['--max-running']['slider'].value()))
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