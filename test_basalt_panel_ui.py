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

Run: QT_QPA_PLATFORM=offscreen .venv/bin/python test_basalt_panel_ui.py
"""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

PROJ = Path(__file__).resolve().parent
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
        from i18n import I18nManager
        I18nManager.get_instance().load_language('de')
        from llauncher import llauncher
        from command_builder import (get_full_args, update_engine_param_ui,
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
            from storage import apply_preset
            window.basalt_path = None
            apply_preset(window, {
                "name": "E2E Basalt",
                "basalt_path": str(install),
                "model_directory": str(install / "models"),
                "selected_model": str(basalt_model),
                "params": {},
            })
            app.processEvents()
            check("apply_preset sets basalt_path",
                  window.basalt_path == str(install), str(window.basalt_path))
            check("apply_preset shows Basalt root in dir field",
                  window.exe_line.text() == str(install), window.exe_line.text())
            check("apply_preset leaves llama_cpp_path untouched",
                  window.llama_cpp_path == llama_path_before,
                  f"{window.llama_cpp_path} != {llama_path_before}")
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