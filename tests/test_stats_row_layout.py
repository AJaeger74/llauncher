#!/usr/bin/env python3
"""Regressionstest fuer die Stats-Zeile (Buttons + GPU-Output).

Die GPU-Statistiken stehen RECHTS von den Buttons. Aendert sich der
Label-Text (andere GPU-Werte, CX-Suffix erscheint/verschwindet),
durfen die Button-Positionen NICHT verrutschen — das Label ist das
letzte Widget der Zeile, seine Breitenaenderung puffert das Layout.

Verifiziert mit der ECHTEN llauncher-UI (offscreen, temporaeres Home).
Das echte ~/.llauncher wird nicht angefasst; Timer und GPU-Monitor
werden direkt nach dem Bau gestoppt (laufender Server auf :8080).

Run: QT_QPA_PLATFORM=offscreen .venv/bin/python tests/test_stats_row_layout.py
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

# Kurz vs. lang: wie echte update_gpu_display-Texte (mit/ohne CX-Suffix)
SHORT = "GPU: 5% | VRAM: 1024/8192MB | Temp: 42°C | Power: 30.0W"
LONG = ("GPU: 45% | VRAM: 18.2/23.6 GB ✓ | 18.2/23.6 GB | Temp: 71°C | "
        "Power: 250.0W | CX: 123,456/262,144 (47%) | speculative")


def check(name, cond, detail=""):
    if cond:
        print(f"PASS  {name}")
    else:
        FAILURES.append(name)
        print(f"FAIL  {name}: {detail}")


def main():
    with tempfile.TemporaryDirectory(prefix='llauncher-layout-') as tmp, \
            patch.object(Path, 'home', return_value=Path(tmp)):
        from PyQt6.QtCore import QPoint
        from PyQt6.QtWidgets import QApplication, QPushButton
        from core.i18n import I18nManager
        I18nManager.get_instance().load_language('de')
        from llauncher import llauncher

        app = QApplication([])
        window = llauncher()
        try:
            window.show()
            # Breit genug, dass die volle Button-Zeile (~1520px) plus
            # GPU-Label auch im langen Zustand (CX-Suffix) fitst — die
            # Umstellung garantiert Stabilität, wenn die Zeile passt.
            # (Bei sehr schmalem Fenster + langem Text komprimiert das
            # Layout weiterhin — das ist ein Kapazitäts-, kein
            # Reihenfolge-Problem und war schon vorher so.)
            window.resize(2560, 1440)
            app.processEvents()
            # Echten Server auf :8080 und Polling vermeiden
            window.process_check_timer.stop()
            mon = getattr(window, 'gpu_monitor', None)
            if mon is not None:
                mon.stop()
            app.processEvents()

            def snapshot():
                app.processEvents()
                out = {}
                for b in window.findChildren(QPushButton):
                    txt = b.text()
                    if not txt or b.isHidden():
                        continue
                    # Position in Fensterkoordinaten (Buttons hängen
                    # teilweise in presets_frame — verschiedene Parents)
                    origin = b.mapTo(window, QPoint(0, 0))
                    out[txt] = (origin.x(), origin.y(), b.width(), b.height())
                return out

            window.stats_label.setText(SHORT)
            before = snapshot()
            window.stats_label.setText(LONG)
            after = snapshot()

            moved = {k: (before.get(k), after.get(k))
                     for k in after
                     if k in before and before[k] != after[k]}
            check("Button-Positionen stabil bei GPU-Textwechsel",
                  not moved, moved)

            # Reihenfolge: jedes Widget derselben Zeile (y-Bereich des
            # Labels) liegt links vom GPU-Label
            label_origin = window.stats_label.mapTo(window, QPoint(0, 0))
            label_h = window.stats_label.height()
            same_row = []
            for b in window.findChildren(QPushButton):
                txt = b.text()
                if not txt or b.isHidden():
                    continue
                origin = b.mapTo(window, QPoint(0, 0))
                if origin.y() < label_origin.y() + label_h and \
                        origin.y() + b.height() > label_origin.y():
                    same_row.append((txt, origin.x() + b.width()))
            right_of_label = [t for t, right_edge in same_row
                              if right_edge > label_origin.x()]
            check("GPU-Label rechts von allen Buttons",
                  not right_of_label, right_of_label)

            # Das Label selbst darf die Breite wechseln (das ist der
            # ganze Sinn der Umstellung): kurzer vs. langer Text
            window.stats_label.setText(SHORT)
            app.processEvents()
            w_short = window.stats_label.width()
            window.stats_label.setText(LONG)
            app.processEvents()
            w_long = window.stats_label.width()
            check("Label-Breite folgt dem Text", w_long > w_short,
                  f"short={w_short} long={w_long}")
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