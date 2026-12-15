#!/usr/bin/env python3
"""Debug-Output-Regeln: ordnen Server-Log-Zeilen GUI-Aktionen zu.

Jede Regel ist ein (Pattern, Aktion)-Paar. Patterns sind Regexe (case-
insensitive compiliert); Aktionen sind Strings, die das Hauptfenster in
_check_output_rules verdrahtet. Neue Erkennungen hier eintragen — das
Hauptfenster muss nicht geändert werden, solange die Aktion bekannt ist.

Aktuelle Aktionen:
  restart  -> Server stoppen und neu starten (Auto-Restart)
"""

import re

OUTPUT_RULES = [
    # Image-Encoder-Warm-up scheitert an zu wenig VRAM: Der Server läuft
    # weiter, aber der Vision-Pfad ist in diesem Zustand unzuverlässig —
    # Stop + Neustart stellt einen sauberen Zustand wieder her.
    (re.compile(r"image encoder warm-up.*out\s+of\s+device\s+memory",
                re.IGNORECASE),
     "restart"),
]


def match_output_rule(line: str):
    """Gibt die Aktion der ersten Regel zurück, deren Pattern auf die
    Zeile passt — sonst None."""
    for pattern, action in OUTPUT_RULES:
        if pattern.search(line):
            return action
    return None