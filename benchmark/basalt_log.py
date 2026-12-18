"""Basalt-Engine-Log: Prefill-/Generation-Zahlen aus der done-Zeile.

Wenn die HTTP-Antwort keine Timings liefert (z. B. übernommener Server im
Standard-Modus), ist die Engine-Zeile in server.log die einzige Quelle:
  [server] s1 done  pp=9991/0c 1.0s 10164t/s  tg=2046 520.2t/s ...
Die Zeile erreicht debug_text erst VERSPAETET ueber den Log-Tailer (nach
on_benchmark_finished), daher wird server.log direkt gelesen.
"""

import re
from pathlib import Path


_BASALT_DONE_RE = re.compile(
    r'pp=(\d+)/(\d+)c\s+([\d.]+)s\s+([\d.]+)t/s\s+tg=(\d+)\s+([\d.]+)t/s')


def parse_basalt_done_line(line: str):
    """Extrahiert Prefill-/Generation-Zahlen aus einer Basalt-done-Zeile.

    Liefert {"prompt_eval_time_ms", "prefill_tokens", optional
    "eval_time_ms", "gen_tokens"} oder None, wenn die Zeile nicht passt.
    """
    m = _BASALT_DONE_RE.search(line or "")
    if not m:
        return None
    prefill_tokens = int(m.group(1))
    prefill_s = float(m.group(3))
    gen_tokens = int(m.group(5))
    gen_rate = float(m.group(6))
    out = {"prompt_eval_time_ms": prefill_s * 1000,
           "prefill_tokens": prefill_tokens}
    if gen_tokens > 0 and gen_rate > 0:
        out["eval_time_ms"] = gen_tokens / gen_rate * 1000
        out["gen_tokens"] = gen_tokens
    return out


def read_basalt_done_metrics(log_path=None):
    """Letzte Basalt-done-Zeile aus server.log lesen und parsen.

    None, wenn keine Datei existiert oder keine passende Zeile gefunden.
    Nur das Ende der Datei wird gelesen (die gesuchte Zeile steht hinten).
    """
    path = Path(log_path) if log_path else Path.home() / ".llauncher" / "server.log"
    try:
        if not path.is_file():
            return None
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 16384))
            tail = f.read()
    except OSError:
        return None
    result = None
    for line in tail.splitlines():
        parsed = parse_basalt_done_line(line)
        if parsed:
            result = parsed  # letzte Zeile gewinnt
    return result
