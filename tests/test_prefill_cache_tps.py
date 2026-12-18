"""Preload-TPS bei Cache-Hit: Rate aus den NEU gelesenen Tokens (prompt_n),
nicht aus der Gesamtzahl — und Cache-Hit sichtbar im Detail-Report.

Hintergrund: Basalts `prompt_ms` deckt nur die neu gelesenen Tokens ab (der
gecachte KV-Prefix ist gratis; service.py request_timings: prompt_n =
prompt_tokens - cache_n). Lantielt die Gesamtzahl durch diese Zeit, explodiert
die Preload-TPS bei Cache-Hit ins Millionental.

Run: QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest tests.test_prefill_cache_tps
"""

import sys
from pathlib import Path

# Make repo-root modules importable when tests run from tests/ directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')


class _FakeThread:
    def __init__(self, metrics):
        self._metrics = metrics


class _FakeMgr:
    def __init__(self, metrics):
        self.bench_thread = _FakeThread(metrics)

    def get_last_benchmark_command(self):
        return "cmd"


class _FakeDebug:
    def __init__(self):
        self.lines = []

    def toPlainText(self):
        return ""

    def append(self, s):
        self.lines.append(s)


class _FakeLabel:
    def setText(self, s):
        pass


class _FakeWindow:
    """Minimaler Ersatz fuer das Hauptfenster — nur die Attribute, die
    on_benchmark_finished beruehrt."""

    def __init__(self, metrics):
        self.benchmark_manager = _FakeMgr(metrics)
        self.debug_text = _FakeDebug()
        self.status_label = _FakeLabel()
        self.light_theme = False

    def build_full_command(self):
        return "cmd"


def _run_finished(metrics):
    """Ruft on_benchmark_finished mit gefaktem Fenster + gemocktem Dialog auf
    und liefert (captured_kwargs, debug_text_lines)."""
    from unittest.mock import patch
    import llauncher as ll_mod
    import benchmark.benchmark_mixin as bm

    # Tests pruefen englische Debug-Zeilen — Sprache deterministisch
    # auf 'en' setzen, unabhaengig davon, was andere Test-Module laden.
    from core.i18n import I18nManager
    I18nManager.get_instance().load_language("en")

    captured = {}

    def fake_ask(window, debug, status, tps, tokens, command, **kw):
        captured.update(kw)
        captured["_tps"] = tps
        captured["_tokens"] = tokens

    win = _FakeWindow(metrics)
    with patch.object(bm, "ask_quality_and_save_benchmark", fake_ask):
        ll_mod.llauncher.on_benchmark_finished(win, tps=438.0, token_count=1487)
    return captured, win.debug_text.lines


class PrefillCacheTpsTests(unittest.TestCase):

    def test_cache_hit_uses_new_tokens_for_tps(self):
        # User-Fall: 9982 Prompt-Tokens, ueberwiegend cache-getroffen,
        # prompt_ms ~2.9 ms -> nur 82 Tokens neu gelesen.
        metrics = {
            "eval_time": 3.3937, "prompt_eval_time": 0.0029,
            "prefill_tokens": 9982, "completion_tokens": 1487,
            "total_tokens": 11469,
            "prefill_tokens_new": 82, "cache_tokens": 9900,
        }
        cap, debug_lines = _run_finished(metrics)
        # TPS aus 82 neuen Tokens, nicht aus 9982
        self.assertAlmostEqual(cap["preload_tps"], 82 / 0.0029, places=1)
        self.assertLess(cap["preload_tps"], 100000)   # sicher nicht 3.4 Mio
        # Preload-Tokens bleiben die Gesamtzahl (Prompt-Groesse)
        self.assertEqual(cap["preload_tokens"], 9982)
        # Cache-Hit ist im Detail-Report sichtbar
        joined = "\n".join(debug_lines)
        self.assertIn("82 read", joined)
        self.assertIn("9900 cached", joined)

    def test_no_cache_info_falls_back_to_total(self):
        # llama.cpp liefert kein prompt_n/cache_n -> altes Verhalten
        # (Gesamtzahl / prompt_eval_time), keine Cache-Zeile.
        metrics = {
            "eval_time": 1.0, "prompt_eval_time": 2.0,
            "prefill_tokens": 1000, "completion_tokens": 100,
            "total_tokens": 1100,
        }
        cap, debug_lines = _run_finished(metrics)
        self.assertAlmostEqual(cap["preload_tps"], 1000 / 2.0, places=1)
        joined = "\n".join(debug_lines)
        self.assertNotIn("cached", joined)

    def test_full_cache_no_new_tokens(self):
        # Kompletter Cache-Hit: prompt_n = 0 -> keine neuen Tokens gelesen,
        # also TPS 0 (0/zeit). Wichtig: keine Division-by-Zero-Exception.
        metrics = {
            "eval_time": 1.0, "prompt_eval_time": 0.001,
            "prefill_tokens": 500, "completion_tokens": 50,
            "total_tokens": 550,
            "prefill_tokens_new": 0, "cache_tokens": 500,
        }
        cap, debug_lines = _run_finished(metrics)
        self.assertEqual(cap["preload_tps"], 0)
        # Cache-Hit sichtbar: 0 gelesen, 500 gecacht
        joined = "\n".join(debug_lines)
        self.assertIn("0 read", joined)
        self.assertIn("500 cached", joined)


class CacheBustNonceTests(unittest.TestCase):
    """Cache-Busting-Nonce: macht jeden Benchmark-Lauf zum kalten Prefill,
    damit der Server prompt_ms meldet und der timings-Block (Preload/Gen)
    auch bei übernommenem (warmgecachten) Server vorhanden ist."""

    def test_nonce_unique_per_call(self):
        from benchmark.http_benchmark_thread import HTTPBenchmarkRunner
        n1 = HTTPBenchmarkRunner._cache_bust_nonce()
        n2 = HTTPBenchmarkRunner._cache_bust_nonce()
        self.assertNotEqual(n1, n2)

    def test_nonce_format(self):
        from benchmark.http_benchmark_thread import HTTPBenchmarkRunner
        n = HTTPBenchmarkRunner._cache_bust_nonce()
        self.assertTrue(n.startswith("[[bmk-"))
        self.assertTrue(n.endswith("]]"))
        # Aufbau: [[bmk-<timestamp>-<hex8>]]
        parts = n[2:-2].split("-")
        self.assertEqual(len(parts), 3)
        self.assertEqual(parts[0], "bmk")
        self.assertTrue(parts[1].isdigit())
        self.assertEqual(len(parts[2]), 8)

    def test_nonce_breaks_prompt_prefix(self):
        # Zwei Läufe mit gleichem Basis-Prompt ergeben unterschiedliche
        # Final-Prompts -> Basalt kann den Praefix nicht mehr cachen.
        from benchmark.http_benchmark_thread import HTTPBenchmarkRunner
        base = "Erkläre die Quantenverschränkung."
        p1 = f"{HTTPBenchmarkRunner._cache_bust_nonce()}\n{base}"
        p2 = f"{HTTPBenchmarkRunner._cache_bust_nonce()}\n{base}"
        self.assertNotEqual(p1, p2)
        self.assertTrue(p1.startswith("[[bmk-"))


class BasaltDoneLineTests(unittest.TestCase):
    """Fallback: Prefill-/Generation-Zahlen aus der Basalt-Engine-Zeile
    '[server] ... done' in server.log, wenn die HTTP-Antwort keine Timings
    liefert (z. B. übernommener Server im Standard-Modus)."""

    SAMPLE = ("[server] s1 done  pp=9991/0c 1.0s 10164t/s  tg=2046 520.2t/s "
              "acc=66% dl=2.5  ttft=1.0s  end=stop")

    def test_parse_done_line(self):
        from llauncher import parse_basalt_done_line
        r = parse_basalt_done_line(self.SAMPLE)
        self.assertEqual(r["prefill_tokens"], 9991)
        self.assertAlmostEqual(r["prompt_eval_time_ms"], 1000.0)
        self.assertEqual(r["gen_tokens"], 2046)
        # eval_time_ms = gen_tokens / gen_rate * 1000
        self.assertAlmostEqual(r["eval_time_ms"], 2046 / 520.2 * 1000, places=1)

    def test_parse_non_matching_line(self):
        from llauncher import parse_basalt_done_line
        self.assertIsNone(parse_basalt_done_line("[server] some other line"))
        self.assertIsNone(parse_basalt_done_line(""))
        self.assertIsNone(parse_basalt_done_line(None))

    def test_read_from_file_last_wins(self):
        import tempfile
        import os
        from llauncher import read_basalt_done_metrics
        with tempfile.TemporaryDirectory() as tmp:
            log = os.path.join(tmp, "server.log")
            with open(log, "w") as f:
                f.write("[server] s0 done  pp=100/0c 0.5s 200t/s  tg=10 20t/s x\n")
                f.write("[server] s1 done  pp=9991/0c 1.0s 10164t/s  tg=2046 520.2t/s x\n")
            r = read_basalt_done_metrics(log)
            self.assertEqual(r["prefill_tokens"], 9991)  # letzte Zeile gewinnt

    def test_read_missing_file(self):
        from llauncher import read_basalt_done_metrics
        self.assertIsNone(read_basalt_done_metrics("/nonexistent/server.log"))

    def test_on_benchmark_finished_uses_done_line_fallback(self):
        # HTTP-Antwort ohne Timings (adoptierter Server, Standard-Modus):
        # die Fallback-Zahlen fuellen Preload- + Gen-Sektionen.
        from unittest.mock import patch
        import benchmark.benchmark_mixin as bm
        metrics = {
            "eval_time": None, "prompt_eval_time": None,
            "prefill_tokens": 9991, "completion_tokens": 2046,
            "total_tokens": 12037,
        }
        done = {"prompt_eval_time_ms": 1000.0, "prefill_tokens": 9991,
                "eval_time_ms": 3933.0, "gen_tokens": 2046}
        with patch.object(bm, "read_basalt_done_metrics",
                          return_value=done):
            cap, debug_lines = _run_finished(metrics)
        # Preload: 9991 Tokens / 1.0s
        self.assertAlmostEqual(cap["preload_tps"], 9991 / 1.0, places=0)
        self.assertEqual(cap["preload_tokens"], 9991)
        joined = "\n".join(debug_lines)
        self.assertIn("Prompt eval time", joined)
        self.assertIn("Generation time", joined)

    def test_http_timings_take_precedence_over_done_line(self):
        # Liefern die HTTP-Timings Werte, darf der Fallback nicht eingreifen.
        from unittest.mock import patch
        import benchmark.benchmark_mixin as bm
        metrics = {
            "eval_time": 2.0, "prompt_eval_time": 1.0,
            "prefill_tokens": 1000, "completion_tokens": 100,
            "total_tokens": 1100,
        }
        called = []
        with patch.object(bm, "read_basalt_done_metrics",
                          side_effect=lambda *a, **k: called.append(1)):
            cap, _ = _run_finished(metrics)
        self.assertEqual(called, [])  # Fallback ueberhaupt nicht aufgerufen
        self.assertAlmostEqual(cap["preload_tps"], 1000 / 1.0, places=1)


if __name__ == '__main__':
    unittest.main()