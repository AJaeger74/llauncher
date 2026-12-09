"""Preload-TPS bei Cache-Hit: Rate aus den NEU gelesenen Tokens (prompt_n),
nicht aus der Gesamtzahl — und Cache-Hit sichtbar im Detail-Report.

Hintergrund: Basalts `prompt_ms` deckt nur die neu gelesenen Tokens ab (der
gecachte KV-Prefix ist gratis; service.py request_timings: prompt_n =
prompt_tokens - cache_n). Lantielt die Gesamtzahl durch diese Zeit, explodiert
die Preload-TPS bei Cache-Hit ins Millionental.

Run: QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest test_prefill_cache_tps
"""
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

    captured = {}

    def fake_ask(window, debug, status, tps, tokens, command, **kw):
        captured.update(kw)
        captured["_tps"] = tps
        captured["_tokens"] = tokens

    win = _FakeWindow(metrics)
    with patch.object(ll_mod, "ask_quality_and_save_benchmark", fake_ask):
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
        from http_benchmark_thread import HTTPBenchmarkRunner
        n1 = HTTPBenchmarkRunner._cache_bust_nonce()
        n2 = HTTPBenchmarkRunner._cache_bust_nonce()
        self.assertNotEqual(n1, n2)

    def test_nonce_format(self):
        from http_benchmark_thread import HTTPBenchmarkRunner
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
        from http_benchmark_thread import HTTPBenchmarkRunner
        base = "Erkläre die Quantenverschränkung."
        p1 = f"{HTTPBenchmarkRunner._cache_bust_nonce()}\n{base}"
        p2 = f"{HTTPBenchmarkRunner._cache_bust_nonce()}\n{base}"
        self.assertNotEqual(p1, p2)
        self.assertTrue(p1.startswith("[[bmk-"))


if __name__ == '__main__':
    unittest.main()