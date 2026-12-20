#!/usr/bin/env python3
"""
Tests für den Basalt-Adapter in gpu_monitor.py.

Deckt ab: Engine-Erkennung, Host/Port-Auflösung aus dem Custom-Commands-
Feld, Basalt-Slot-Aggregation (eigene Feldnamen + Multi-Slot) und den
unveränderten llama.cpp-Parsing-Pfad.

Run with: .venv/bin/python tests/test_gpu_monitor_basalt.py
"""

import sys
from pathlib import Path

# Make repo-root modules importable when tests run from tests/ directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication  # noqa: E402

_app = QApplication.instance() or QApplication([])

from runtime.gpu_monitor import GPUMonitor  # noqa: E402


class FakeEdit:
    """Stand-in für das QTextEdit/QLineEdit, das der Monitor liest."""

    def __init__(self, text=""):
        self._text = text

    def toPlainText(self):
        return self._text

    def text(self):
        return self._text


class FakeCombo:
    def __init__(self, text=""):
        self._text = text

    def currentText(self):
        return self._text


class FakeWindow:
    """Minimaler Window-Ersatz für Engine-/Port-Erkennung."""

    def __init__(self, exe="", model="", custom=""):
        # Es gibt keine Exe-Combo mehr — detect_engine leitet die Engine
        # aus selected_executable (Name), selected_model und basalt_path ab.
        self.selected_executable = exe
        self.selected_model = model
        self.custom_cmd_edit = FakeEdit(custom)
        self.param_sliders = {}


class TestBasaltDetection(unittest.TestCase):
    def test_basalt_by_model_suffix(self):
        monitor = GPUMonitor()
        monitor._window = FakeWindow(model="/models/Qwen4.basalt")
        self.assertTrue(monitor._is_basalt())

    def test_basalt_by_exe(self):
        monitor = GPUMonitor()
        monitor._window = FakeWindow(exe="basalt")
        self.assertTrue(monitor._is_basalt())

    def test_llama_server_not_basalt(self):
        monitor = GPUMonitor()
        monitor._window = FakeWindow(exe="llama-server", model="/models/q.gguf")
        self.assertFalse(monitor._is_basalt())

    def test_no_window_is_not_basalt(self):
        monitor = GPUMonitor()
        self.assertFalse(monitor._is_basalt())


class TestBasaltHostPort(unittest.TestCase):
    def test_port_space_form(self):
        monitor = GPUMonitor()
        monitor._window = FakeWindow(custom="--port 9090 --kv int8")
        self.assertEqual(monitor._basalt_host_port(), ("localhost", "9090"))

    def test_port_equals_form(self):
        monitor = GPUMonitor()
        monitor._window = FakeWindow(custom="--port=9091")
        self.assertEqual(monitor._basalt_host_port(), ("localhost", "9091"))

    def test_default_without_custom_commands(self):
        monitor = GPUMonitor()
        monitor._window = FakeWindow(custom="")
        self.assertEqual(monitor._basalt_host_port(), ("localhost", "8080"))

    def test_non_numeric_port_falls_back(self):
        monitor = GPUMonitor()
        monitor._window = FakeWindow(custom="--port abc")
        self.assertEqual(monitor._basalt_host_port()[1], "8080")

    def test_wildcard_host_becomes_localhost(self):
        monitor = GPUMonitor()
        monitor._window = FakeWindow(custom="--host 0.0.0.0 --port 9090")
        self.assertEqual(monitor._basalt_host_port(), ("localhost", "9090"))

    def test_url_uses_custom_port(self):
        monitor = GPUMonitor()
        monitor._window = FakeWindow(exe="basalt", custom="--port 9090")
        self.assertEqual(monitor._get_slots_url(), "http://localhost:9090/slots")

    def test_llama_url_default_without_window(self):
        monitor = GPUMonitor()
        self.assertEqual(monitor._get_slots_url(), "http://localhost:8080/slots")


# Realistischer Basalt-/slots-Payload (Basalt 0.7.0): Concurrency-Slots,
# Requests verteilt über beliebige Slots; ctx_used = belegte Kontextbreite.
BASALT_SLOTS = [
    {"id": 0, "n_ctx": 264100, "is_processing": False, "state": "idle",
     "prompt_tokens": 0, "generated": 0, "ctx_used": 0},
    {"id": 1, "n_ctx": 264100, "is_processing": True, "state": "running",
     "prompt_tokens": 120, "generated": 45, "ctx_used": 62954},
    # Idle-Slot mit gehaltenem KV-Cache für den nächsten Turn
    # (service.py: held.get("ctx")). Zählt mit in die CX-Summe — der
    # gehaltene Cache ist die reale Belegung, die auch eine neu
    # gestartete GUI zwischen den Turns zeigen soll (sonst steht CX auf 0).
    {"id": 2, "n_ctx": 264100, "is_processing": False, "state": "idle",
     "prompt_tokens": 0, "generated": 0, "ctx_used": 72433},
]


class TestBasaltSlotsParsing(unittest.TestCase):
    def setUp(self):
        self.monitor = GPUMonitor()

    def test_counts_all_slots_incl_idle_held_cache(self):
        # Aktiver Slot (62954) + Idle-Slot mit gehaltenem Cache (72433):
        # beide zählen — die Summe ist 135387, nicht nur 62954.
        result = self.monitor._parse_basalt_slots(BASALT_SLOTS)
        self.assertEqual(result["used_tokens"], 62954 + 72433)
        self.assertEqual(result["ctx"], 264100)
        self.assertEqual(result["prompt_tokens"], 120)
        self.assertEqual(result["decoded_tokens"], 45)

    def test_all_idle_still_counts_held_cache(self):
        # Kein Slot aktiv, aber gehaltenen Caches vorhanden: CX zeigt die
        # Belegung weiter (nicht 0) — der Fall „GUI neu gestartet, idle".
        idle = [dict(slot, is_processing=False) for slot in BASALT_SLOTS]
        result = self.monitor._parse_basalt_slots(idle)
        self.assertEqual(result["used_tokens"], 62954 + 72433)
        self.assertFalse(result["any_processing"])

    def test_processing_detected_on_any_slot(self):
        result = self.monitor._parse_basalt_slots(BASALT_SLOTS)
        self.assertTrue(result["any_processing"])
        self.assertTrue(result["is_processing"])

    def test_idle_when_no_slot_processing(self):
        idle = [dict(slot, is_processing=False) for slot in BASALT_SLOTS]
        result = self.monitor._parse_basalt_slots(idle)
        self.assertFalse(result["any_processing"])

    def test_fallback_without_ctx_used(self):
        # Aktiver Slot ohne ctx_used-Feld: prompt+generated als Ersatz.
        slots = [{"n_ctx": 4096, "is_processing": True,
                  "prompt_tokens": 10, "generated": 5}]
        result = self.monitor._parse_basalt_slots(slots)
        self.assertEqual(result["used_tokens"], 15)
        self.assertEqual(result["ctx"], 4096)

    def test_idle_without_ctx_used_falls_back_to_prompt_generated(self):
        # Fällt ctx_used aus, zählt der Fallback prompt+generated — auch
        # bei Idle-Slots (in echten Payloads sind die bei idle 0).
        slots = [{"n_ctx": 4096, "is_processing": False,
                  "prompt_tokens": 10, "generated": 5}]
        result = self.monitor._parse_basalt_slots(slots)
        self.assertEqual(result["used_tokens"], 15)

    def test_omits_llama_only_fields(self):
        result = self.monitor._parse_basalt_slots(BASALT_SLOTS)
        self.assertNotIn("kv_bpv", result)
        self.assertNotIn("shed_offer", result)
        self.assertNotIn("speculative", result)
        self.assertNotIn("spec_type", result)


LLAMA_SLOTS = [
    {"id": 0, "n_ctx": 4096, "is_processing": True, "n_prompt_tokens": 100,
     "next_token": [{"n_decoded": 25}], "kv_bpv": 16.0,
     "cotenancy": {"shed_offer": 3}, "speculative": True,
     "params": {"speculative.types": "none,draft"}},
]


class TestLlamaSlotsParsing(unittest.TestCase):
    """Regression: der llama.cpp-Pfad muss unverändert bleiben."""

    def test_existing_behavior(self):
        result = GPUMonitor()._parse_llama_slots(LLAMA_SLOTS)
        self.assertEqual(result["used_tokens"], 125)
        self.assertEqual(result["ctx"], 4096)
        self.assertEqual(result["kv_bpv"], 16.0)
        self.assertEqual(result["shed_offer"], 3)
        self.assertEqual(result["spec_type"], "draft")
        self.assertTrue(result["any_processing"])


class TestSchemaSniffing(unittest.TestCase):
    """Der Parsing-Zweig hängt am Payload (ctx_used-Marker), nicht am
    UI-Zustand — der Monitor soll auch einen extern gestarteten
    Basalt-Server korrekt auswerten, wenn im GUI kein Basalt-Modell
    gewählt ist."""

    def test_marker_detection(self):
        self.assertTrue(GPUMonitor._looks_like_basalt_slots(BASALT_SLOTS))
        self.assertFalse(GPUMonitor._looks_like_basalt_slots(LLAMA_SLOTS))

    def _query_with_payload(self, payload, window=None):
        from unittest.mock import patch, Mock
        from runtime import gpu_monitor as gm
        fake = Mock()
        fake.returncode = 0
        fake.stdout = json.dumps(payload)
        monitor = gm.GPUMonitor()
        monitor._window = window
        with patch.object(gm.subprocess, "run", return_value=fake):
            result = monitor._query_slots()
        if result is None:
            raise AssertionError("_query_slots returned None")
        return result

    def test_basalt_payload_even_without_basalt_ui_state(self):
        # GUI sagt llama.cpp (exe llama-server, gguf-Modell) — der Payload
        # entscheidet: Basalt-Felder werden ausgewertet.
        win = FakeWindow(exe="llama-server", model="/models/q.gguf")
        result = self._query_with_payload(BASALT_SLOTS, window=win)
        self.assertEqual(result["used_tokens"], 62954 + 72433)
        self.assertNotIn("kv_bpv", result)

    def test_llama_payload_without_window(self):
        result = self._query_with_payload(LLAMA_SLOTS)
        self.assertEqual(result["used_tokens"], 125)
        self.assertIn("kv_bpv", result)


class FakeStatsLabel:
    """Stand-in für das stats_label — sammelt nur den setText-Text."""

    def __init__(self):
        self._text = ""

    def setText(self, s):
        self._text = s

    def setToolTip(self, s):
        pass

    def text(self):
        return self._text


class TestStickyCtxDisplay(unittest.TestCase):
    """CX-Suffix darf bei transientem /slots-Ausfall nicht verschwinden.

    Der GPUMonitor laedt pro Zyklus (2 s) /slots per curl; schlaegt der
    Poll fehl (Timeout, Server startet/neu laedt — Basalt liefert waehrend
    des Modell-Loads eine LEERE Liste), kommt das Payload ohne "slots"-
    Key. update_gpu_display soll dann das letzte bekannte Payload
    weiterverwenden, statt das CX-Suffix aus der Zeile werfen.
    """

    def _make_window(self):
        from runtime.monitoring_mixin import MonitoringMixin

        class Win(MonitoringMixin):
            def __init__(self):
                self.stats_label = FakeStatsLabel()
                self._model_info = None

            def _get_vram_estimate_gb(self):
                return 0.0  # VRAM-Optional-Weg stays out of the test

            def update_status_from_slots(self, slots):
                pass  # Status-Label fuer diesen Test nicht interessant

        return Win()

    def test_ctx_shown_and_persists_across_slots_less_cycle(self):
        w = self._make_window()
        w.update_gpu_display({
            "total_mb": 16384, "used_mb": 8192, "gpu_usage": 40,
            "temp": 50, "power_draw": 100.0,
            "slots": {"ctx": 262144, "used_tokens": 1000,
                      "any_processing": False, "is_processing": False},
        })
        self.assertIn("CX: 1,000/262,144", w.stats_label.text())
        # Naechster Zyklus: /slots-Poll schlaegt fehl (kein "slots"-Key)
        w.update_gpu_display({
            "total_mb": 16384, "used_mb": 8192, "gpu_usage": 41,
            "temp": 51, "power_draw": 101.0,
        })
        self.assertIn("CX: 1,000/262,144", w.stats_label.text(),
                      "CX darf bei transientem Ausfall nicht verschwinden")
        # Frischer Payload ueberschreibt den Sticky-Wert
        w.update_gpu_display({
            "total_mb": 16384, "used_mb": 8192, "gpu_usage": 42,
            "temp": 52, "power_draw": 102.0,
            "slots": {"ctx": 262144, "used_tokens": 2000,
                      "any_processing": True, "is_processing": True},
        })
        self.assertIn("CX: 2,000/262,144", w.stats_label.text())

    def test_no_cx_before_first_slots_and_after_engine_reset(self):
        w = self._make_window()
        # Noch nie ein erfolgreicher Poll + slots-loser Zyklus -> kein CX
        w.update_gpu_display({"total_mb": 16384, "used_mb": 8192,
                              "gpu_usage": 30, "temp": 45, "power_draw": 90.0})
        self.assertNotIn("CX:", w.stats_label.text())
        # Erst Daten, dann Engine-Reset (apply_engine_mode setzt
        # _last_slots zurueck) -> CX verschwindet bis zum naechsten
        # erfolgreichen Poll (kein verwaistes CX der alten Engine).
        w.update_gpu_display({
            "total_mb": 16384, "used_mb": 8192, "gpu_usage": 40,
            "temp": 50, "power_draw": 100.0,
            "slots": {"ctx": 4096, "used_tokens": 10,
                      "any_processing": False, "is_processing": False},
        })
        self.assertIn("CX:", w.stats_label.text())
        w._last_slots = None
        w.update_gpu_display({"total_mb": 16384, "used_mb": 8192,
                              "gpu_usage": 40, "temp": 50, "power_draw": 100.0})
        self.assertNotIn("CX:", w.stats_label.text())

    def test_basalt_empty_list_during_model_load_keeps_last_cx(self):
        # Basalt liefert waehrend des Modell-Loads [] — _query_slots
        # mappt das auf None, der Emit traegt dann kein "slots"-Key.
        w = self._make_window()
        w.update_gpu_display({
            "total_mb": 24576, "used_mb": 20000, "gpu_usage": 80,
            "temp": 60, "power_draw": 300.0,
            "slots": {"ctx": 1048576, "used_tokens": 62954,
                      "any_processing": True, "is_processing": True},
        })
        # Zyklus mit leerer /slots-Antwort (Modell-Load)
        w.update_gpu_display({"total_mb": 24576, "used_mb": 20000,
                              "gpu_usage": 80, "temp": 60, "power_draw": 300.0})
        self.assertIn("CX: 62,954/1,048,576", w.stats_label.text())


if __name__ == "__main__":
    unittest.main(verbosity=2)