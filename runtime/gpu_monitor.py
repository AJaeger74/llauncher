#!/usr/bin/env python3
"""
GPU-Monitoring für llauncher

Live-Daten von nvidia-smi via QThread + /slots-API des laufenden Servers.
"""

import subprocess
import json
from PyQt6.QtCore import QThread, pyqtSignal


class GPUMonitor(QThread):
    """Live-GPU-Monitoring via nvidia-smi + Server-/slots-API.

    Der /slots-Teil unterstützt zwei Engines:
      - llama.cpp: Schema wie gehabt (n_prompt_tokens, next_token[].n_decoded,
        kv_bpv, cotenancy.shed_offer, speculative.types, ...), Auswertung
        über den ersten Slot.
      - Basalt:    eigene Feldnamen (prompt_tokens, generated, ctx_used) und
        eine Slot-Aufteilung über die Concurrency — Requests laufen auf
        beliebigen der vielen Slots, daher Aggregation über ALLE Slots.
        Host/Port kommen aus dem Custom-Commands-Feld (--port/--host),
        nicht aus dem --host-Slider (der ist llama.cpp-spezifisch).
        llama.cpp-only Felder (kv_bpv, shed_offer, spec_type) fehlen bei
        Basalt; die GUI-Anzeige lässt sie über ihre Defaults weg.

    Welcher Zweig beim Parsing greift, entscheidet der PAYLOAD
    (ctx_used = Basalt-Marker), nicht der UI-Zustand: Der Monitor soll
    den laufenden Server abbilden — auch wenn er extern gestartet wurde
    und im GUI ein anderes (oder kein) Modell gewählt ist. Die
    UI-Erkennung (_is_basalt) bestimmt nur, woher Port/Host kommen.
    """

    gpu_update = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self._running = False
        self._window: object = None  # set at creation (ui_builder, process_signals, benchmark_manager): engine detection + host resolution
        self.slots_port = "8080"
        self.slots_url = "http://localhost:8080/slots"  # legacy fallback

    # ------------------------------------------------------------------
    # Engine-Erkennung und Endpoint-Auflösung
    # ------------------------------------------------------------------

    def _is_basalt(self) -> bool:
        """True, wenn das aktuell gewählte Modell/Executable zu Basalt gehört."""
        if self._window is None:
            return False
        try:
            from engines.command_builder import is_basalt_model
            return is_basalt_model(self._window)
        except Exception:
            return False

    def _basalt_host_port(self):
        """Host/Port des Basalt-Servers aus dem Custom-Commands-Feld lesen.

        Basalt-eigene Tuning-Flags (--port, --host) haben kein llauncher-UI-
        Äquivalent und stehen im Custom-Commands-Feld — der --host-Slider ist
        llama.cpp-spezifisch und würde bei Basalt ins Leere laufen. Defaults:
        localhost:8080. Wildcard-Bind-Adressen (0.0.0.0, ::) werden auf
        localhost gemappt — die sind keine Verbindungsziele.
        """
        host, port = "localhost", self.slots_port
        try:
            from engines.command_builder import _parse_custom_commands_text
            from ui.ui_helpers import sanitize_host

            edit = None
            if self._window is not None:
                edit = getattr(self._window, "custom_cmd_edit", None)
                if edit is None:
                    edit = (getattr(self._window, "param_sliders", None) or {}).get(
                        "_custom_commands", {}).get("edit")
            if edit is not None:
                tokens = _parse_custom_commands_text(edit.toPlainText())
                for i, tok in enumerate(tokens):
                    if tok == "--port" and i + 1 < len(tokens) and tokens[i + 1].isdigit():
                        port = tokens[i + 1]
                    elif tok.startswith("--port="):
                        value = tok.split("=", 1)[1]
                        if value.isdigit():
                            port = value
                    elif tok == "--host" and i + 1 < len(tokens):
                        host = tokens[i + 1]
                    elif tok.startswith("--host="):
                        host = tok.split("=", 1)[1]
            host = sanitize_host(host)
            if host in ("", "0.0.0.0", "::"):
                host = "localhost"
        except Exception:
            pass
        return host, port

    @staticmethod
    def _looks_like_basalt_slots(slots: list) -> bool:
        """Basalt-/slots-Erkennung über den Payload selbst.

        Basalt setzt ctx_used in JEDE Slot-Zeile (service.py; auch das
        Web-Dashboard liest s.ctx_used) — llama.cpp-/slots kennt dieses
        Feld nicht. Damit hängt das Parsing nicht am UI-Zustand: ein
        extern gestarteter Basalt-Server wird korrekt ausgewertet, auch
        wenn im GUI ein anderes (oder kein) Modell gewählt ist.
        """
        try:
            return any(isinstance(s, dict) and "ctx_used" in s for s in slots)
        except Exception:
            return False

    def _get_slots_url(self):
        """Slots-URL bauen: Basalt aus Custom-Commands, llama.cpp aus --host-Slider."""
        if self._is_basalt():
            host, port = self._basalt_host_port()
            return f"http://{host}:{port}/slots"

        from ui.ui_helpers import sanitize_host, host_port

        if hasattr(self, "_window") and self._window is not None:
            host_edit = getattr(self._window, "param_sliders", {}).get("--host", {}).get("edit")
            if host_edit:
                host_text = host_edit.text().strip()
                if host_text:
                    return f"http://{sanitize_host(host_text)}:{host_port(host_text, self.slots_port)}/slots"
        return f"http://localhost:{self.slots_port}/slots"

    # ------------------------------------------------------------------
    # /slots-Polling
    # ------------------------------------------------------------------

    def _query_slots(self):
        """Query /slots API for live context usage — always returns data if server is up."""
        try:
            url = self._get_slots_url()
            result = subprocess.run(
                ["curl", "-s", "--max-time", "3", url],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode != 0 or not result.stdout.strip():
                return None
            slots = json.loads(result.stdout)
            if not slots or not isinstance(slots, list):
                return None
            # Schema-Zweig nach dem Payload wählen, nicht nach UI-Zustand
            # (ctx_used-Marker): der Monitor soll den laufenden Server
            # abbilden, auch wenn er extern gestartet wurde.
            if self._looks_like_basalt_slots(slots):
                return self._parse_basalt_slots(slots)
            return self._parse_llama_slots(slots)
        except Exception:
            return None

    def _parse_llama_slots(self, slots: list) -> dict:
        """llama.cpp-/slots-Schema: Auswertung über den ersten Slot."""
        # Verarbeitungsstatus über ALLE Slots erheben (-np > 1): ein
        # einziger laufender Slot reicht für den Status "Running".
        any_processing = any(bool(s.get("is_processing", False)) for s in slots)
        # Use first slot (even if idle) — always show context info when server is up
        slot = slots[0]
        ctx = slot.get("n_ctx", 0)
        prompt = slot.get("n_prompt_tokens", 0)
        decoded = slot.get("next_token", [{}])[0].get("n_decoded", 0)
        kv_bpv = slot.get("kv_bpv", 0)
        spec = slot.get("speculative", False)
        is_processing = slot.get("is_processing", False)
        params = slot.get("params", {})
        spec_types_str = params.get("speculative.types", "")
        # Extract the active spec type (non-"none" type from comma-separated list)
        spec_type = ""
        if spec and spec_types_str:
            types = [t.strip() for t in spec_types_str.split(",")]
            active = [t for t in types if t != "none"]
            if active:
                spec_type = active[0]
        return {
            "ctx": ctx,
            "prompt_tokens": prompt,
            "decoded_tokens": decoded,
            "used_tokens": prompt + decoded,
            "kv_bpv": kv_bpv,
            "shed_offer": slot.get("cotenancy", {}).get("shed_offer", 0),
            "speculative": spec,
            "spec_type": spec_type,
            "is_processing": is_processing,
            "any_processing": any_processing,
        }

    def _parse_basalt_slots(self, slots: list) -> dict:
        """Basalt-/slots-Schema: Aggregation über ALLE Slots.

        Basalt verteilt Requests über viele Slots (Concurrency-Serving);
        Slot 0 ist nicht zwangsläufig der aktive. Feldnamen weichen von
        llama.cpp ab: prompt_tokens statt n_prompt_tokens, generated statt
        next_token[].n_decoded.

        Die CX-Summe zählt das ctx_used JEDEN Slots — des aktiven (laufender
        Request: prompt+generated) UND der Idle-Slots (der für den nächsten
        Turn gehaltene KV-Cache, service.py: held.get("ctx")). Der gehaltene
        Cache ist die reale Belegung: eine neu gestartete GUI soll auch
        zwischen den Turns die von Idle-Slots gehaltene Kontextbelegung
        zeigen, sonst steht CX auf 0. Idle-Slots tragen
        prompt_tokens/generated = 0; fehlt ctx_used (oder ist es kein
        Integer), zählt prompt+generated.

        Hinweis: summiert wird über alle Slots, der Nenner ist aber das
        n_ctx eines einzelnen Slots — halten mehrere Slots gleichzeitig
        große Caches, kann der Prozentsatz 100% überschreiten.
        """
        any_processing = any(bool(s.get("is_processing", False)) for s in slots)
        ctx = 0
        used = 0
        prompt = 0
        decoded = 0
        for slot in slots:
            if not ctx:
                ctx = slot.get("n_ctx", 0) or 0
            slot_prompt = slot.get("prompt_tokens", 0) or 0
            slot_generated = slot.get("generated", 0) or 0
            prompt += slot_prompt
            decoded += slot_generated
            ctx_used = slot.get("ctx_used")
            used += ctx_used if isinstance(ctx_used, int) else slot_prompt + slot_generated
        return {
            "ctx": ctx,
            "prompt_tokens": prompt,
            "decoded_tokens": decoded,
            "used_tokens": used,
            "is_processing": any_processing,
            "any_processing": any_processing,
        }

    def run(self):
        self._running = True
        while self._running:
            gpu_data = {}
            try:
                # Query power draw (in watts)
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,temperature.gpu,memory.total,memory.used,power.draw", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if result.returncode == 0:
                    values = [v.strip() for v in result.stdout.strip().split(",")]
                    # utilization/memory are ints; temperature.gpu may be a
                    # decimal (e.g. "54.95"), so parse it as float and round.
                    parsed_values = []
                    for i, v in enumerate(values[:5]):
                        try:
                            parsed_values.append(int(float(v)))
                        except ValueError:
                            parsed_values.append(0)
                    # Power draw is decimal string like "45.5W", parse just the number
                    try:
                        power_str = values[5].split()[0]  # Remove "W" suffix
                        power_draw = float(power_str)
                    except (IndexError, ValueError):
                        power_draw = 0.0

                    gpu_data = {
                        "gpu_usage": parsed_values[0],
                        "mem_usage": parsed_values[1],
                        "temp": parsed_values[2],
                        "total_mb": parsed_values[3],
                        "used_mb": parsed_values[4],
                        "power_draw": power_draw,
                    }
            except Exception:
                pass  # Nichts anzeigen wenn GPU nicht verfügbar

            slots = self._query_slots()
            if slots:
                gpu_data["slots"] = slots

            if gpu_data:
                self.gpu_update.emit(gpu_data)
            self.msleep(2000)

    def stop(self):
        """Thread sauber beenden."""
        self._running = False
        self.wait()


def update_gpu_display(label, data: dict):
    """Aktualisiert ein QLabel mit GPU-Statistiken."""
    if "gpu_usage" in data:
        power_str = f"{data.get('power_draw', 0.0):.1f}W" if data.get("power_draw") else "--W"
        stats = f"GPU: {data['gpu_usage']}% | VRAM: {data['used_mb']}/{data['total_mb']}MB | Temp: {data['temp']}°C | Power: {power_str}"
        label.setText(stats)