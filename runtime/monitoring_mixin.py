"""MonitoringMixin — VRAM-/GPU-/Slots-Monitoring und VBR-Kalibrierung."""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal, QEvent, QDate, QTime
from PyQt6.QtGui import QFont, QTextDocument, QIcon, QColor
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QFrame, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPushButton, QScrollArea, QPlainTextEdit, QSlider, QTextEdit, QVBoxLayout, QWidget,
    QTableWidget, QHeaderView, QSplitter,
)

from core.i18n import gettext, translatable, t

from engines.gguf_utils import estimate_vram, get_vbr_degradation_info, read_gpu_vram

class MonitoringMixin:
    """VRAM-/GPU-/Slots-Monitoring und VBR-Kalibrierung."""

    def _get_vram_estimate_gb(self) -> float:
        """Return estimated VRAM usage in GB based on current model + params.

        Uses estimate_vram_from_preset() (same as headless --estimatevram and
        _display_vram_estimate()) so nemotron_h_moe models get the /slots
        override for actual token usage, giving consistent results everywhere.
        """
        info = getattr(self, '_model_info', None)
        if not info or not info.get('file_size'):
            return 0.0

        params = self._read_vram_params(info)
        ngl = params["ngl"]
        if ngl == 0:
            return 0.0  # CPU mode

        try:
            from engines.gguf_utils import estimate_vram_from_preset

            vbr_cal = getattr(self, '_calibrated_v_bytes', None)
            preset_like = {
                "selected_model": self.selected_model or "",
                "mmproj_path": getattr(self, 'mmproj_line', None) and self.mmproj_line.text().strip() or "",
                "params": {
                    "-c": params["ctx_size"],
                    "-np": params["np_slots"],
                    "-ngl": ngl if ngl < 0 else int(ngl),
                    "--cache-type-k": params["cache_type_k"],
                    "--cache-type-v": params["cache_type_v"],
                    "--host": getattr(self, "param_sliders", {}).get("--host", {}).get("edit", None) and self.param_sliders["--host"]["edit"].text().strip() or "localhost",
                },
            }
            vram = estimate_vram_from_preset(preset_like, calibrated_v_bytes=vbr_cal)
            return vram["total_vram_mb"] / 1024
        except Exception:
            return 0.0

    def update_status_from_slots(self, slots: dict) -> None:
        """Live-Idle/Running-Status aus der /slots-API (GPUMonitor-Poll).

        Log-Marker allein sind nicht zuverlässig: "n_gen =" erscheint erst
        ab ~100 Token, "prompt processing, n_tokens" erst ab 3 s Prefill —
        kurze Requests liefern auf INFO-Level keinen Start-Marker, und der
        Status bliebe fälschlich auf Idle. /slots.is_processing ist
        build-unabhängig und deckt jeden Request ab.

        Greift nur, wenn der eigene Server geladen ist (_server_ready) und
        kein Benchmark läuft — sonst würden Start-/Stop-Status überschrieben.
        """
        if not getattr(self, '_server_ready', False):
            return
        if getattr(self, 'benchmark_running', False):
            return
        processing = bool(slots.get("any_processing", slots.get("is_processing", False)))
        if processing:
            self.status_label.setText(gettext("status_running"))
            self.status_label.setStyleSheet("color: green; font-weight: bold;")
            self._was_idle = False
        else:
            self.status_label.setText(gettext("status_idle"))
            self.status_label.setStyleSheet("color: green; font-weight: bold;")
            self._was_idle = True

    def update_gpu_display(self, data: dict) -> None:
        """Update the GPU stats label with current data + VRAM estimation."""
        # Live-Idle/Running aus /slots — auch ohne NVIDIA-Telemetrie relevant
        # (Slots-Updates können ohne total_mb eintreffen, z.B. macOS).
        slots_data = data.get("slots")
        if slots_data:
            self.update_status_from_slots(slots_data)
        if "total_mb" not in data:
            return  # Slot/API updates can arrive without NVIDIA telemetry.
        power_str = f"{data.get('power_draw', 0.0):.1f}W" if data.get("power_draw") else "--W"
        total_gb = data["total_mb"] / 1024
        used_gb = data["used_mb"] / 1024
        estimated_gb = self._get_vram_estimate_gb()

        if estimated_gb > 0:
            # Compare estimated against free VRAM (not total — overhead is included)
            free_gb = (data["total_mb"] - data["used_mb"]) / 1024
            if estimated_gb <= free_gb:
                status_html = '<span style="color: #66bb6a">✓</span>'
            elif estimated_gb <= total_gb:
                status_html = '<span style="color: #FF9800">⚠</span>'
            else:
                status_html = '<span style="color: #F44336">✗</span>'
            stats = (
                f"GPU: {data['gpu_usage']}% | VRAM: {estimated_gb:.1f}/{free_gb:.1f} GB {status_html} | "
                f"{used_gb:.1f}/{total_gb:.1f} GB | Temp: {data['temp']}°C | Power: {power_str}"
            )
            # Tooltip with estimation details
            self.stats_label.setToolTip(t(
                "tooltip_vram_estimate",
                estimated=estimated_gb, total=total_gb, free=free_gb
            ))
        else:
            stats = (
                f"GPU: {data['gpu_usage']}% | VRAM: {data['used_mb']}/{data['total_mb']}MB | "
                f"Temp: {data['temp']}°C | Power: {power_str}"
            )
            self.stats_label.setToolTip("")

        # Append live context usage from /slots API. Ein transienter
        # /slots-Ausfall (curl-Timeout, Server beschaeftigt — oder bei
        # Basalt die LEERE Liste, die der Server waehrend des Modell-
        # Loads liefert) soll das CX-Suffix nicht aus der Zeile
        # verschwinden lassen: das letzte erfolgreiche Payload merken
        # und fuer slots-lose Zyklen als Fallback verwenden.
        slots = data.get("slots")
        if slots:
            self._last_slots = slots
        else:
            slots = getattr(self, "_last_slots", None)
        if slots:
            used = slots.get("used_tokens", 0)
            ctx = slots.get("ctx", 0)
            pct = (used / ctx * 100) if ctx > 0 else 0
            shed_offer = slots.get("shed_offer", 0)
            spec_type = slots.get("spec_type", "")

            # Calculate live B/v from GPU usage
            ctx_parts = [f"CX: {used:,}/{ctx:,} ({pct:.0f}%)"]
            gpu_used_mb = data.get("used_mb", 0)
            info = getattr(self, '_model_info', None)
            if (shed_offer > 0 and used > 0 and gpu_used_mb > 0 and
                    info and info.get("tensor_bytes", 0) > 0):
                vbr = get_vbr_degradation_info(gpu_used_mb, shed_offer, used, info)
                if vbr["bv_avg"] > 0:
                    ctx_parts.append(f"B/v: {vbr['bv_avg']:.3f}")
                    if vbr["layers_degraded"] > 0 and vbr["closest_tier"]:
                        ctx_parts.append(f"({vbr['layers_degraded']:.0f} ≈ {vbr['closest_tier']})")

            if spec_type:
                ctx_parts.append(spec_type)
            ctx_suffix = " | ".join(ctx_parts)
            stats = f"{stats} | {ctx_suffix}"

        self.stats_label.setText(stats)

    def _calibrate_vbr(self):
        """Query /slots API + nvidia-smi for live VBR degradation status.

        Uses shed_offer to count F16 layers, nvidia-smi for actual GPU usage,
        and back-calculates the effective B/v of degraded layers.
        kv_bpv from /slots is the entry type (always F16=16.0), not current state.
        """
        import urllib.request
        import urllib.error

        host = "127.0.0.1"
        port = "8080"

        # Read host/port from UI if set
        from ui.ui_helpers import sanitize_host, host_port

        host_edit = self.param_sliders.get("--host", {}).get("edit")
        if host_edit and host_edit.text().strip():
            host = sanitize_host(host_edit.text().strip())
            port = host_port(host_edit.text().strip())

        url = f"http://{host}:{port}/slots"
        self.debug_text.append(t("msg_vbr_calibrating", url=url))

        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                slots = json.loads(resp.read())
        except (urllib.error.URLError, OSError, json.JSONDecodeError, TimeoutError) as e:
            self.debug_text.append(t("msg_vbr_cal_error", error=str(e)))
            return

        active_slot = None
        for slot in slots:
            # Check for any token activity: prompt, processed, or decoded
            n_prompt = slot.get("n_prompt_tokens", 0)
            n_processed = slot.get("n_prompt_tokens_processed", 0)
            n_decoded = slot.get("next_token", [{}])[0].get("n_decoded", 0)
            if n_prompt > 0 or n_processed > 0 or n_decoded > 0:
                active_slot = slot
                break
        if active_slot is None:
            self.debug_text.append(t("msg_vbr_no_slot"))
            return

        kv_bpv = active_slot.get("kv_bpv", 0)
        n_prompt = active_slot.get("n_prompt_tokens", 0)
        n_processed = active_slot.get("n_prompt_tokens_processed", 0)
        n_decoded_slot = active_slot.get("next_token", [{}])[0].get("n_decoded", 0)
        # Use processed tokens (what's actually in the cache) + decoded
        n_tokens = max(n_processed, n_prompt) + n_decoded_slot

        # shed_offer: bytes freed if all F16 layers degrade to turbo8
        cotenancy = active_slot.get("cotenancy", {})
        shed_offer = cotenancy.get("shed_offer", 0)

        # Get GPU usage from nvidia-smi
        gpu_used_mb = None
        gpu_total_mb = None
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                parts = [p.strip() for p in result.stdout.strip().split(",")]
                gpu_used_mb = int(parts[0])
                gpu_total_mb = int(parts[1])
        except Exception:
            pass

        # K-cache type (q8_0 = 8.5 bpv)
        cache_k = self.param_sliders.get("--cache-type-k", {}).get("combo")
        cache_v = self.param_sliders.get("--cache-type-v", {}).get("combo")
        k_type = cache_k.currentText() if cache_k else "f16"
        v_type = cache_v.currentText() if cache_v else "f16"

        # Model info for back-calculation
        info = getattr(self, '_model_info', None)
        block_count = info.get("block_count", 1) if info else 1
        key_head_count = info.get("key_head_count", 4) if info else 4
        kv_head_dim = info.get("kv_head_dim", 256) if info else 256

        # Debug output header
        self.debug_text.append("")
        self.debug_text.append("  ┃ " + gettext("debug_vbr_analysis_header").format(tokens=n_tokens))
        self.debug_text.append("  ┃ " + gettext("debug_vbr_kv_bpv").format(kv_bpv=kv_bpv))
        if gpu_used_mb is not None:
            self.debug_text.append("  ┃ " + gettext("debug_vbr_gpu_used").format(used=gpu_used_mb/1024, total=gpu_total_mb/1024))

        v_bytes_per_value = 0.0
        layers_degraded = 0
        closest_tier = ""

        if gpu_used_mb is not None and info and info.get("tensor_bytes", 0) > 0 and shed_offer > 0:
            # Use get_vbr_degradation_info for F16/degraded layer split
            vbr = get_vbr_degradation_info(gpu_used_mb, shed_offer, n_tokens, info)
            layers_f16 = vbr["layers_f16"]
            layers_degraded = vbr["layers_degraded"]
            bv_avg = vbr["bv_avg"]
            bv_degraded = vbr["bv_degraded"]
            closest_tier = vbr["closest_tier"]

            self.debug_text.append("  ┃ " + gettext("debug_vbr_f16_layers").format(layers=layers_f16, count=block_count))
            self.debug_text.append("  ┃ " + gettext("debug_vbr_degraded").format(degraded=layers_degraded, count=block_count))

            if bv_avg > 0:
                # Use 1.02 for MoE (more compact tensor packing), 1.05 for others
                alignment_factor = 1.02 if info.get("arch") == "nemotron_h_moe" else 1.05
                cache_mb = gpu_used_mb - info.get("tensor_bytes", 0) * alignment_factor / (1024 * 1024) - 1024
                cache_f16_gb = n_tokens * key_head_count * kv_head_dim * 2.0 * 2 * block_count / (1024**3)
                cache_actual_gb = cache_mb / 1024
                degradation_pct = (1 - cache_actual_gb / cache_f16_gb) * 100 if cache_f16_gb > 0 else 0

                self.debug_text.append("  ┃ " + gettext("debug_vbr_cache_actual").format(actual=cache_actual_gb, f16=cache_f16_gb))
                self.debug_text.append(f"  ┃ Degradation: {degradation_pct:.0%}")
                self.debug_text.append("  ┃ " + gettext("debug_vbr_avg_bv").format(bv=bv_avg))

                if bv_degraded > 0 and closest_tier:
                    self.debug_text.append("  ┃ " + gettext("debug_vbr_degraded_bv").format(bv=bv_degraded, tier=closest_tier))
                    v_bytes_per_value = bv_degraded
                else:
                    v_bytes_per_value = bv_avg

                # --- VBR Simulation using vbr_calc ---
                try:
                    from engines.vbr_calc import simulate_vbr, simulate_vbr_nemotron, effective_degradation
                    total_vram_bytes = gpu_total_mb * 1024 * 1024

                    # Use nemotron-specific wrapper for nemotron_h_moe models
                    if info.get("arch") == "nemotron_h_moe":
                        kv_sim, kv_budget, tiers = simulate_vbr_nemotron(
                            total_vram_bytes, info,
                            active_slot.get("n_ctx", 262144),
                            block_count, key_head_count, kv_head_dim,
                        )
                    else:
                        weights_bytes = info.get("tensor_bytes", 0)
                        kv_sim, kv_budget, tiers = simulate_vbr(
                            total_vram_bytes, weights_bytes,
                            active_slot.get("n_ctx", 262144),
                            block_count, key_head_count, kv_head_dim,
                        )

                    # Count tiers
                    tier_counts = {}
                    for tier in tiers:
                        tier_counts[tier.name] = tier_counts.get(tier.name, 0) + 1
                    tier_summary = ", ".join(f"{k}: {v}" for k, v in sorted(tier_counts.items()))

                    self.debug_text.append(f"  ┃ VBR Simulation:")
                    self.debug_text.append(f"  ┃   Budget: {kv_budget/1024**3:.2f} GB, Cache: {kv_sim/1024**3:.2f} GB")
                    self.debug_text.append("  ┃ " + gettext("debug_vbr_simulation_tiers").format(tiers=tier_summary))

                except ImportError:
                    pass
                except Exception as e:
                    self.debug_text.append("  ┃ " + gettext("debug_vbr_simulation_error").format(error=e))

            else:
                self.debug_text.append("  ┃ " + gettext("debug_vbr_no_cache_data"))
        else:
            # Fallback: use kv_bpv isolation
            k_bpv_map = {"f16": 16.0, "q8_0": 8.5, "q4_0": 6.625, "q5_0": 7.125, "q5_1": 7.625}
            k_bpv = k_bpv_map.get(k_type, 16.0)
            self.debug_text.append("  ┃ " + gettext("debug_vbr_f16_layers").format(layers=block_count, count=block_count))
            self.debug_text.append("  ┃ " + gettext("debug_vbr_degraded").format(degraded=0, count=block_count))
            v_bpv = (kv_bpv * 2) - k_bpv
            v_bytes_per_value = v_bpv / 8.0
            self.debug_text.append(f"  ┃ Fallback: V={v_bpv:.2f} bpv ({v_bytes_per_value:.4f} B/v)")

        # Store calibrated value for use in VRAM estimate
        self._calibrated_v_bytes = v_bytes_per_value

        # Re-run VRAM estimate with calibrated value
        if info:
            self._display_vram_estimate(info)

    def _read_vram_params(self, model_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Read current UI parameter values for VRAM estimation.

        For nemotron_h_moe models, uses actual token count from running server
        instead of slider maximum — cache scales with real tokens, not the
        configured context limit.

        For all other models, uses the slider maximum (original behavior).

        Args:
            model_info: Optional model info dict. If provided and arch is
                nemotron_h_moe, uses actual token count from /slots.

        Returns a dict with ctx_size, ngl, np_slots, cache_type_k, cache_type_v, mmproj_size.
        """
        params: Dict[str, Any] = {
            "ctx_size": 4096,
            "ngl": 0,
            "np_slots": 1,
            "cache_type_k": "f16",
            "cache_type_v": "f16",
            "mmproj_size": 0,
        }

        param_sliders = getattr(self, 'param_sliders', None)
        if not param_sliders:
            return params

        # ctx_size — start with slider value
        c_slider = param_sliders.get("-c", {})
        if c_slider:
            s = c_slider.get("slider")
            if s:
                params["ctx_size"] = s.value()

        # Override ctx_size with actual token count — ONLY for nemotron_h_moe
        if model_info and model_info.get("arch") == "nemotron_h_moe":
            slots_info = self._query_slots_tokens()
            if slots_info and slots_info.get("used_tokens", 0) > 0:
                params["ctx_size"] = slots_info["used_tokens"]

        # ngl
        ngl_slider = param_sliders.get("-ngl", {})
        if ngl_slider:
            s = ngl_slider.get("slider")
            if s:
                params["ngl"] = s.value()
            if hasattr(self, "ngl_all_checkbox") and self.ngl_all_checkbox.isChecked():
                params["ngl"] = -1

        # np_slots
        np_slider = param_sliders.get("-np", {})
        if np_slider:
            s = np_slider.get("slider")
            if s:
                params["np_slots"] = s.value()

        # cache types
        k_combo = param_sliders.get("--cache-type-k", {}).get("combo")
        params["cache_type_k"] = k_combo.currentText() if k_combo else "f16"
        v_combo = param_sliders.get("--cache-type-v", {}).get("combo")
        params["cache_type_v"] = v_combo.currentText() if v_combo else "f16"

        # mmproj
        mmproj = getattr(self, 'mmproj_line', None)
        if mmproj and mmproj.text().strip():
            try:
                p = Path(mmproj.text().strip())
                if p.exists():
                    params["mmproj_size"] = p.stat().st_size
            except Exception:
                pass

        return params

    def _query_slots_tokens(self) -> Optional[Dict[str, Any]]:
        """Query the llama.cpp /slots API for current token usage.

        Returns a dict with ``used_tokens`` (prompt + decoded) or ``None``
        if the server is not reachable.
        """
        try:
            host = "localhost"
            port = "8080"
            from ui.ui_helpers import sanitize_host, host_port
            host_edit = getattr(self, "param_sliders", {}).get("--host", {}).get("edit")
            if host_edit:
                h = host_edit.text().strip()
                if h:
                    host = sanitize_host(h)
                    port = host_port(h)

            result = subprocess.run(
                ["curl", "-s", "--max-time", "2", f"http://{host}:{port}/slots"],
                capture_output=True, text=True, timeout=4,
            )
            if result.returncode != 0 or not result.stdout.strip():
                return None
            slots = json.loads(result.stdout)
            if not slots or not isinstance(slots, list):
                return None
            slot = slots[0]
            prompt = slot.get("n_prompt_tokens", 0)
            decoded = slot.get("next_token", [{}])[0].get("n_decoded", 0)
            return {"used_tokens": prompt + decoded}
        except Exception:
            return None

    def _display_vram_estimate(self, info: dict):
        """Display VRAM estimation in debug output (on model selection).

        Uses estimate_vram_from_preset() (same as headless mode) to ensure
        consistent results. Builds a preset-like dict from the current UI state.
        """
        params = self._read_vram_params(info)
        ngl = params["ngl"]
        ctx_size = params["ctx_size"]
        np_slots = params["np_slots"]
        cache_type_k = params["cache_type_k"]
        cache_type_v = params["cache_type_v"]
        mmproj_size = params["mmproj_size"]

        # Build a preset-like dict from UI state
        preset_like = {
            "selected_model": self.selected_model or "",
            "mmproj_path": getattr(self, 'mmproj_line', None) and self.mmproj_line.text().strip() or "",
            "params": {
                "-c": ctx_size,
                "-np": np_slots,
                "-ngl": ngl if ngl < 0 else int(ngl),
                "--cache-type-k": cache_type_k,
                "--cache-type-v": cache_type_v,
            },
        }

        from engines.gguf_utils import estimate_vram_from_preset
        vbr_cal = getattr(self, '_calibrated_v_bytes', None)
        try:
            vram = estimate_vram_from_preset(preset_like, calibrated_v_bytes=vbr_cal)
        except ValueError:
            # Fallback to direct estimate_vram if preset approach fails
            vram = estimate_vram(
                model_info=info, ngl=ngl, ctx_size=ctx_size,
                np_slots=np_slots, cache_type_k=cache_type_k, cache_type_v=cache_type_v,
                mmproj_size=mmproj_size,
                vbr_calibrated_v_bytes=vbr_cal,
            )

        estimated_gb = vram["total_vram_mb"] / 1024
        model_gb = vram["model_vram_mb"] / 1024
        cache_gb = vram["cache_vram_mb"] / 1024
        mmproj_gb = vram.get("mmproj_vram_mb", 0) / 1024
        overhead_gb = vram.get("overhead_mb", 0) / 1024

        gpu = read_gpu_vram()

        total_gb_text = ""
        fit = ""
        if gpu:
            total_gb = gpu["total_mb"] / 1024
            free_gb = gpu["free_mb"] / 1024
            total_gb_text = t("debug_vram_gpu_info", total_gb=total_gb, free_gb=free_gb)
            if estimated_gb > 0:
                if estimated_gb <= gpu["free_mb"] / 1024:
                    fit = t('debug_vram_fit')
                elif estimated_gb <= total_gb:
                    fit = t('debug_vram_partial')
                else:
                    fit = t('debug_vram_nofit')

        self.debug_text.append("")
        self.debug_text.append(f"  ┃ {t('debug_vram_section')}{total_gb_text}")

        if ngl == 0:
            self.debug_text.append(f"  ┃ {t('debug_vram_cpu_only')}")
        elif estimated_gb > 0 and gpu:
            self.debug_text.append(f"  ┃ {t('debug_vram_model')} {model_gb:.2f} GB ({vram['model_vram_mb']:.0f} MB)")
            self.debug_text.append(f"  ┃ {t('debug_vram_cache')} {cache_gb:.2f} GB ({vram['cache_vram_mb']:.0f} MB)")
            if mmproj_gb > 0:
                self.debug_text.append(f"  ┃ mmproj             {mmproj_gb:.2f} GB ({vram['mmproj_vram_mb']:.0f} MB)")
            self.debug_text.append(f"  ┃ overhead           {overhead_gb:.2f} GB ({vram.get('overhead_mb', 0):.0f} MB)")
            self.debug_text.append(f"  ┃ {t('debug_vram_total')} {estimated_gb:.2f} GB ({vram['total_vram_mb']:.0f} MB)")
            self.debug_text.append(f"  ┃ {fit}")

            ngl_display = "all" if ngl < 0 else str(ngl)
            cache_display = f"{cache_type_k}/{cache_type_v}"
            note = t("debug_vram_ngl_note").format(
                ngl=ngl_display, ctx=ctx_size, slots=np_slots, cache=cache_display
            )
            self.debug_text.append(f"  ┃ {note}")
        else:
            self.debug_text.append(f"  ┃ {t('debug_vram_unavailable')}")

    def _get_free_gpu_memory(self) -> int:
        """Return free GPU memory in MB using nvidia-smi."""
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            free_mb = int(out.strip().splitlines()[0])
            return max(free_mb, 0)
        except Exception:
            # Fallback: assume a safe amount
            return 2048
