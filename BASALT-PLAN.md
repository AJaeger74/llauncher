# Basalt Integration — Status & Plan
## llauncher / Basalt v0.7.0

**Author:** Hermes
**Date:** 2026-12-06 (original draft), updated 2026-12-08
**Status:** Implemented — branch `basalt-integration` (22 commits ahead of `main`), core complete and tested

---

## Executive Summary

Basalt v0.7.0 is a local inference engine with an OpenAI-compatible API
(`/v1/completions`, `/v1/chat/completions`) and its own CLI:

```
basalt serve <root>/models/NAME.basalt [--python <root>/.venv/bin/python3] [server args...]
```

The integration is **complete for the core workflow**: model selection,
command construction, start/stop, process adoption, benchmarking, GPU/slot
monitoring and preset support. Everything runs on branch `basalt-integration`;
`main` is untouched.

The original draft of 2026-12-06 (config-JSON templates, Prometheus metrics
module, six-week phase plan) was **superseded**: the implementation took a
leaner CLI-based route and shipped without those pieces. See "Deviations"
below.

---

## Actual Architecture

Basalt models are `.basalt` files (BASALTMF container with a JSON `meta`
section), not GGUF. The model is passed as a **positional argument** after
`basalt serve` — not via llama.cpp's `-m` flag. Verified against
`basalt --help` v0.7.0.

| Concern | Module |
|---------|--------|
| Engine detection, command building, root resolution | `command_builder.py` (`is_basalt_model`, `_basalt_root`, `resolve_basalt`) |
| `.basalt` meta parsing, real context length | `basalt_utils.py` (`read_basalt_meta`, `read_basalt_context_length`, `read_model_context_length`) |
| Process detection/args loading, Basalt root from model path | `process_runner.py` (`find_llama_processes`, `_find_basalt_root`, `read_and_apply_running_args`) |
| Context slider → `--max-context`, label via i18n | `command_builder.py` |
| Slot/CTX monitoring | `gpu_monitor.py` (`_looks_like_basalt_slots`, `_parse_basalt_slots`, `_basalt_host_port`) |
| Benchmarks (HTTP, streaming, reasoning_effort) | `http_benchmark_thread.py`, `benchmark_manager.py` |
| Server log tailing (file-based, survives GUI close, adopts external servers) | `process_runner.py` log tailer + `llauncher.py` |
| Preset preview for `.basalt` models | `preset_manager.py` (`show_preset_args`) |
| Model inspector metadata for `.basalt` packs | `model_inspector.py` |

### Key design decisions

- **Engine detection** (`is_basalt_model`): model path ends in `.basalt`, or
  the selected executable is named `basalt`.
- **Binary resolution** (`resolve_basalt`): `window.basalt_path` (config key
  `basalt_path`, accepts binary or install root) → `<root>/bin/basalt` derived
  from the model path → `basalt` on PATH → bare `basalt`. `--python` is only
  appended when `<root>/.venv/bin/python3` exists.
- **Context**: the Context Size slider maps to `--max-context` for Basalt
  models; its maximum comes from the real trained context length in the
  `.basalt` meta section (not a GGUF header). An older `--max-context` entry
  in the custom-commands field is deduped away — the slider value wins.
- **Slot monitoring**: Basalt 0.7.0 exposes `/slots` with a llama.cpp-like
  schema but different field names (`prompt_tokens`, `generated`, `ctx_used`).
  The parse branch is decided by **payload schema** (`_looks_like_basalt_slots`
  via the `ctx_used` marker), not UI state — so an externally started Basalt
  server is handled correctly even without a `.basalt` model selected in the
  GUI. CX aggregates over **all** slots (Basalt spreads requests over ~64
  concurrency slots; slot 0 is not necessarily the active one) and counts the
  KV cache held by idle slots (`ctx_used`), which is the real occupancy
  between turns. Host/port come from the custom-commands field (`--port`,
  `--host`), since the `--host` slider is llama.cpp-specific; wildcard bind
  addresses map to `localhost`.
- **Server log**: output is fed from `~/.llauncher/server.log` (the child
  owns the fd), not a GUI-owned pipe — the log survives closing the GUI, and
  after a GUI restart the tailer replays + follows the log of an adopted
  still-running server. GUI-close detach is intentional, not a crash.
- **Benchmarks**: HTTP `/v1/completions` with streaming; chat-format response
  parsing; exact server timings; `reasoning_effort` = `max` for Basalt models;
  TPS measured as real wall time in both standard and streaming mode.
- **Ready detection**: the Basalt ready line (`[server] ready http://...`)
  triggers the same load-signal path as llama.cpp's `listening on` /
  `all slots are idle`, including `launch_cmd_finish`.

---

## Delivered (checklist)

- [x] Basalt server integration: command construction, start, stop, adopt (f7aa013, 0ace797, 358f036)
- [x] Basalt process detection incl. engine-child vs. shell-wrapper discrimination (bcc152e)
- [x] Load Process Args for Basalt: sets `basalt_path`, does not touch `llama_cpp_path`
- [x] Real context length from `.basalt` meta → slider maxima (5304ea7)
- [x] Context slider → `--max-context` mapping + i18n label (0608dd2)
- [x] Benchmark fixes: chat-format parsing, exact server timings (373375d), `_metrics` from manager thread (4077666), TPS wall time (639f6df)
- [x] `reasoning_effort` detection for Basalt + regression test (eafa700)
- [x] GPU monitor `/slots` support: engine detection, field mapping, all-slot aggregation (d30dfb5), `_window` wiring (a897823), payload-schema branch (27de490), held-context occupancy in CX (49dbb37 → d781d22)
- [x] File-based server.log tailing, adopted-server log replay (6a68705, 23860d6), intentional detach marking (9d8ee6b)
- [x] Preset preview command for `.basalt` models (1edbd73)
- [x] Version fingerprint in debug output (91b2604)
- [x] Quote-aware custom-command parsing (7f42d5b)
- [x] Legacy `test_basalt_integration.py` removed; `basalt_integration_test.py` fixed (b07e230)

## Test Coverage (verified 2026-12-08, all green)

| Suite | Style | Result |
|-------|-------|--------|
| `test_basalt_command.py` | script | 11/11 |
| `test_basalt_context.py` | script | 23/23 |
| `test_basalt_process.py` | unittest | 5/5 |
| `test_gpu_monitor_basalt.py` | unittest | 22/22 |
| `test_basalt_reasoning_effort.py` | script | pass |
| `test_basalt_integration_complete.py` | script | pass |
| `test_server_log_tailer.py` | script | pass |
| `basalt_integration_test.py` | unittest | 53/53 |

Run: `.venv/bin/python -m unittest test_basalt_process test_gpu_monitor_basalt basalt_integration_test`
plus the script-style files directly (`.venv/bin/python test_basalt_command.py` etc.).

---

## Deviations from the Original Draft

The draft (2026-12-06) proposed a heavier integration that was **not** built:

| Draft proposal | Outcome |
|----------------|---------|
| Config-JSON templates per model family (Qwen/DeepSeek/Gemma/GLM) | Not implemented. Basalt is driven purely via CLI args; llauncher passes server flags through the custom-commands field. |
| `ProcessEngine` wrapper module | Not implemented as a separate wrapper; lifecycle lives in `process_runner.py`. |
| Health-check endpoints module | Not needed: Basalt 0.7.0 provides `/health`, `/props`, `/metrics`, `/v1/status`, `/slots` itself; llauncher consumes `/slots` only. (`/stats` does not exist.) |
| Prometheus metrics collection module | Not implemented. |
| Circuit breaker / error-handling framework | Exists only in the optional library path (`basalt_integration.py`), not wired into the GUI. |
| Six-week phase plan | Collapsed into a single integration branch shipped in two days. |

## Open Items / Next Steps

1. **README.md does not mention Basalt** — document engine selection, `.basalt`
   model handling, and the custom-commands convention (server flags only, no
   engine flags) there.
2. **`_calibrate_vbr` (llauncher.py) stays llama.cpp-only** — it reads
   `n_prompt_tokens`/`next_token`/`kv_bpv`. A Basalt variant needs its own
   concept; Basalt reports MTP draft statistics (`drafts_offered`/
   `drafts_accepted`) instead of `shed_offer`.
3. **Optional library path is unused by the GUI** — `basalt_integration.py`,
   `llauncher_integration.py`, `basalt_examples.py` (config management,
   circuit breaker, metrics) are imported by nothing in the running app
   (`llauncher_integration.py` has no importers). Decision needed: keep as an
   optional library or remove. `basalt_integration_test.py` (53/53) covers
   `basalt_integration.py` itself.
4. **Preset fix on the Andreas machine** — `~andreas/.llauncher/presets.json`
   is not writable by hermes; the Basalt preset's `custom_commands` must
   contain server flags (`--port`, `--kv`, `--ple-io`, `--vision dynamic`,
   `--alias <name>`), NOT engine flags (`--serve`, `--grammar`, `--gpu`).
   `--max-context` no longer belongs there (slider delivers it). Corrected
   version staged in `/home/hermes/.llauncher/presets.json`.
5. **macOS / Apple Silicon** — Basalt runs here on Linux only; Mac behavior
   is not verifiable on this host (documented limitation).
6. **Merge to `main`** — branch is green and self-contained; merge when the
   open documentation items are done.

---

## References

- Basalt analysis tree: `basalt-analysis/basalt-v0.7.0-linux-x64/`
- Live-verified endpoints (0.7.0): `/slots`, `/health`, `/props`, `/metrics`, `/v1/status`
- Branch: `basalt-integration` (22 commits ahead of `main` as of 2026-12-08)
- Local TODO with running notes: `TODO.md` (section "Basalt-Integration — Restpunkte")

---

## Document Control

| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 1.0 | 2026-12-06 | Hermes | Initial draft (speculative phase plan) |
| 2.0 | 2026-12-08 | Hermes | Rewritten to match implemented state; test results verified; open items from TODO.md consolidated |

---

*End of Basalt Integration Plan*