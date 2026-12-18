# Basalt Integration — Status & Plan
## llauncher / Basalt v0.7.0

**Author:** Hermes
**Date:** 2026-12-06 (original draft), updated 2026-12-09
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

## Parameter Mapping: llama.cpp <-> Basalt

Surveyed 2026-12-08 against `basalt serve --help` v0.7.0, `bin/basalt
--list-flags`, the Basalt docs (`docs/running.md`, `docs/configuration/`) and
the live server on :8080. Baseline: `params.py` (the managed llama.cpp
parameters).

### Decision: Basalt mode shows Basalt's own parameter names

Do not relabel llama.cpp controls for Basalt. In particular **-np and
--max-running are NOT equated** (name alike, semantics differ — see below);
mapping the -np slider onto --max-running would mislead. In Basalt mode the
UI should simply show Basalt's parameter designations (--max-running,
--temperature, ...) with Basalt's own names and semantics.

Current wiring: only -c -> --max-context (0608dd2). `command_builder.py`
returns early for Basalt before the llama.cpp param loop, so no other slider
reaches Basalt — everything else runs through the custom-commands field.

### -np vs. --max-running — why they stay separate

- llama.cpp: -c is the TOTAL context and is divided by -np (n_ctx_slot =
  n_ctx / n_parallel; buun fork, verbatim: "-np 2 + MTP -> n_ctx/4 per
  slot"). More slots = less context per slot.
- Basalt: --max-context is PER CONVERSATION. Every slot can reach the whole
  --max-context; slots come from a KV pool that grows with the conversation
  (vLLM-style, up to 64). Raising --max-running does not shrink per-slot
  context; it raises pool pressure (preemption/parking when the pool runs
  short).
- Ranges: llauncher slider -1..8 (default -1 = auto); Basalt 1..64 (default =
  the model's most). -1 has no Basalt equivalent (it would mean "omit the
  flag"). GLM and ERNIE refuse slot flags (run one slot).
- Overflow: Basalt queues in arrival order (FCFS), like llama.cpp when all
  slots are busy.
- --no-kv-pool: each of >=2 slots gets a fixed own KV for the whole
  --max-context (N times the KV cost) — closest to llama's per-slot model,
  but still full context per slot, not divided.

### Mapped pairs (wired as of 2026-12-08)

Basalt's sampling flags are server defaults for requests that leave them out
("over the model file's") — the same role llama.cpp server flags play, so
these mappings are semantically sound. Wiring lives in
`command_builder.py` (`BASELT_PARAM_LABELS`, `BASELT_SAMPLING_MAP`,
`update_engine_param_ui`):

| llauncher (llama.cpp) | Basalt | Note |
|----------------------|--------|------|
| -c | --max-context | wired (0608dd2); llama divides -c by -np, Basalt is per conversation |
| --temp | --temperature | wired; sent only on deviation from slider default |
| --top-p | --top-p | wired; same name in both engines |
| --top-k | --top-k | wired; same name in both engines |
| --min-p | --min-p | wired; same name in both engines |
| --repeat-penalty | --repetition-penalty | wired; sent only on deviation from slider default |
| --cache-type-k / --cache-type-v | --kv | COMBINED in Basalt; value sets differ (Basalt: fp16/int8/nvfp4/q4_0/k8v4/k8v5/fp8 per model; llama: f16/q8_0/q4_0/...) — llama rows hidden in Basalt mode; --kv gets its OWN Basalt-mode combo row (params.py `BASELT_PARAM_DEFINITIONS`, options parsed from the engine `--help`), deviation-only wiring (sent unless fp16); a custom-commands `--kv` entry passes through while the combo sits at default — the combo wins once it sends (dedupe) |
| --host / --port | --host / --port | both default 8080; Basalt custom-commands only (--host row stays visible) |
| -np | --max-running (EIGENE Zeile, kein Widget-Sharing) | -np-Zeile bleibt im Basalt-Modus versteckt; --max-running bekommt eine eigene Basalt-only-Slider-Zeile an der -np-Position (BASELT_PARAM_DEFINITIONS `insert_after: "-np"`): Range 1..64, Default 64 = "the model's most" — deviation-only (auf Default wird kein Flag gesendet; ein fest gesendeter Wert könnte das Modell-Cap überschreiten, und Basalt lehnt Starts mit zu vielen Slots ab — docs/architecture/batching.md). Custom-Commands-Eintrag läuft bei Slider-Default durch, sonst gewinnt der Slider (Dedupe); Reverse-Routing aus adoptierten Servern + Alt-Presets |

### No Basalt counterpart

- **-n (max tokens)**: Basalt decides per request (`max_tokens`; 0/-1 = rest
  of context). No server-default flag; the engine flag --max-new (default 16)
  is not used by the server.
- **-t (threads)**: none — GPU engine. --prefill-cpu-share is a
  Flash-Next-specific CPU share for prompt experts, not threads.
- **-b (batch)**: closest is engine flag --prefill CHUNK (prompt chunking);
  concurrent serving runs over --max-running.
- **-ngl (GPU layers)**: none. Placement via --gpu, --gpu-mode
  (peer/split/tensor/pool), --gpu-share, --expert-cache, --resident-experts,
  --vram-reserve-mib — a "which devices, how split" concept, not layer
  count. Loose relatives: --main-gpu/--split-mode/--tensor-split.
- **--flash-attn**: not among Basalt's flags (internal).
- **--slot-save-path**: none; loose relative conversation-cache-dir (parked
  conversations), different mechanism.
- **mmproj field (vision)**: Basalt takes vision from the pack itself:
  --vision off|dynamic|cpu|GPU#.

### Basalt flags with a llama.cpp twin that llauncher's UI does not manage

Candidates for the custom-commands field (or a future Basalt-mode UI):
--seed (<-> -s), --presence-penalty, --frequency-penalty (same names),
--alias (<-> -a), --api-key/--api-key-file (same names), --cors-origin
(<-> --cors-origins), --xtc-threshold/--xtc-probability (same names),
--typical (<-> --typical-p), --dynatemp-min/max/exponent (<->
--dynatemp-range/--dynatemp-exp, different shape), --tfs (<-> tfs_z
sampler). Counter-example: --mirostat — llama.cpp has it, Basalt refuses it
with a 400.

### Engine-flag level (`bin/basalt --list-flags`; server pass-through or --config)

--spec/--mtp-max-t/--mtp-window (speculative decoding; llama-fork pendant:
--spec-draft-n-max), --rope-scaling/--rope-freq-base/--yarn-* (Basalt uses
"llama.cpp's types and names" verbatim), --prompt-cache (checkpoints),
--control-vector*, --kv-pool/--no-pool, --greedy, --reproducible,
--stall-seconds.

---

## Delivered (checklist)

- [x] Basalt server integration: command construction, start, stop, adopt (f7aa013, 0ace797, 358f036)
- [x] Basalt process detection incl. engine-child vs. shell-wrapper discrimination (bcc152e)
- [x] Load Process Args for Basalt: sets `basalt_path`, does not touch `llama_cpp_path`
- [x] Basalt directory field + `basalt_path` preset key (2026-12-08): the directory field/header switches to "Basalt directory" in Basalt mode and shows the install root (`basalt_path`, else derived from the model path); Browse selects the Basalt root; Basalt presets save the root as `basalt_path` instead of `llama_cpp_path` (save dialog + `save_active_preset`, load via `apply_preset`)
- [x] Basalt KV combo (`--kv`) (2026-12-08): Basalt-only row (`BASELT_ONLY_PARAMS`), options parsed from the engine `--help` (fallback list), deviation-only send (default `fp16` sends nothing), custom-commands `--kv` passthrough/dedupe, preset `params` carry it, reverse routing from loaded presets and adopted servers
- [x] Basalt Max-Running slider (`--max-running`) (2026-12-08): own Basalt-only row at the -np position (`insert_after` anchor), range 1..64, default 64 = model's most, deviation-only send (Basalt refuses starts above the model cap), custom-field passthrough/dedupe, preset `params` carry it, reverse routing from adopted servers and legacy presets
- [x] Basalt install/update dialog (2026-12-09): `basalt_manager.py` — the chosen target directory becomes the install root; empty/missing → clone + local cmake build, existing git repo → pull + rebuild, installation without git → refused with a notice. Git URL + build command persisted in `~/.llauncher/basalt.json` (created on first dialog use). After a successful build the install can be adopted as `basalt_path`. Workers reused from `fork_manager.py`; no `QThread.terminate()` (cooperative cancel + keep-alive retire, per the open TODO item). Tests: `test_basalt_manager.py` (19/19)
- [x] Shared `.basalt` model directory + `models/` symlink (2026-12-09): config key `basalt_model_directory` (asked on first use, persisted); HF download dialog offers `.basalt` packs next to `.gguf` and downloads them flat into that directory (`get_basalt_model_directory()` shared helper); after clone/pull `<root>/models` becomes a symlink to the shared directory (ask on fresh install, silent skip on update; real `models/` with content never touched). Tests: `test_basalt_manager.py` (36/36)
- [x] Adoption switches the GUI to Basalt mode (2026-12-09): `find_executables()` lists the `basalt` binary from the Basalt root (basalt_path or derived from the model path) under "Detected executables" with the full path as itemData; `_switch_to_basalt()` writes `basalt_path` + `selected_executable` to `config.json`, re-scans the combo, selects `basalt` (signals blocked so `on_exe_changed` doesn't store a wrong path) and calls `update_engine_param_ui()` → panel switches to Basalt (labels, Basalt-only rows, header, directory field). The startup sequence applies the same mode switch, so a saved basalt selection persists across restarts. Tests: `test_basalt_manager.py` (44/44)
- [x] Real context length from `.basalt` meta → slider maxima (5304ea7)
- [x] Context slider → `--max-context` mapping + i18n label (0608dd2)
- [x] Benchmark fixes: chat-format parsing, exact server timings (373375d), `_metrics` from manager thread (4077666), TPS wall time (639f6df)
- [x] `reasoning_effort` detection for Basalt + regression test (eafa700)
- [x] GPU monitor `/slots` support: engine detection, field mapping, all-slot aggregation (d30dfb5), `_window` wiring (a897823), payload-schema branch (27de490), held-context occupancy in CX (49dbb37 → d781d22)
- [x] File-based server.log tailing, adopted-server log replay (6a68705, 23860d6), intentional detach marking (9d8ee6b)
- [x] Preset preview command for `.basalt` models (1edbd73)
- [x] Version fingerprint in debug output (91b2604)
- [x] Quote-aware custom-command parsing (7f42d5b)
- [x] Legacy `test_basalt_integration.py` removed; `basalt_integration_test.py` fixed (b07e230) — later removed together with the whole unused library path (see Open Item 3)

## Test Coverage (verified 2026-12-08, all green)

| Suite | Style | Result |
|-------|-------|--------|
| `test_basalt_command.py` | script | 17/17 |
| `test_basalt_context.py` | script | 23/23 |
| `test_basalt_process.py` | unittest | 5/5 |
| `test_gpu_monitor_basalt.py` | unittest | 22/22 |
| `test_basalt_reasoning_effort.py` | script | pass |
| `test_basalt_integration_complete.py` | script | pass |
| `test_basalt_panel_ui.py` | script (offscreen E2E, real Qt widgets) | 15/15 |
| `test_server_log_tailer.py` | script | pass |

Run: `.venv/bin/python -m unittest tests.test_basalt_process tests.test_gpu_monitor_basalt`
plus the script-style files directly (`.venv/bin/python tests/test_basalt_command.py` etc.).

---

## Deviations from the Original Draft

The draft (2026-12-06) proposed a heavier integration that was **not** built:

| Draft proposal | Outcome |
|----------------|---------|
| Config-JSON templates per model family (Qwen/DeepSeek/Gemma/GLM) | Not implemented. Basalt is driven purely via CLI args; llauncher passes server flags through the custom-commands field. |
| `ProcessEngine` wrapper module | Not implemented as a separate wrapper; lifecycle lives in `process_runner.py`. |
| Health-check endpoints module | Not needed: Basalt 0.7.0 provides `/health`, `/props`, `/metrics`, `/v1/status`, `/slots` itself; llauncher consumes `/slots` only. (`/stats` does not exist.) |
| Prometheus metrics collection module | Not implemented. |
| Circuit breaker / error-handling framework | Built only in the optional library path (`basalt_integration.py`), never wired into the GUI — the library path was removed on 2026-12-08 (see Open Item 3). |
| Six-week phase plan | Collapsed into a single integration branch shipped in two days. |

## Open Items / Next Steps

1. **README.md Basalt documentation** — DONE (2026-12-08): the README now
   carries a "Basalt Engine" section (setup/detection, command shape,
   parameter panel in Basalt mode, custom-commands convention,
   monitoring/logs/benchmarks).
2. **`_calibrate_vbr` (llauncher.py) stays llama.cpp-only** — it reads
   `n_prompt_tokens`/`next_token`/`kv_bpv`. A Basalt variant needs its own
   concept; Basalt reports MTP draft statistics (`drafts_offered`/
   `drafts_accepted`) instead of `shed_offer`.
3. **Optional library path removed** (2026-12-08) — `basalt_integration.py`,
   `llauncher_integration.py`, `basalt_examples.py`, their test
   (`basalt_integration_test.py`) and the matching docs
   (`BASALT-INTEGRATION-README.md`, `DEPLOYMENT-GUIDE.md`) were deleted:
   nothing in the running app imported them (the shipped integration is the
   CLI-based path in `command_builder.py`, `basalt_utils.py`,
   `process_runner.py`, `gpu_monitor.py`, `http_benchmark_thread.py`), and
   the docs made a dead module look supported. The remaining first-wave docs
   `INTEGRATION-PATTERNS.md`, `FINAL-SUMMARY.md`, `BASALT_INTEGRATION_FIXES.md`
   (same dead architecture) were deleted in the same pass. Everything stays
   recoverable from git history (commits 358f036/0ace797).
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
7. **Basalt-mode UI** — DONE (2026-12-08, branch `basalt-integration`):
   Basalt mode shows Basalt's own parameter designations instead of
   relabeled llama.cpp controls. Implemented as
   `command_builder.update_engine_param_ui()`:
   - Label switching for `-c`/`--max-context`, `--temp`/`--temperature`,
     `--repeat-penalty`/`--repetition-penalty` (`--top-p`/`--top-k`/`--min-p`
     keep their names in both engines).
   - llama.cpp-only rows (`-n`, `-t`, `-b`, `-ngl` incl. "all"-checkbox,
     `--flash-attn`, `--slot-save-path`, `--cache-type-k/v`, `-np`) are
     hidden in Basalt mode via `window.param_row_widgets` (ui_builder
     registers label+field per row); `-np` stays separate — it is NOT
     mapped onto `--max-running` (semantics differ, see mapping section).
   - Sampling sliders are wired: deviating values are sent as Basalt flags
     (`--temperature`, `--top-p`, `--top-k`, `--min-p`,
     `--repetition-penalty`); sliders at default send nothing so Basalt's
     model-file defaults stay in effect. Custom-field entries for
     slider-supplied flags are deduped (slider wins) — Basalt mode only.
   - Basalt-only row (`BASELT_ONLY_PARAMS`, hidden in llama.cpp mode): the
     KV combo `--kv`, built right after Context Size (`-c`) so it sits
     between Context Size and Temperature in Basalt mode. The row wraps
     its combo in a slider-style QWidget+QHBoxLayout wrapper (same style
     default margin as `_create_slider_row`) so the control's left edge
     aligns with the slider rows — a bare combo would sit 9px further left
     at the form column edge. Options are parsed from the Basalt binary's
     `--help`
     (`update_basalt_kv_options`; fallback list in
     `BASELT_PARAM_DEFINITIONS`). Send is deviation-only — the combo at
     default `fp16` sends nothing, so each pack's model-specific KV
     defaults stay in effect; a custom-commands `--kv` passes through at
     default and is deduped in favor of the combo once it sends. Preset
     `params` carry `--kv` (save dialog collects the Basalt rows in
     Basalt mode only); `apply_preset` reverse-routes a legacy custom
     `--kv` into the combo, and `read_and_apply_running_args` routes the
     live value of an adopted server into it.
   - Basalt-only row `--max-running` (slider, range 1..64) at the -np
     position (`insert_after: "-np"` anchors Basalt rows in the build
     order). Default 64 = "as many runs as the model allows" sends NO
     flag — Basalt's own default ("the model's most") applies; a fixed
     sent value could exceed the model cap, which Basalt refuses at
     start (docs/architecture/batching.md). Deviation-only send, custom
     field passthrough/dedupe like `--kv`, reverse-routed from adopted
     servers (`read_and_apply_running_args`) and legacy presets.
   - Triggered from every engine/model-change path: model selection, exe
     change, config load, running-args load, preset load (safety net in
     `storage.apply_preset`).
   - Tests: `test_basalt_command.py` (17/17, incl. label switching,
     visibility toggling, sampling send/defaults/dedupe) and
     `test_basalt_panel_ui.py` (offscreen E2E with real Qt widgets:
     15/15).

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
| 2.1 | 2026-12-08 | Hermes | Added parameter-mapping survey (llama.cpp <-> Basalt) and the decision: Basalt mode shows Basalt's own parameter names; -np and --max-running are not equated |
| 2.2 | 2026-12-08 | Hermes | Basalt-mode UI implemented (item 7 done); README documented; unused library path removed (item 3) |
| 2.3 | 2026-12-08 | Hermes | Basalt directory field + `basalt_path` preset key; Basalt KV combo (`--kv`, Basalt-only row, engine-help options, deviation-only send) |
| 2.4 | 2026-12-08 | Hermes | Basalt Max-Running slider (`--max-running`, own row at the -np position, default 64 = model's most, deviation-only send) |
| 2.5 | 2026-12-09 | Hermes | Basalt install/update dialog (`basalt_manager.py`, `~/.llauncher/basalt.json`, clone+build / pull+build, adopt-as-basalt_path) |
| 2.6 | 2026-12-09 | Hermes | Shared `.basalt` model directory (`basalt_model_directory`, asked on first use), HF download dialog `.basalt` support, `<root>/models` symlink on install |
| 2.7 | 2026-12-09 | Hermes | Adoption switches GUI to Basalt mode: `basalt` under "Detected executables", mode switch persisted across restarts |
| 2.8 | 2026-12-09 | Hermes | Fix: exe-combo signals were blocked for the whole app lifetime (`finally: pass` at startup) — manual executable switching was dead. Unblock after `find_executables()`, `on_exe_changed` resolves the binary via combo itemData (basalt root / build/bin), placeholder entry guarded, preset load blocks the combo |
| 2.9 | 2026-12-09 | Hermes | Download completion confirmation with stats (duration / avg speed / size) for single and batch downloads; dialog closes after the confirmation (or after a started GGUF scan) |
| 2.10 | 2026-12-09 | Hermes | `.basalt` security scan (`basalt_scan.py`): structural integrity (truncation, EOF overlay, slack), quick SHA-256 of text/meta sections, chat-template AST analysis via gguf_radar, provenance facts; post-download scan dispatch by magic; on-demand full hash verification in the verdict dialog. garak/promptfoo deliberately not integrated (documented as external recipe) |
| 2.11 | 2026-12-09 | Hermes | Scan report ends with the full source list (path/size/fingerprint) + checkpoint config sha256 (provenance display). Source-fingerprint comparison against local originals was built then removed: the original shards are not kept locally and Basalt does not publish its fingerprints online, so there is nothing to compare against |
| 2.12 | 2026-12-09 | Hermes | Manual rescan of existing model files: "Modelle scannen" button (multi-select .gguf/.basalt file dialog) runs the same scan pipeline (magic dispatch) behind a cancellable progress dialog + verdict dialog; scan worker cancelled in closeEvent |
| 2.13 | 2026-12-09 | Hermes | Benchmark prefill-TPS fix: Basalt's `prompt_ms` covers only newly read tokens (cached prefix excluded, `request_timings`: `prompt_n = prompt_tokens - cache_n`), so the prefill rate now uses `prompt_n` from the timings block instead of total `prompt_tokens` — a cache hit no longer inflates Preload TPS into the millions; the detail report shows the read/cached split. llama.cpp (no `prompt_n`) keeps the old total-based behavior |
| 2.14 | 2026-12-09 | Hermes | Benchmark cache busting: a unique nonce (`[[bmk-<ts>-<hex>]]`) is prepended to the benchmark prompt so every run is a cold prefill. An adopted (warm) server previously returned no timings block (fully cached prompt → engine reports no `prompt_ms` → `request_timings` returns None), leaving the Preload/Gen dialog sections empty; now the server always reports `prompt_ms`/`predicted_ms` and the breakdown shows in both benchmark modes |
| 2.15 | 2026-12-09 | Hermes | Benchmark fallback for a missing timings block: even with a cold prefill, Basalt's standard-mode HTTP response carries no `timings`, so `prompt_eval_time`/`eval_time` stayed None. `on_benchmark_finished` now parses Basalt's `[server] ... done  pp=<tok>/<cached>c <t>s <rate>t/s  tg=<tok> <rate>t/s` engine line from `~/.llauncher/server.log` (read directly — the line reaches debug_text only late via the log tailer). HTTP timings keep precedence; degrades to the old behavior if no done line is found |

---

*End of Basalt Integration Plan*