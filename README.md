# llauncher – GUI for llama.cpp & Basalt

A mixer-style launcher for controlling llama.cpp and Basalt inference engines with presets, benchmarking, GPU monitoring, and multi-fork management.
![Llaunchy](llauncher.png)

## Features

◆ **Hugging Face Model Download**
Download GGUF and Basalt (.basalt) models directly from Hugging Face Hub:
- Use full URL or author/reponame syntax for interactive selection
- Browse and search model repositories
- Progress bar with percentage display
- Cancel mid-download (keeping partial file for resuming later)
- Overwrite confirmation for existing local files
- Target directory preview before download starts
- `.basalt` packs download flat into the Basalt model directory
  (`basalt_model_directory` in `config.json`; asked on first use)
- On success, a confirmation dialog shows duration, average speed, and
  size (single and batch); the download dialog closes afterwards (or
  after the GGUF radar scan result, if a scan was started)
- The post-download security scan covers `.basalt` packs too
  (`basalt_scan.py`): structural integrity (truncation, EOF overlay,
  zero-padding between sections), quick SHA-256 verification of the
  text/meta sections, and chat-template AST analysis — same verdict
  dialog as GGUFs, plus an on-demand full hash verification of all
  sections ("Volle Integritätsprüfung" in the verdict dialog)
- Existing model files can be re-scanned on demand: the "Modelle scannen"
  button opens a multi-select file dialog (.gguf/.basalt) and runs the same
  scan pipeline (magic dispatch) behind a cancellable progress dialog
- The scan report ends with the pack's provenance: every recorded
  source file (path, size, fingerprint) and the checkpoint config
  sha256 — for reference only. The original shards are not kept
  locally and Basalt does not publish its source fingerprints online,
  so there is nothing to verify them against.

Runtime red-teaming is deliberately NOT integrated: a running server
can be probed externally with promptfoo, e.g. `npx promptfoo redteam`
against `http://localhost:8080`. The static file scan catches template
injection deterministically before the weights reach the engine —
red-team frameworks test the wrong layer (loaded model behavior, not
file contents).

◆ **Fork Manager**
Clone, build, and switch between different llama.cpp forks without leaving the GUI:
- Enter a repo URL, pick a target directory, and start the clone
- Optionally build the fork after cloning (make/cmake)
- Switch the main app to use the new fork's binary
- Manage multiple forks side by side

◆ **Parameter Control** like on a mixing console
Each parameter has a slider (integer) or float slider with edit field:
- `-c` Context Size (dynamic maximum from GGUF metadata)
- `-n` Max Tokens
- `-t` CPU Threads
- `-b` Batch Size
- `-ngl` GPU Layers with "all" checkbox
- `--temp`, `--top-p`, `--repeat-penalty` (float sliders)
- `--cache-type-k` / `--cache-type-v` (combo boxes, dynamically parsed from `--help`)
- `--flash-attn` (combo: on/off)
- `--host` (text input)

◆ **Save & Load Presets**
Save current configuration via dialog, restore via dialog.
Saved to: `~/.llauncher/presets.json`

◆ **Benchmarking**
Run test inference and save results:
- **Standard mode**: full benchmark run with TPS (tokens per second) calculation
- **Streaming mode**: live token output while benchmark runs, with cancel support
- Free-text field for quality rating (1-5 or custom text)
- Saved to: `~/.llauncher/benchmarks.json`
- Automatic chat template application per model family (Gemma, Qwen, Llama, Mistral, Nemotron, Hermes, Phi) to prevent generation collapse

◆ **Model Selection + Path Configuration**
- llama.cpp directory (browse dialog; the active engine is detected
  automatically, there is no executable picker)
- Dropdown with all `.gguf` files from model directory
- The current engine is shown read-only with version and build time
  (`name · version · built <date>`, from `<exe> --version` + file mtime;
  full `--version` output as tooltip). Engine switching follows model
  selection, config, process adoption and the Fork/Basalt managers
  (`.basalt` model or `basalt` executable/`basalt_path` => Basalt,
  else llama-server)
- mmproj path for vision models (saved with presets)
- GGUF metadata inspection: context length, tensor count, model info via HTTP API
- Paths saved in `~/.llauncher/config.json`

◆ **Custom Commands**
Free-text field for external/unmanaged CLI parameters not covered by the built-in sliders:
- Enter arguments in `key value` format (one per line) or `key=value` format
- Bare flags (no value) are also supported
- Lines starting with `#` are treated as comments and ignored
- Loaded automatically when "Load Process Args" detects non-managed parameters
- Saved and restored with presets, with backward-compatibility for old presets
- Auto-strips rich text formatting on paste
- Live-updates the debug command line preview

◆ **Basalt Engine Support**
A second inference engine next to llama.cpp (Basalt v0.7.0+):
- Automatic detection of `.basalt` model files (BASALTMF container, not GGUF) and of executables named `basalt`
- Basalt-mode parameter panel: native flag labels (`--max-context`, `--temperature`, ...), llama.cpp-only rows hidden, sampling sliders wired to Basalt flags (sent only on deviation from default)
- `basalt serve <model> --python <venv>` command building; install root derived from the model path or from the `basalt_path` config key
- Install/update dialog ("Basalt installieren/aktualisieren"): clones and builds Basalt into an empty target directory, or updates an existing git installation there (pull + build); Git URL and build command are stored in `~/.llauncher/basalt.json`; `<root>/models` is symlinked to the shared `.basalt` model directory (`basalt_model_directory`) so several installations share the model files
- Server log tailing (`~/.llauncher/server.log`) and adoption of externally started Basalt servers
- Basalt-aware `/slots` monitoring (multi-slot aggregation, held-context occupancy) and HTTP benchmarks with `reasoning_effort`
- Full llama.cpp ↔ Basalt parameter mapping and status: see `BASALT-PLAN.md`

◆ **Settings Dialog**
- Theme toggle (light / dark)
- Language selection (German / English)
- Model directory and llama.cpp path configuration
- Launch commands (see below)

◆ **Launch Commands (manual start)**
Two free-form shell commands, configured in the Settings dialog, stored in
`~/.llauncher/config.json` as `launch_cmd_start` / `launch_cmd_finish`:
- `launch_cmd_start` runs sequentially as the FIRST step of a manual start,
  before the model is loaded. If it exits non-zero, a warning is logged and
  the model will still be started (best effort).
- `launch_cmd_finish` runs once, after the model has loaded successfully.
- Both run sequentially (blocking), not in parallel/background — output is
  streamed to the debug console.
- Only on manual start via the Start button, not on crash auto-restart.
- A preset can opt out: the "Skip launch commands" checkbox in the Save
  Preset dialog stores `skip_launch_cmds` in `presets.json`; while such a
  preset is active, neither script runs (useful for VRAM-tight presets).

◆ **Internationalization (i18n)**
Full UI translation for German (`de`) and English (`en`).
Translation files in `locales/` (JSON-based, gettext-style).

◆ **Debug Output**
Full command line (1:1 as executed) and live output during runtime

◆ **Debug Output Rules (auto actions)**
Every server log line (own process and adopted servers alike) is checked
against a small rule list in `output_rules.py`; a match triggers the
mapped action. Current rule: an image-encoder warm-up out-of-device-memory
error — observed on the Basalt engine — automatically stops and restarts
the server. Add new rules there: pattern (regex, case-insensitive) plus
action name.

◆ **What's New Window**
On startup, llauncher shows the current news from `NEWS.md` (repo root):
- One file, one section per language (`## Deutsch` / `## English`); the
  section matching the app language is shown (fallback: first section)
- "Don't show again" checkbox persists the file's SHA-256 hash in
  `config.json` (`whatsnew_hash`); any content change re-shows the news
  for everyone, including users who dismissed it before
- Markdown markup is rendered: `**bold**`, `*italic*`, `` `code` ``,
  headings, lists, quotes, code blocks, and clickable links — both
  `[Label](url)` and bare URLs (see `core/markdown_render.py`);
  clicking a link opens it in the system default browser
- Just edit `NEWS.md` to announce new features — no code changes needed

◆ **GPU Monitoring (nvidia-smi)**
Live data in status area:
- GPU utilization (%)
- VRAM usage (MB)
- Temperature (°C)

◆ **Window State Persistence**
Window geometry, splitter positions, and UI state are saved across sessions.

◆ **KDE Plasma Look**
Dark theme with `#0078d7` accent color, adapts to system settings

◆ **Start/Stop Button**
- `Ready to go` (green)
- `Loading model...` (orange)
- `Loaded` (green)
- `Stopped` (red)
- `Failed` (red)

## Installation

Prerequisites:
```bash
pip install PyQt6 psutil PyMuPDF
```

For PDF benchmarking, PyMuPDF is required. Alternative: `pip install pdfplumber`.
A missing or broken PyMuPDF is installed automatically at first use
(`core/dependencies.py`).

Arch Linux: `pacman -S python-pyqt6 python-psutil`

## Starting

```bash
python3 llauncher.py
```

### macOS / Apple Silicon

Install the Python dependencies in a project-local environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./Start.command
```

`Start.command` also works by double-clicking it in Finder. A native
`llama-server` must already be installed (for example via Homebrew's
`llama.cpp` package). On a fresh configuration the launcher looks for it
on PATH when `~/llama.cpp` does not exist. Alternatively, select the
directory containing `llama-server` or a llama.cpp source/build directory
in Settings, then choose a directory containing your GGUF models.

macOS build defaults use Metal and the system compiler. Saved custom build
commands/environment variables are preserved; replace Linux CUDA/GCC
settings when importing an old configuration. Slot files are stored in
`~/.llauncher/slots`. NVIDIA GPU telemetry and automatic VRAM fitting are
unavailable on Apple GPUs; the launcher does not treat unified RAM as VRAM.
Closing the window stops a server started by this launcher; an independently
started server is left running.

Run the portable process tests with
`.venv/bin/python -m unittest tests.test_process_portability -v`.
With `llama-server` on PATH, `.venv/bin/python tests/test_smoke.py` also checks
GUI initialization and the native server invocation using temporary settings.
The smoke test is headless (offscreen) and platform-neutral; it is not a
full macOS verification — that would need a manual run with a small GGUF
model on a Mac.

## Basalt Engine

llauncher supports Basalt (v0.7.0+) as a second inference engine next to llama.cpp.
Full status and the llama.cpp ↔ Basalt parameter mapping: `BASALT-PLAN.md`.

### Setup and Detection

- Basalt models are `.basalt` files — a BASALTMF container with a JSON `meta`
  section (including the model's real trained context length), not GGUF. The
  model dropdown contains both `.gguf` and `.basalt` files.
- Expected installation layout (the root is derived from the model path):

```
<root>/bin/basalt            Engine launcher
<root>/models/NAME.basalt    Model files
<root>/.venv/bin/python3     Venv python (used for --python)
```

- Alternatively, set `basalt_path` in `~/.llauncher/config.json` (accepts the
  binary or the installation root). Fallback: `basalt` from PATH.
- Basalt presets store the installation root under `basalt_path` instead of
  `llama_cpp_path` (the GUI directory field switches to "Basalt directory"
  in Basalt mode; re-saving a preset migrates the key).
- Basalt mode activates automatically when the selected model ends in
  `.basalt`, or the active executable/`basalt_path` is a `basalt`
  installation — there is no manual engine selection.

### Installation / Update via GUI

The "Basalt installieren/aktualisieren" button opens the Basalt manager
dialog (`basalt_manager.py`):

- The chosen target directory becomes the install root (the layout
  `resolve_basalt` expects: `<root>/bin/basalt`, `<root>/serve/`,
  `<root>/.venv/`).
- Missing or empty target → Basalt is cloned from its git repo into that
  directory and built locally (cmake, editable build command).
- Existing git repo there → update only: `git pull` + rebuild (the build
  step is asked for separately, like the fork manager).
- Installation without a git repo (e.g. a release archive) → the dialog
  reports that a git-based update is not possible and leaves the
  directory untouched.
- The Git URL (default `https://github.com/jesdga95/basalt`) and the last
  build command are stored in `~/.llauncher/basalt.json`; the file is
  created on first use of the dialog if it does not exist yet. When the
  installation in the target directory reports Basalt >= 0.8.0, a stored
  build command still based on `requirements.txt` is migrated
  automatically to the uv-based default (the build itself creates
  `.venv` via `uv sync`).
- `.basalt` model files live in one shared directory per user (config key
  `basalt_model_directory`, asked on first use — the Hugging Face download
  dialog offers `.basalt` packs too). After cloning, `<root>/models`
  becomes a symlink to that directory, so several Basalt installations
  share the same model files instead of duplicating them. A real
  `models/` directory with content is never touched.
- After a successful build the installation can be adopted as the active
  Basalt directory (`basalt_path` in `config.json`): the GUI switches to
  Basalt mode (labels, Basalt-only rows, directory field) and the engine
  display shows the `basalt` binary with its version and build time.

### Command Shape

```
basalt serve <root>/models/NAME.basalt --python <root>/.venv/bin/python3 [server flags]
```

The model is a positional argument — never `-m`/`--model`.

### Parameter Panel in Basalt Mode

- Labels show Basalt's own flag names: Context Size → `--max-context`,
  Temperature → `--temperature`, Repeat Penalty → `--repetition-penalty`
  (`--top-p`, `--top-k`, `--min-p` share their names in both engines).
- llama.cpp-only rows are hidden: `-n`, `-t`, `-b`, `-ngl`, `--flash-attn`,
  `--slot-save-path`, `--cache-type-k/v`, `-np`.
- Sampling sliders are wired: values deviating from the default are sent as
  Basalt flags; sliders at their default send nothing, so Basalt's model-file
  defaults stay in effect.
- `-np` is deliberately NOT mapped to `--max-running`: llama.cpp divides `-c`
  by `-np`, while Basalt's `--max-context` is per conversation (slots come
  from a KV pool that grows with the conversation). Basalt concurrency is
  configured through the custom-commands field.
- The directory field switches to **Basalt directory** and shows the Basalt
  install root (from `basalt_path`, else derived from the model path; the
  binary lives at `<root>/bin/basalt`). Browse in Basalt mode selects the
  install root and stores it as `basalt_path`.
- A dedicated **KV Cache** combo (`--kv`) lists the KV formats the Basalt
  binary supports (parsed from its `--help`; fallback: `fp16`, `int8`,
  `nvfp4`, `q4_0`, `k8v4`, `k8v5`, `fp8`). The value is sent only when it
  deviates from the default `fp16`, so each pack's own KV defaults stay in
  effect. Presets carry it in `params`; loading a preset whose
  custom-commands field has `--kv`, or adopting a running server, routes
  the value into the combo.
- A **Max Running** slider (`--max-running`, range 1–64) sits at the
  position of the `-np` row. Default 64 means "as many concurrent runs as
  the model allows" and sends no flag; any other value is sent as
  `--max-running`. Basalt refuses a start that asks for more slots than
  the model's cap (the error names model and limit), so values above it
  are a deliberate choice. Presets carry it in `params`; adopting a
  running server or loading a legacy preset routes the value into the
  slider.

### Custom-Commands Convention

Basalt tuning flags go in the Custom-Commands field — server flags only
(see `BASALT-PLAN.md`):

```
--port 8080
--ple-io ram
--vision dynamic
--alias mymodel
```

Do not copy engine-child flags from the process line (`--serve`, `--grammar`,
`--gpu`, ...) — the server spawns and manages the engine itself and passes
grammar enforcement on by default. KV is a single combined flag in Basalt
(`--kv`), not per-tensor `--cache-type-k/v` — the Basalt-mode panel has a
dedicated KV combo for it. `--max-running` has a dedicated slider (see
above); a `--kv` or `--max-running` entry in this field only takes effect
while the matching widget sits at its default. Entries for
slider/combo-supplied flags (`--max-context`, sampling, `--kv`,
`--max-running`) are deduped in favor of the widget value.

### Monitoring, Logs, Benchmarks

- `/slots` polling is Basalt-aware: its own field schema (`prompt_tokens`,
  `generated`, `ctx_used`), aggregated over all concurrency slots; the CX
  display includes context held by idle slots. The parse branch is decided by
  payload schema, not UI state — an externally started Basalt server works
  without a `.basalt` model selected.
- Host/port for `/slots` resolves from the custom-commands field (`--port`,
  `--host`), default `localhost:8080`.
- Server output goes to `~/.llauncher/server.log` (file-based; survives GUI
  close). Externally started Basalt servers are detected via "Check Process"
  and adopted; "Load Process Args" routes their `--max-context` to the
  Context Size slider and sets `basalt_path`.
- Benchmarks use `/v1/chat/completions` with `reasoning_effort` (default
  `max` for Basalt models — Basalt's `/v1/completions` has no thinking
  support). Generation TPS comes from the server's `timings` block.

Verified on Linux; macOS behavior is untested (documented limitation in
`BASALT-PLAN.md`).

## File Structure

```
~/llama.cpp/          # llama.cpp build directory
~/models/             # GGUF models
~/.llauncher/         # Configuration and presets
├── config.json       # Paths and last settings
├── presets.json      # Saved presets
├── benchmarks.json   # Benchmark results
└── server.log        # Output of the last launched server; the child owns
                      # the fd, so it survives closing the GUI. The debug
                      # console tails it while the GUI is open; after a GUI
                      # restart it also replays + follows the log of an
                      # adopted still-running server — but only while a
                      # Basalt/llama-server process holds the file open.

./                      # Project directory
├── llauncher.py              # Main window / orchestrator (entry point, ~540 lines)
│
├── core/                     # Foundation: config, i18n, shared parameter vocabulary
│   ├── i18n.py               # I18nManager + gettext system
│   ├── i18n_util.py          # Language helpers (auto-detect, defaults)
│   ├── storage.py            # JSON I/O for config/presets/benchmarks
│   └── params.py             # Parameter definitions and types
│
├── engines/                  # llama.cpp and Basalt engine/model logic
│   ├── gguf_utils.py         # GGUF parsing, CPU detection, model info
│   ├── basalt_utils.py       # .basalt (BASALTMF) meta parsing, context length
│   ├── basalt_scan.py        # .basalt integrity scan (structure, SHA-256, template AST)
│   ├── command_builder.py    # CLI arg assembly (both engines) + param change signals
│   ├── help_parser.py        # Dynamic parameter extraction from llama-server --help
│   ├── vbr_calc.py           # VBR cache VRAM estimation helpers
│   ├── chat_templates.py     # Model-specific chat templates for benchmarks
│   ├── model_inspector.py    # GGUF metadata on model selection
│   └── model_info_fetcher.py # Running model info via HTTP API
│
├── ui/                       # Widgets, dialogs, window construction
│   ├── ui_builder.py         # Declarative UI construction
│   ├── ui_helpers.py         # Text append, formatting utilities
│   ├── ui_persistence.py     # Window geometry + splitter state
│   ├── float_slider_sync.py  # DirectClickSlider + Float/Integer Slider Creation
│   ├── status_manager.py     # Status label updates + error handling
│   ├── settings_dialog.py    # Theme, language, path settings
│   ├── preset_manager.py     # Preset dialogs (save/load/benchmark rating)
│   ├── hf_download_dialog.py # Hugging Face model download dialog
│   ├── gguf_scan_dialog.py   # Cancellable scan progress dialog (GGUF + .basalt)
│   ├── fork_manager.py       # Clone/build/switch llama.cpp forks
│   ├── basalt_manager.py     # Basalt install/update dialog (clone+build / pull+build)
│   ├── dialogs_mixin.py      # DialogsMixin: settings/fork/basalt/HF-download dialogs
│   ├── preset_config_mixin.py # PresetConfigMixin: save/load/apply presets + config
│   └── model_mixin.py        # ModelMixin: model scan, dropdown, mmproj validation
│
├── runtime/                  # Process lifecycle + hardware/output monitoring
│   ├── process_runner.py     # ProcessRunner + terminate_by_pid()
│   ├── process_inspector.py  # Runtime process arg introspection
│   ├── process_signals.py    # GPU monitor startup + free VRAM queries
│   ├── gpu_monitor.py        # GPUMonitor QThread with nvidia-smi polling
│   ├── output_rules.py       # Server-log rules mapped to automatic actions
│   ├── process_mixin.py      # ProcessMixin: start/stop, exe/dir handling, load process args
│   ├── monitoring_mixin.py   # MonitoringMixin: VRAM/GPU/slots + VBR calibration
│   └── serverlog_mixin.py    # ServerLogMixin: log tailer, output rules, auto-restart
│
├── benchmark/                # Benchmarking
│   ├── benchmark_manager.py  # Benchmark lifecycle orchestration
│   ├── http_benchmark_thread.py  # HTTP streaming benchmark QThread
│   ├── basalt_log.py             # Basalt done-line timing parser (server.log fallback)
│   └── benchmark_mixin.py        # BenchmarkMixin: benchmark flow + prompt/rating dialog
│
├── scripts/                  # Standalone one-off utilities
│   ├── measure_floor.py      # VBR lazy-mode pool floor measurement script
│   └── verify_estimate.py    # Quick VRAM estimate verification script
│
├── gguf_radar/               # GGUF radar scan package (rules, template AST, verdict)
├── locales/                  # Translation JSON files (de.json, en.json)
├── docs/                     # Reference docs (KV cache sizes, VBR architecture)
├── examples/                 # Example configs (fork entries)
├── Start.command             # macOS double-click launcher
├── tests/                    # 19 test modules (unittest + script-style, offscreen)
└── README.md
```

## Example Configuration

For fast inference on consumer hardware:
- Threads: 8 (matches physical cores)
- GPU Layers: as many as VRAM allows (usually 30-45)
- Context Size: 2048 (or higher for long contexts)
- Max Tokens: 512 (standard), -1 for unlimited

For vision models:
1. Select model (.gguf with ViT support)
2. Enter mmproj path (e.g., `~/models/vision/mmproj-model-f16.gguf`)
3. Start

## Technical Details

- **GUI Framework**: PyQt6
- **GPU Monitoring**: nvidia-smi (NVIDIA-only)
- **Process Management**: QThread with multi-signal shutdown (SIGINT→SIGTERM→SIGKILL)
- **Styling**: Qt Style Sheet (QSS)
- **Modularized**: ~18,000 lines across ~42 modules plus 19 test files; `llauncher.py` is a thin orchestrator (~540 lines) composing seven responsibility mixins (benchmark, process, monitoring, serverlog, dialogs, preset-config, model) via inheritance
- **Signal Handling**: Custom `object` type signals to avoid PyQt6 32-bit int truncation on large value emissions (progress sizes)
- **i18n**: JSON-based translation system with lazy loading and runtime language switching
- **Chat Templates**: Automatic template formatting per model family to prevent generation collapse during benchmarks
- **VBR VRAM Estimation**: Rough estimates for VBR (Variable Bit Rate) cache — uses a ~3.6 GB base overhead at startup (VBR allocates lazily), live token usage via `/slots` API when available, and cross-server detection. Estimates are approximate; VBR's actual memory behavior depends on llama.cpp internals that change between builds. For Nemotron with 1M context, startup estimates are ~22 GB instead of the theoretical max of 43+ GB.

## Extension Possibilities

- AMD GPU support (radeontop/virtuoso)
- Batch inference (multiple models in parallel)
- WebUI version with QtWebEngine
- More llama.cpp parameters (dynamically extracted from `--help`)
