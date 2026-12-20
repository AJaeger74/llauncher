"""Platform-neutral headless smoke test for llauncher.

Verifies that the GUI constructs, arguments resolve, and the native
llama-server binary is found and starts (--version). Runs headless on
any platform via QT_QPA_PLATFORM=offscreen.

This is NOT a macOS proof: offscreen rendering cannot catch real
Cocoa/platform-plugin issues, and a full verification would need a
manual run with a small GGUF model on a Mac (see README).

Improvements over the former test_macos_smoke.py (review in CLAUDE.md):
- clear, actionable error when llama-server is missing from PATH
- realpath comparison on both sides (tolerates symlink resolution,
  e.g. Homebrew)
- ProcessRunner workdir = binary's directory; the old call passed
  window.llama_cpp_path, which points into the isolated temp home and
  does not exist there on Linux (only macOS self-heals that path) —
  the test now mirrors the self-heal on every platform
- the old '/dev/shm not in args' check is removed: it was platform-
  wrong by design (the slot-save-path default is /dev/shm on every
  platform and always appended); the macOS /dev/shm issue is tracked
  in TODO.md instead
- update_gpu_display gets realistic telemetry; the old {'slots': []}
  only hit the early return ("total_mb" missing) and proved nothing
- try/finally cleanup so failed assertions do not leave window and
  threads behind; timeout errors include the captured server output
"""

import sys
from pathlib import Path

# Make repo-root modules importable when tests run from tests/ directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import shutil
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    # The smoke test needs the native binary by design (README); fail
    # with a meaningful message instead of a cryptic assert later.
    llama_on_path = shutil.which('llama-server')
    if llama_on_path is None:
        raise SystemExit(
            'llama-server not found on PATH — this smoke test needs it. '
            'Install llama.cpp or put the binary on PATH.'
        )

    with tempfile.TemporaryDirectory(prefix='llauncher-smoke-') as tmp, \
            patch.object(Path, 'home', return_value=Path(tmp)):
        # storage.py uses Path.home() exclusively (verified), so this
        # isolates ~/.llauncher completely. The expanduser() calls in
        # ui_helpers.py only affect file-dialog start dirs — harmless.
        from PyQt6.QtWidgets import QApplication
        from core.i18n import I18nManager
        I18nManager.get_instance().load_language('de')
        from llauncher import llauncher
        from engines.command_builder import get_full_args
        from runtime.process_runner import ProcessRunner

        app = QApplication([])
        window = llauncher()
        try:
            window.show()
            app.processEvents()

            # The isolated temp home has no llama.cpp checkout. Mirror the
            # darwin self-heal (llauncher __init__) on every platform: point
            # the launcher at the llama-server found on PATH, like a real
            # user's setup. There is no exe combo anymore — the engine is
            # auto-detected (detect_engine: .basalt model / selected_executable
            # / basalt_path => basalt, else llama-server). Setting llama_cpp_path
            # plus apply_engine_mode() makes get_binary_path() resolve the
            # PATH binary via the llama_cpp_path search.
            window.llama_cpp_path = str(Path(llama_on_path).parent)
            window.selected_executable = llama_on_path
            window.apply_engine_mode()

            args = get_full_args(window)
            assert os.path.realpath(args[0]) == os.path.realpath(llama_on_path), \
                f'launcher resolved {args[0]!r}, PATH has {llama_on_path!r}'
            # NOTE: the old unconditional '/dev/shm not in args' check is
            # gone. --slot-save-path defaults to /dev/shm/llama-slots on
            # every platform (params.py) and is always appended, so the
            # check failed by design on Linux — and on macOS it flags a
            # real issue (no /dev/shm there) that belongs in a dedicated
            # test + TODO, not in this smoke test.
            print('GUI constructed; native server resolved:', args[0])

            # Regression: der sofort gestartete GPU-Monitor (ui_builder) muss
            # seinen Window verdrahtet bekommen — Engine-Erkennung
            # (Basalt- vs. llama.cpp-/slots-Parsing) und Host/Port-Auflösung
            # lesen den Window-Zustand darüber. Ohne _window parsen
            # Basalt-Payloads der llama.cpp-Zweig leer aus (CX: 0/...).
            monitor = getattr(window, 'gpu_monitor', None)
            assert monitor is not None, 'gpu_monitor not created during UI construction'
            assert monitor._window is window, \
                'gpu_monitor._window not wired at construction'

            output, codes = [], []
            # workdir = binary's directory: always exists, unlike
            # window.llama_cpp_path (points into the empty temp home)
            workdir = os.path.dirname(os.path.realpath(args[0]))
            runner = ProcessRunner([args[0], '--version'], workdir)
            runner.output_signal.connect(output.append)
            runner.finished_signal.connect(codes.append)
            runner.start()
            deadline = time.monotonic() + 15
            while runner.isRunning() and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(.02)
            assert runner.wait(5), \
                f'llama-server --version did not finish in time; output: {output!r}'
            app.processEvents()
            assert codes == [0], (codes, output)
            print('Native ProcessRunner OK:', output)

            # Realistic telemetry so the full display path runs (the old
            # {'slots': []} dict only hit the early return and proved
            # nothing). slots is a dict, not a list.
            window.update_gpu_display({
                'total_mb': 8192, 'used_mb': 1024, 'gpu_usage': 5,
                'temp': 42, 'power_draw': 30.0,
                'slots': {'used_tokens': 100, 'ctx': 2048},
            })
            app.processEvents()
            print('GUI smoke OK')
        finally:
            window.close()
            app.processEvents()

    return 0


if __name__ == '__main__':
    sys.exit(main())