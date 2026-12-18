"""Run with .venv/bin/python -m unittest tests.test_process_portability."""

import sys
from pathlib import Path

# Make repo-root modules importable when tests run from tests/ directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import psutil
from runtime.process_runner import ProcessRunner, find_llama_processes, read_running_llama_args
from runtime.process_inspector import check_existing_process, get_running_server_command


class ProcessPortabilityTests(unittest.TestCase):
    def test_real_process_arguments_and_forced_termination(self):
        script = (
            'import signal,time; '
            'signal.signal(signal.SIGINT, signal.SIG_IGN); '
            'signal.signal(signal.SIGTERM, signal.SIG_IGN); '
            'print("ready", flush=True); time.sleep(60)'
        )
        child = subprocess.Popen(
            [sys.executable, '-c', script, '/model folder/model name.gguf'],
            stdout=subprocess.PIPE, text=True, start_new_session=True,
        )
        try:
            self.assertEqual(child.stdout.readline().strip(), 'ready')
            runner = ProcessRunner([], os.getcwd())
            runner._process = child
            self.assertEqual(runner.get_args_from_proc()[-1], '/model folder/model name.gguf')
            window = SimpleNamespace(runner=runner)
            with patch.object(runner, 'isRunning', return_value=True):
                self.assertEqual(shlex.split(get_running_server_command(window))[-1],
                                 '/model folder/model name.gguf')
            self.assertTrue(ProcessRunner.terminate_by_pid(child.pid, timeout_sec=0.15))
            self.assertEqual(child.wait(timeout=2), -signal.SIGKILL)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
            child.stdout.close()

    def test_denied_or_unconfirmed_stop_is_failure(self):
        process = Mock()
        process.send_signal.side_effect = psutil.AccessDenied(123)
        with patch('runtime.process_runner.psutil.Process', return_value=process):
            self.assertFalse(ProcessRunner.terminate_by_pid(123, 0.1))
        process.send_signal.side_effect = None
        process.is_running.return_value = True
        process.status.return_value = psutil.STATUS_RUNNING
        with patch('runtime.process_runner.psutil.Process', return_value=process):
            self.assertFalse(ProcessRunner.terminate_by_pid(123, 0.1))
        self.assertEqual(process.send_signal.call_args.args, (signal.SIGKILL,))

    def test_discovery_ignores_shell_arguments(self):
        processes = [SimpleNamespace(info={'pid': pid, 'name': name, 'cmdline': args})
                     for pid, name, args in (
                         (11, 'llama-server', ['/opt/homebrew/bin/llama-server', '-m', 'a b.gguf']),
                         (12, 'zsh', ['zsh', '-c', 'llama-server -m a.gguf']),
                     )]
        with patch('runtime.process_runner.psutil.process_iter', return_value=processes):
            self.assertEqual(find_llama_processes(), [11])
        process = Mock()
        process.cmdline.return_value = ['/opt/homebrew/bin/llama-server', '-m', 'a b.gguf', '-ngl', '-1']
        process.exe.return_value = '/opt/homebrew/bin/llama-server'
        with patch('runtime.process_runner.find_llama_processes', return_value=[11]), \
                patch('runtime.process_runner.psutil.Process', return_value=process):
            params, model, exe, engine_bin, found = read_running_llama_args()
        self.assertTrue(found)
        self.assertEqual(model, 'a b.gguf')
        self.assertEqual(exe, '/opt/homebrew/bin/llama-server')
        self.assertIsNone(engine_bin)
        self.assertEqual(params['-ngl'], '-1')

    def test_denied_process_enumeration_is_safe(self):
        with patch('runtime.process_runner.psutil.process_iter', side_effect=PermissionError('sysctl denied')):
            self.assertEqual(find_llama_processes(), [])

    def test_own_runner_is_not_adopted_as_external(self):
        window = SimpleNamespace(runner=Mock(), external_runner_pid=123, external_runner_args=['old'])
        window.runner.isRunning.return_value = True
        with patch('runtime.process_inspector.find_llama_processes') as discover:
            check_existing_process(window)
        discover.assert_not_called()
        self.assertIsNone(window.external_runner_pid)
        self.assertIsNone(window.external_runner_args)


class DetachSurvivesTests(unittest.TestCase):
    """Regression: closing the GUI must not break the child's stdout.

    The old ProcessRunner piped the child's stdout to the GUI; closing the
    window closed the pipe's read end (force_exit) and the server died on
    its next progress log with a BrokenPipeError — the process stayed alive
    but every request was aborted mid-stream (Basalt: "Stream connection
    lost ... session is gone"). stdout now goes to ~/.llauncher/server.log,
    an fd the child owns: it must keep logging after the detach. The test
    checks the file and the process, not Qt signal delivery, so it needs no
    event loop."""

    CHILD = (
        'import time\n'
        'for i in range(200):\n'
        '    print(f"line {i}", flush=True)\n'
        '    time.sleep(0.05)\n'
    )

    def test_detached_child_keeps_logging(self):
        pid = None
        popen = None
        with tempfile.TemporaryDirectory(prefix='llauncher-detach-') as tmp:
            with patch.object(Path, 'home', return_value=Path(tmp)):
                runner = ProcessRunner([sys.executable, '-c', self.CHILD], os.getcwd())
                runner.start()
                log_path = Path(tmp) / '.llauncher' / 'server.log'
                try:
                    # wait until the child has written something
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline and not log_path.exists():
                        time.sleep(0.05)
                    self.assertTrue(log_path.exists(), 'server.log was never created')
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline:
                        if 'line 1' in log_path.read_text(encoding='utf-8', errors='replace'):
                            break
                        time.sleep(0.05)
                    else:
                        self.fail('child never wrote to server.log')

                    pid = runner.get_pid()
                    if not pid or not psutil.pid_exists(pid):
                        self.fail('child is not running')
                    popen = runner._process   # keep it so we can reap after the kill

                    # --- the GUI close: exactly what save_window_state does ---
                    runner.force_exit()

                    # detach must be marked intentional, so the GUI's
                    # on_process_finished guard skips the crash dialog
                    # (otherwise: -2 → dialog → auto-restart → port still
                    # held by the detached server → exit-2 loop)
                    self.assertTrue(runner.stop_requested,
                                    'force_exit() must set stop_requested')

                    # the child must survive the detach ...
                    self.assertTrue(psutil.pid_exists(pid), 'child died on force_exit()')
                    # ... and keep logging: its stdout is the file, not our pipe
                    size_at_detach = log_path.stat().st_size
                    deadline = time.monotonic() + 5
                    while time.monotonic() < deadline:
                        if log_path.stat().st_size > size_at_detach:
                            break
                        time.sleep(0.05)
                    else:
                        self.fail('child stopped logging after force_exit() — stdout pipe broke again')
                finally:
                    if pid:
                        ProcessRunner.terminate_by_pid(pid, timeout_sec=2.0)
                    if popen is not None:
                        # reap the child so Popen.__del__ doesn't warn about a
                        # "still running" subprocess we deliberately detached
                        try:
                            popen.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            popen.kill()
                            popen.wait(timeout=3)
                    runner.wait(3000)


if __name__ == '__main__':
    unittest.main()
