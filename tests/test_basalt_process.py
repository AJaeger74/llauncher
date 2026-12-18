"""Basalt-Prozess-Erkennung und -Argv-Parsing.

Die Basalt-Installation ist ein tmp-Fixtur — keine host-abhaengigen Pfade.

Run with .venv/bin/python -m unittest tests.test_basalt_process.
"""

import sys
from pathlib import Path

# Make repo-root modules importable when tests run from tests/ directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import atexit
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import psutil
from runtime.process_runner import find_llama_processes, read_running_llama_args, _find_basalt_root

def _make_fake_basalt_install():
    """Fake-Installation im tmp-Verzeichnis: <root>/bin/basalt, models/,
    .venv/bin/python3. Ersetzt frueher hardverdrahtete Host-Pfade."""
    root = Path(tempfile.mkdtemp(prefix='llauncher-basalt-test-'))
    (root / 'bin').mkdir()
    (root / 'bin' / 'basalt').write_bytes(b'#!/bin/sh\nexit 0\n')
    (root / '.venv' / 'bin').mkdir(parents=True)
    (root / '.venv' / 'bin' / 'python3').write_bytes(b'')
    (root / 'models').mkdir()
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    return str(root)


BASALT_ROOT = _make_fake_basalt_install()
MODEL_PATH = f'{BASALT_ROOT}/models/Test-Pack.basalt'
SERVER_CMDLINE = [
    f'{BASALT_ROOT}/.venv/bin/python3', '-m', 'serve.server',
    '--engine-bin', f'{BASALT_ROOT}/bin/basalt',
    '--model', MODEL_PATH,
    '--port', '8080', '--kv', 'int8', '--max-context', '262144',
    '--ple-io', 'ram', '--vision', 'dynamic', '--alias', 'localmodel',
]
ENGINE_CHILD_CMDLINE = [
    f'{BASALT_ROOT}/bin/basalt', '--serve',
    '--model', MODEL_PATH,
    '--kv', 'int8', '--max-context', '262144', '--ple-io', 'ram',
    '--vision', '--gpu', '0', '--grammar', 'on',
]


def _proc(pid, name, cmdline):
    return SimpleNamespace(info={'pid': pid, 'name': name, 'cmdline': cmdline})


class BasaltProcessTests(unittest.TestCase):
    def test_finds_server_not_engine_child(self):
        """Der Basalt-Server (python -m serve.server) wird gefunden, das
        Engine-Kind (basalt --serve ...) und Shell-Wrapper NICHT."""
        processes = [
            _proc(101, 'python3', SERVER_CMDLINE),
            _proc(102, 'basalt', ENGINE_CHILD_CMDLINE),
            _proc(103, 'zsh', ['zsh', '-c', 'python3 -m serve.server --model x.basalt']),
            _proc(104, 'llama-server', ['/opt/bin/llama-server', '-m', 'a.gguf']),
        ]
        with patch('runtime.process_runner.psutil.process_iter', return_value=processes):
            self.assertEqual(find_llama_processes(), [101, 104])

    def test_parses_basalt_server_argv(self):
        """read_running_llama_args liefert bei einem Basalt-Server: Modell
        aus --model (nicht 'serve.server'), Server-Flags inkl. --alias/--port,
        aber kein --engine-bin und keine Engine-Flags."""
        process = Mock()
        process.cmdline.return_value = SERVER_CMDLINE
        process.exe.return_value = f'{BASALT_ROOT}/.venv/bin/python3'
        with patch('runtime.process_runner.find_llama_processes', return_value=[101]), \
                patch('runtime.process_runner.psutil.Process', return_value=process):
            params, model, exe, engine_bin, found = read_running_llama_args()
        self.assertTrue(found)
        self.assertEqual(model, MODEL_PATH)
        self.assertEqual(exe, f'{BASALT_ROOT}/.venv/bin/python3')
        self.assertEqual(engine_bin, f'{BASALT_ROOT}/bin/basalt')
        self.assertNotIn('--engine-bin', params)
        self.assertNotIn('-m', params)
        self.assertEqual(params['--port'], '8080')
        self.assertEqual(params['--kv'], 'int8')
        self.assertEqual(params['--max-context'], '262144')
        self.assertEqual(params['--ple-io'], 'ram')
        self.assertEqual(params['--vision'], 'dynamic')
        self.assertEqual(params['--alias'], 'localmodel')

    def test_basalt_root_from_model_and_venv_python(self):
        root = _find_basalt_root(f'{BASALT_ROOT}/models/X.basalt', None)
        self.assertEqual(root, BASALT_ROOT)
        root = _find_basalt_root(None, f'{BASALT_ROOT}/.venv/bin/python3')
        self.assertEqual(root, BASALT_ROOT)
        self.assertIsNone(_find_basalt_root('/nowhere/X.basalt', '/nowhere/python3'))

    def test_find_basalt_root_engine_bin_priority(self):
        """engine-bin hat Vorrang vor Modellpfad und venv-python; ist nichts
        auf der Platte verifizierbar, greift die strukturelle Ableitung."""
        # Existierendes Binary -> Verifikation ueber <root>/bin/basalt
        root = _find_basalt_root('/pool/models/X.basalt', '/usr/bin/python3',
                                 engine_bin=f'{BASALT_ROOT}/bin/basalt')
        self.assertEqual(root, BASALT_ROOT)
        # Nichts auf der Platten -> struktureller Fallback <root>/bin/basalt -> <root>
        root = _find_basalt_root('/pool/models/X.basalt', '/usr/bin/python3',
                                 engine_bin='/srv/basalt/bin/basalt')
        self.assertEqual(root, '/srv/basalt')

    def test_basalt_root_prefers_running_server_over_model_pool(self):
        """Regression: Das Modell liegt in einem shared pool einer ANDEREN
        Basalt-Installation als der laufende Server. Die Root muss aus dem
        Server (engine-bin/venv) kommen, nicht aus dem Modellpfad."""
        from runtime.process_runner import read_and_apply_running_args
        pool_root = _make_fake_basalt_install()  # zweite Installation: Modell-Pool
        pool_model = f'{pool_root}/models/Shared-Pack.basalt'
        cmdline = [
            f'{BASALT_ROOT}/.venv/bin/python3', '-m', 'serve.server',
            '--engine-bin', f'{BASALT_ROOT}/bin/basalt',
            '--model', pool_model,
            '--port', '8080',
        ]
        process = Mock()
        process.cmdline.return_value = cmdline
        # Realistisch: process.exe() lost den venv-Symlink zum System-Python auf
        process.exe.return_value = '/usr/bin/python3'
        window = Mock()
        window.PARAM_DEFINITIONS = {}
        window.basalt_path = None
        window.model_combo.count.return_value = 0
        with patch('runtime.process_runner.find_llama_processes', return_value=[101]), \
                patch('runtime.process_runner.psutil.Process', return_value=process), \
                patch('ui.float_slider_sync.sync_max_tokens_limit'):
            external, model, exe, found = read_and_apply_running_args(window)
        self.assertTrue(found)
        self.assertEqual(model, pool_model)
        # Root = laufende Installation, NICHT der Modell-Pool
        self.assertEqual(window.basalt_path, BASALT_ROOT)

    def test_applies_basalt_args_without_touching_llama_cpp_path(self):
        """read_and_apply_running_args setzt bei .basalt basalt_path und
        lässt exe_line/llama_cpp_path unangetastet."""
        from runtime.process_runner import read_and_apply_running_args
        process = Mock()
        process.cmdline.return_value = SERVER_CMDLINE
        process.exe.return_value = f'{BASALT_ROOT}/.venv/bin/python3'
        window = Mock()
        window.PARAM_DEFINITIONS = {}
        window.basalt_path = None
        window.model_combo.count.return_value = 0
        with patch('runtime.process_runner.find_llama_processes', return_value=[101]), \
                patch('runtime.process_runner.psutil.Process', return_value=process), \
                patch('ui.float_slider_sync.sync_max_tokens_limit'):
            external, model, exe, found = read_and_apply_running_args(window)
        self.assertTrue(found)
        self.assertEqual(window.basalt_path, BASALT_ROOT)
        window.exe_line.setText.assert_not_called()
        # Server-Flags landen als externe Args (-> Custom-Commands-Feld)
        self.assertEqual(external.get('--alias'), 'localmodel')
        self.assertEqual(external.get('--port'), '8080')
        self.assertNotIn('--engine-bin', external)
        # --max-context ist beim Basalt eine Slider-Quelle, keine Custom-Arg
        self.assertNotIn('--max-context', external)

    def test_basalt_max_context_goes_to_slider(self):
        """--max-context eines laufenden Basalt-Servers wird in den
        Context-Size-Slider geschrieben (nicht ins Custom-Commands-Feld)."""
        from runtime.process_runner import read_and_apply_running_args

        class FakeSlider:
            def __init__(self):
                self._value = 4096
                self._max = 8192

            def value(self):
                return self._value

            def setValue(self, v):
                self._value = min(v, self._max)

            def maximum(self):
                return self._max

            def setMaximum(self, m):
                self._max = m

        class FakeEdit:
            def __init__(self):
                self._text = ''

            def text(self):
                return self._text

            def setText(self, t):
                self._text = t

            def setMinimumWidth(self, w):
                pass

            def setMaximumWidth(self, w):
                pass

        slider, edit = FakeSlider(), FakeEdit()
        window = Mock()
        window.PARAM_DEFINITIONS = {}
        window.basalt_path = None
        window.model_combo.count.return_value = 0
        window.param_sliders = {'-c': {'slider': slider, 'edit': edit}}
        process = Mock()
        process.cmdline.return_value = SERVER_CMDLINE
        process.exe.return_value = f'{BASALT_ROOT}/.venv/bin/python3'
        with patch('runtime.process_runner.find_llama_processes', return_value=[101]), \
                patch('runtime.process_runner.psutil.Process', return_value=process), \
                patch('ui.float_slider_sync.sync_max_tokens_limit'):
            external, model, exe, found = read_and_apply_running_args(window)
        self.assertTrue(found)
        self.assertEqual(slider.value(), 262144)
        self.assertEqual(edit.text(), '262144')
        self.assertNotIn('--max-context', external)


    def test_basalt_max_running_goes_to_slider(self):
        """Ein laufender Basalt-Server traegt seinen --max-running-Wert —
        der wird in den Max-Running-Slider geschrieben (nicht ins
        Custom-Commands-Feld)."""
        from runtime.process_runner import read_and_apply_running_args

        class FakeSlider:
            def __init__(self):
                self._value = 64

            def value(self):
                return self._value

            def setValue(self, v):
                self._value = v

        cmdline = SERVER_CMDLINE + ['--max-running', '3']
        slider = FakeSlider()
        window = Mock()
        window.PARAM_DEFINITIONS = {}
        window.basalt_path = None
        window.model_combo.count.return_value = 0
        window.param_sliders = {'--max-running': {'slider': slider}}
        process = Mock()
        process.cmdline.return_value = cmdline
        process.exe.return_value = f'{BASALT_ROOT}/.venv/bin/python3'
        with patch('runtime.process_runner.find_llama_processes', return_value=[101]), \
                patch('runtime.process_runner.psutil.Process', return_value=process), \
                patch('ui.float_slider_sync.sync_max_tokens_limit'):
            external, model, exe, found = read_and_apply_running_args(window)
        self.assertTrue(found)
        self.assertEqual(slider.value(), 3)
        self.assertNotIn('--max-running', external)


if __name__ == '__main__':
    unittest.main()