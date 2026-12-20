"""Basalt-Manager: Zustands-Erkennung, basalt.json, Dialog-Smoke.

Die "Installationen" sind tmp-Fixturen — keine host-abhaengigen Pfade.
Der Dialog-Test laeuft offscreen mit echtem Qt und einem gepatchten
Path.home, damit basalt.json nach ~/.llauncher des tmp-Home schreibt.

Run with .venv/bin/python -m unittest tests.test_basalt_manager.
"""

import sys
from pathlib import Path

# Make repo-root modules importable when tests run from tests/ directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import atexit
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from ui import basalt_manager
from ui.basalt_manager import (
    DEFAULT_BASALT_BUILD,
    DEFAULT_BASALT_REPO,
    BasaltManagerDialog,
    detect_basalt_state,
    detect_basalt_version,
    get_basalt_model_directory,
    load_basalt_config,
    ensure_basalt_config,
    migrate_build_command,
    parse_basalt_version,
    save_basalt_config,
    target_dir_writable,
)
from ui.hf_download_dialog import HfDownloadDialog


def _tmpdir(prefix='llauncher-basalt-mgr-'):
    path = Path(tempfile.mkdtemp(prefix=prefix))
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


class DetectStateTests(unittest.TestCase):
    def test_missing_is_fresh(self):
        target = _tmpdir() / 'nicht-vorhanden'
        self.assertEqual(detect_basalt_state(target), 'fresh')

    def test_empty_dir_is_fresh(self):
        target = _tmpdir() / 'leer'
        target.mkdir()
        self.assertEqual(detect_basalt_state(target), 'fresh')

    def test_git_repo_is_update(self):
        target = _tmpdir() / 'repo'
        (target / '.git').mkdir(parents=True)
        self.assertEqual(detect_basalt_state(target), 'update')

    def test_git_repo_with_binary_is_still_update(self):
        target = _tmpdir() / 'repo'
        (target / '.git').mkdir(parents=True)
        (target / 'bin').mkdir()
        (target / 'bin' / 'basalt').write_bytes(b'')
        self.assertEqual(detect_basalt_state(target), 'update')

    def test_binary_without_git_blocks(self):
        target = _tmpdir() / 'release'
        (target / 'bin').mkdir(parents=True)
        (target / 'bin' / 'basalt').write_bytes(b'')
        self.assertEqual(detect_basalt_state(target), 'no_git')

    def test_unrelated_content_blocks(self):
        target = _tmpdir() / 'fremd'
        target.mkdir()
        (target / 'random.txt').write_text('x')
        self.assertEqual(detect_basalt_state(target), 'blocked')

    def test_path_is_file_blocks(self):
        target = _tmpdir() / 'datei'
        target.write_text('x')
        self.assertEqual(detect_basalt_state(target), 'blocked')


class TargetWritableTests(unittest.TestCase):
    """target_dir_writable: Schreibrechte-Fruehpruefung fuer das Zielverzeichnis."""

    def test_writable_dir_returns_true(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(target_dir_writable(d))

    def test_nonwritable_dir_returns_false(self):
        with patch("os.access", return_value=False):
            with tempfile.TemporaryDirectory() as d:
                self.assertFalse(target_dir_writable(d))

    def test_missing_dir_under_writable_parent_returns_true(self):
        with tempfile.TemporaryDirectory() as d:
            # tiefer Pfad, Eltern fehlen -> naechster vorhandener Vorfahre (d)
            self.assertTrue(target_dir_writable(Path(d) / "a" / "b" / "c"))

    def test_missing_dir_under_nonwritable_parent_returns_false(self):
        with patch("os.access", return_value=False):
            with tempfile.TemporaryDirectory() as d:
                self.assertFalse(target_dir_writable(Path(d) / "a" / "b"))


class BasaltJsonTests(unittest.TestCase):
    def setUp(self):
        self.home = _tmpdir(prefix='llauncher-home-')
        self._home_patch = patch.object(Path, 'home', return_value=self.home)
        self._home_patch.start()
        self.addCleanup(self._home_patch.stop)

    def test_ensure_creates_file_with_defaults(self):
        cfg = ensure_basalt_config()
        path = self.home / '.llauncher' / 'basalt.json'
        self.assertTrue(path.is_file(), 'basalt.json muss im tmp-Home landen')
        data = json.loads(path.read_text())
        self.assertEqual(data['repo'], DEFAULT_BASALT_REPO)
        self.assertEqual(data['build'], DEFAULT_BASALT_BUILD)
        self.assertEqual(cfg['repo'], DEFAULT_BASALT_REPO)

    def test_ensure_does_not_overwrite_existing(self):
        cfg_dir = self.home / '.llauncher'
        cfg_dir.mkdir(parents=True)
        (cfg_dir / 'basalt.json').write_text(json.dumps(
            {'repo': 'https://example.com/basalt.git'}))
        cfg = ensure_basalt_config()
        self.assertEqual(cfg['repo'], 'https://example.com/basalt.git')
        # Build-Fallback bleibt der Default, da nicht gespeichert
        self.assertEqual(cfg['build'], DEFAULT_BASALT_BUILD)

    def test_load_tolerates_broken_json(self):
        cfg_dir = self.home / '.llauncher'
        cfg_dir.mkdir(parents=True)
        (cfg_dir / 'basalt.json').write_text('{keine gueltige')
        cfg = load_basalt_config()
        self.assertEqual(cfg['repo'], DEFAULT_BASALT_REPO)

    def test_save_persists_updates(self):
        save_basalt_config(repo='https://example.com/fork.git')
        cfg = load_basalt_config()
        self.assertEqual(cfg['repo'], 'https://example.com/fork.git')
        self.assertEqual(cfg['build'], DEFAULT_BASALT_BUILD)

    def test_default_build_contains_required_flag(self):
        # -DBASALT_MODELS ist beim Basalt-Build Pflicht (cmake stoppt sonst)
        self.assertIn('-DBASALT_MODELS=', DEFAULT_BASALT_BUILD)
        self.assertIn('cmake --build', DEFAULT_BASALT_BUILD)


class BuildCommandMigrationTests(unittest.TestCase):
    """Automatische basalt.json-Migration bei Basalt >= 0.8.0."""

    OLD_BUILD = ('cmake -S . -B build -DCMAKE_BUILD_TYPE=Release '
                 '-DBASALT_MODELS=all && cmake --build build -j$(nproc) '
                 '&& python3 -m venv .venv '
                 '&& .venv/bin/pip install -r requirements.txt')

    def setUp(self):
        self.home = _tmpdir(prefix='llauncher-migrate-home-')
        self._home_patch = patch.object(Path, 'home', return_value=self.home)
        self._home_patch.start()
        self.addCleanup(self._home_patch.stop)
        basalt_manager._VERSION_CACHE.clear()
        self.addCleanup(basalt_manager._VERSION_CACHE.clear)

    def _fake_install(self, version_line):
        """Fake-Basalt-Installation mit lauffähigem --version-Binary."""
        root = _tmpdir(prefix='llauncher-migrate-root-')
        (root / 'bin').mkdir(parents=True)
        exe = root / 'bin' / 'basalt'
        exe.write_text(f'#!/bin/sh\necho "basalt {version_line}"\n')
        exe.chmod(0o755)
        return root

    def _write_basalt_json(self, build):
        cfg_dir = self.home / '.llauncher'
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / 'basalt.json').write_text(json.dumps(
            {'repo': DEFAULT_BASALT_REPO, 'build': build}))

    def test_parse_basalt_version(self):
        self.assertEqual(parse_basalt_version('basalt 0.8.0'), (0, 8, 0))
        self.assertEqual(parse_basalt_version('0.10.2-rc1'), (0, 10, 2))
        self.assertIsNone(parse_basalt_version(''))
        self.assertIsNone(parse_basalt_version('keine Version hier'))

    def test_detect_version_runs_binary(self):
        root = self._fake_install('0.8.0')
        self.assertEqual(detect_basalt_version(root), (0, 8, 0))
        # Zweiter Aufruf kommt aus dem Cache (gleicher Wert).
        self.assertEqual(detect_basalt_version(root), (0, 8, 0))

    def test_detect_version_missing_binary(self):
        root = _tmpdir(prefix='llauncher-migrate-nobin-')
        self.assertIsNone(detect_basalt_version(root))

    def test_modern_version_migrates_old_build(self):
        root = self._fake_install('0.8.0')
        self._write_basalt_json(self.OLD_BUILD)
        result = migrate_build_command(root)
        self.assertEqual(result, ((0, 8, 0), DEFAULT_BASALT_BUILD))
        cfg = json.loads(
            (self.home / '.llauncher' / 'basalt.json').read_text())
        self.assertEqual(cfg['build'], DEFAULT_BASALT_BUILD)
        self.assertNotIn('requirements.txt', cfg['build'])
        # repo darf erhalten bleiben
        self.assertEqual(cfg['repo'], DEFAULT_BASALT_REPO)

    def test_newer_version_also_migrates(self):
        root = self._fake_install('0.9.3')
        self._write_basalt_json(self.OLD_BUILD)
        result = migrate_build_command(root)
        self.assertEqual(result[0], (0, 9, 3))
        cfg = json.loads(
            (self.home / '.llauncher' / 'basalt.json').read_text())
        self.assertEqual(cfg['build'], DEFAULT_BASALT_BUILD)

    def test_old_version_keeps_build_command(self):
        root = self._fake_install('0.7.0')
        self._write_basalt_json(self.OLD_BUILD)
        self.assertIsNone(migrate_build_command(root))
        cfg = json.loads(
            (self.home / '.llauncher' / 'basalt.json').read_text())
        self.assertIn('requirements.txt', cfg['build'])

    def test_custom_build_without_requirements_untouched(self):
        root = self._fake_install('0.8.0')
        self._write_basalt_json('cmake --workflow --preset release')
        self.assertIsNone(migrate_build_command(root))
        cfg = json.loads(
            (self.home / '.llauncher' / 'basalt.json').read_text())
        self.assertEqual(cfg['build'], 'cmake --workflow --preset release')

    def test_no_binary_no_migration(self):
        root = _tmpdir(prefix='llauncher-migrate-empty-')
        self._write_basalt_json(self.OLD_BUILD)
        self.assertIsNone(migrate_build_command(root))
        cfg = json.loads(
            (self.home / '.llauncher' / 'basalt.json').read_text())
        self.assertIn('requirements.txt', cfg['build'])

    def test_migration_is_idempotent(self):
        root = self._fake_install('0.8.0')
        self._write_basalt_json(self.OLD_BUILD)
        migrate_build_command(root)
        # Nach der Migration: kein requirements.txt mehr -> nichts zu tun.
        self.assertIsNone(migrate_build_command(root))


class DialogSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.home = _tmpdir(prefix='llauncher-dlg-home-')
        self._home_patch = patch.object(Path, 'home', return_value=self.home)
        self._home_patch.start()
        self.addCleanup(self._home_patch.stop)
        from core.i18n import I18nManager
        I18nManager.get_instance().load_language('de')
        self.dlg = BasaltManagerDialog(parent=None)
        self.addCleanup(self.dlg.close)

    def test_opens_and_prefills_url(self):
        self.assertEqual(self.dlg.url_edit.text(), DEFAULT_BASALT_REPO)
        # basalt.json wurde beim Oeffnen angelegt
        self.assertTrue((self.home / '.llauncher' / 'basalt.json').is_file())

    def test_fresh_target_enables_clone_button(self):
        target = _tmpdir() / 'neu'
        self.dlg.dir_path_edit.setText(str(target))
        self.assertEqual(self.dlg.state, 'fresh')
        self.assertTrue(self.dlg.action_btn.isEnabled())

    def test_git_repo_target_enables_update_button(self):
        target = _tmpdir() / 'repo'
        (target / '.git').mkdir(parents=True)
        self.dlg.dir_path_edit.setText(str(target))
        self.assertEqual(self.dlg.state, 'update')
        self.assertTrue(self.dlg.action_btn.isEnabled())

    def test_no_git_target_enables_button(self):
        target = _tmpdir() / 'release'
        (target / 'bin').mkdir(parents=True)
        (target / 'bin' / 'basalt').write_bytes(b'')
        self.dlg.dir_path_edit.setText(str(target))
        self.assertEqual(self.dlg.state, 'no_git')
        self.assertTrue(self.dlg.action_btn.isEnabled())

    def test_blocked_target_enables_button(self):
        target = _tmpdir() / 'fremd'
        target.mkdir()
        (target / 'random.txt').write_text('x')
        self.dlg.dir_path_edit.setText(str(target))
        self.assertEqual(self.dlg.state, 'blocked')
        self.assertTrue(self.dlg.action_btn.isEnabled())

    def test_button_label_is_start(self):
        target = _tmpdir() / 'x'
        self.dlg.dir_path_edit.setText(str(target))
        self.assertEqual(self.dlg.action_btn.text(), "Start")

    def test_url_change_is_persisted_on_action(self):
        # _run_action speichert die URL nach basalt.json, bevor geklont wird;
        # hier nur der Pfad bis zum Speichern pruefen (kein echter Clone).
        target = _tmpdir() / 'neu'
        self.dlg.dir_path_edit.setText(str(target))
        self.dlg.url_edit.setText('https://example.com/basalt.git')
        with patch.object(self.dlg, '_do_clone') as mock_clone:
            self.dlg._run_action()
            mock_clone.assert_called_once_with('https://example.com/basalt.git')
        cfg = load_basalt_config()
        self.assertEqual(cfg['repo'], 'https://example.com/basalt.git')

    def test_run_action_nonwritable_warns_and_skips_clone(self):
        target = _tmpdir() / 'ro'
        target.mkdir()
        with patch("os.access", return_value=False):
            self.dlg.dir_path_edit.setText(str(target))
            self.dlg.url_edit.setText('https://example.com/basalt.git')
            captured = []
            with patch.object(basalt_manager.QMessageBox, 'warning',
                              side_effect=lambda *a, **k: captured.append(a)), \
                    patch.object(self.dlg, '_do_clone') as clone:
                self.dlg._run_action()
            self.assertEqual(len(captured), 1)
            clone.assert_not_called()
            self.assertIn('Schreibzugriff', captured[0][2])

    def test_run_action_no_git_shows_info_and_skips_worker(self):
        target = _tmpdir() / 'release'
        (target / 'bin').mkdir(parents=True)
        exe = target / 'bin' / 'basalt'
        exe.write_text('#!/bin/sh\necho "basalt 0.7.0"\n')
        exe.chmod(0o755)
        self.dlg.dir_path_edit.setText(str(target))
        self.assertEqual(self.dlg.state, 'no_git')
        self.dlg.url_edit.setText('https://example.com/basalt.git')
        captured = []
        with patch.object(basalt_manager.QMessageBox, 'information',
                          side_effect=lambda *a, **k: captured.append(a)), \
                patch.object(self.dlg, '_do_clone') as clone, \
                patch.object(self.dlg, '_do_pull') as pull:
            self.dlg._run_action()
            clone.assert_not_called()
            pull.assert_not_called()
        self.assertEqual(len(captured), 1)

    def test_run_action_blocked_shows_info_and_skips_worker(self):
        target = _tmpdir() / 'fremd'
        target.mkdir()
        (target / 'random.txt').write_text('x')
        self.dlg.dir_path_edit.setText(str(target))
        self.assertEqual(self.dlg.state, 'blocked')
        self.dlg.url_edit.setText('https://example.com/basalt.git')
        captured = []
        with patch.object(basalt_manager.QMessageBox, 'information',
                          side_effect=lambda *a, **k: captured.append(a)), \
                patch.object(self.dlg, '_do_clone') as clone, \
                patch.object(self.dlg, '_do_pull') as pull:
            self.dlg._run_action()
            clone.assert_not_called()
            pull.assert_not_called()
        self.assertEqual(len(captured), 1)

    def test_elapsed_format(self):
        self.assertEqual(self.dlg._format_elapsed(3661), '01:01:01')
        self.assertEqual(self.dlg._format_elapsed(59), '00:00:59')

    def test_update_state_migrates_old_build_command(self):
        # Zielverzeichnis auf eine 0.8.0-Installation setzen ->
        # _update_state migriert den alten Build-Befehl in basalt.json
        # und aktualisiert die Dialog-Vorschau (_config).
        basalt_manager._VERSION_CACHE.clear()
        root = _tmpdir(prefix='llauncher-migrate-dlg-')
        (root / 'bin').mkdir(parents=True)
        exe = root / 'bin' / 'basalt'
        exe.write_text('#!/bin/sh\necho "basalt 0.8.0"\n')
        exe.chmod(0o755)
        cfg_dir = self.home / '.llauncher'
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / 'basalt.json').write_text(json.dumps({
            'repo': DEFAULT_BASALT_REPO,
            'build': 'cmake -S . -B build && cmake --build build '
                     '&& pip install -r requirements.txt'}))
        self.dlg.dir_path_edit.setText(str(root))
        self.app.processEvents()
        cfg = load_basalt_config()
        self.assertEqual(cfg['build'], DEFAULT_BASALT_BUILD)
        self.assertEqual(self.dlg._config['build'], DEFAULT_BASALT_BUILD)


class _HomePatchMixin:
    """Gepatchtes Path.home + de-Locale + Config-Helfer."""

    def setUp(self):
        self.home = _tmpdir(prefix='llauncher-modeldir-')
        self._home_patch = patch.object(Path, 'home', return_value=self.home)
        self._home_patch.start()
        self.addCleanup(self._home_patch.stop)
        from core.i18n import I18nManager
        I18nManager.get_instance().load_language('de')

    def _write_config(self, **updates):
        cfg_dir = self.home / '.llauncher'
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / 'config.json').write_text(json.dumps(updates))

    def _read_config(self):
        return json.loads((self.home / '.llauncher' / 'config.json').read_text())


class _FakeWorker:
    """Minimaler Download-Worker-Ersatz für Finish-Handler-Tests.

    isRunning() muss existieren: closeEvent → _begin_shutdown befragt
    worker/batch_worker/scan_worker — ohne die Methode segfault der
    Test-Cleanup (dlg.close).
    """

    def __init__(self, stats=None):
        self.last_stats = stats

    def isRunning(self):
        return False


class BasaltModelDirTests(_HomePatchMixin, unittest.TestCase):
    def test_configured_directory_returned(self):
        self._write_config(basalt_model_directory=str(self.home / 'models'))
        self.assertEqual(
            get_basalt_model_directory(None, ask=False),
            str(self.home / 'models'))

    def test_unset_ask_false_returns_none(self):
        self._write_config()
        self.assertIsNone(get_basalt_model_directory(None, ask=False))

    def test_unset_ask_opens_picker_and_persists(self):
        self._write_config()
        picked = str(self.home / 'picked-models')
        with patch.object(basalt_manager.QFileDialog, 'getExistingDirectory',
                          return_value=picked):
            result = get_basalt_model_directory(None, ask=True)
        self.assertEqual(result, picked)
        self.assertEqual(self._read_config()['basalt_model_directory'], picked)

    def test_picker_cancelled_returns_none(self):
        self._write_config()
        with patch.object(basalt_manager.QFileDialog, 'getExistingDirectory',
                          return_value=''):
            self.assertIsNone(get_basalt_model_directory(None, ask=True))
        self.assertNotIn('basalt_model_directory', self._read_config())


class ModelsSymlinkTests(_HomePatchMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        from PyQt6.QtWidgets import QApplication
        self.app = QApplication.instance() or QApplication([])
        self.dlg = BasaltManagerDialog(parent=None)
        self.addCleanup(self.dlg.close)
        self.install_root = self.home / 'install-root'
        self.install_root.mkdir()
        self.dlg.target_dir = self.install_root

    def test_symlink_created_when_models_missing(self):
        models = self.home / 'shared-models'
        self._write_config(basalt_model_directory=str(models))
        self.dlg._ensure_models_symlink(ask=False)
        link = self.install_root / 'models'
        self.assertTrue(link.is_symlink())
        self.assertEqual(str(link.resolve()), str(models.resolve()))
        self.assertTrue(models.is_dir(), 'Model-Verzeichnis muss angelegt werden')

    def test_existing_symlink_untouched(self):
        models_a = self.home / 'models-a'
        models_a.mkdir()
        models_b = self.home / 'models-b'
        models_b.mkdir()
        link = self.install_root / 'models'
        link.symlink_to(models_a)
        self._write_config(basalt_model_directory=str(models_b))
        self.dlg._ensure_models_symlink(ask=False)
        self.assertEqual(str(link.resolve()), str(models_a.resolve()))

    def test_empty_real_dir_replaced_by_symlink(self):
        models = self.home / 'shared-models'
        (self.install_root / 'models').mkdir()
        self._write_config(basalt_model_directory=str(models))
        self.dlg._ensure_models_symlink(ask=False)
        self.assertTrue((self.install_root / 'models').is_symlink())

    def test_nonempty_real_dir_untouched(self):
        models = self.home / 'shared-models'
        real = self.install_root / 'models'
        real.mkdir()
        (real / 'big.basalt').write_bytes(b'daten')
        self._write_config(basalt_model_directory=str(models))
        self.dlg._ensure_models_symlink(ask=False)
        self.assertTrue(real.is_dir())
        self.assertFalse(real.is_symlink())
        self.assertTrue((real / 'big.basalt').exists(), 'Inhalt darf nicht angefasst werden')

    def test_unknown_dir_ask_false_skips(self):
        self._write_config()
        self.dlg._ensure_models_symlink(ask=False)
        self.assertFalse((self.install_root / 'models').exists())

    def test_unknown_dir_ask_true_uses_picker_and_persists(self):
        picked = self.home / 'picked-models'
        self._write_config()
        with patch.object(basalt_manager.QFileDialog, 'getExistingDirectory',
                          return_value=str(picked)):
            self.dlg._ensure_models_symlink(ask=True)
        self.assertTrue((self.install_root / 'models').is_symlink())
        self.assertEqual(self._read_config()['basalt_model_directory'], str(picked))

    def test_clone_success_creates_symlink(self):
        # Integrationsptest: _on_clone_finished(0, ...) verdrahtet den Symlink
        models = self.home / 'shared-models'
        self._write_config(basalt_model_directory=str(models))
        with patch.object(self.dlg, '_ask_build'), \
                patch.object(basalt_manager.QFileDialog, 'getExistingDirectory',
                             return_value=str(models)):
            self.dlg._on_clone_finished(0, '')
        self.assertTrue((self.install_root / 'models').is_symlink())


class HfBasaltDownloadTests(_HomePatchMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        from PyQt6.QtWidgets import QApplication
        self.app = QApplication.instance() or QApplication([])
        self.dlg = HfDownloadDialog(parent=None)
        self.addCleanup(self.dlg.close)
        self.models_dir = self.home / 'basalt-models'
        self.models_dir.mkdir()

    def test_file_filter_includes_basalt(self):
        from types import SimpleNamespace
        # _files_worker wird im Dialog lazy angelegt; der Staleness-Guard in
        # _on_files_loaded verlangt eine passende Request-ID — hier simulieren.
        self.dlg._files_worker = SimpleNamespace(
            request_id=self.dlg._request_counter)
        files = [
            {"filename": "model.gguf", "size_bytes": 10},
            {"filename": "pack.basalt", "size_bytes": 20},
            {"filename": "model.safetensors", "size_bytes": 5},
            {"filename": "README.md", "size_bytes": 1},
        ]
        self.dlg._on_files_loaded(files)
        names = [self.dlg.file_combo.itemData(i)
                 for i in range(self.dlg.file_combo.count())]
        self.assertEqual(sorted(names), ['model.gguf', 'pack.basalt'])

    def test_target_dir_label_basalt(self):
        self._write_config(basalt_model_directory=str(self.models_dir))
        self.dlg._update_target_dir_label('jesdga/Repo', 'Qwen4.basalt')
        self.assertEqual(self.dlg.target_dir_label.text(), str(self.models_dir))

    def test_target_dir_label_basalt_unknown(self):
        self._write_config()
        self.dlg._update_target_dir_label('jesdga/Repo', 'Qwen4.basalt')
        self.assertIn('.basalt', self.dlg.target_dir_label.text())

    def _set_basalt_url(self):
        self.dlg.url_edit.setText(
            'https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt'
            '/resolve/main/Qwen3.8-FN-NVFP4-DQ6_K.basalt')

    def test_start_download_basalt_goes_to_model_dir(self):
        self._write_config(basalt_model_directory=str(self.models_dir))
        self._set_basalt_url()
        with patch.object(self.dlg, '_get_file_size', return_value=None), \
                patch.object(self.dlg, '_spawn_download_worker') as spawn:
            self.dlg._start_download()
        spawn.assert_called_once()
        short_id, file_path, target_dir = spawn.call_args[0]
        self.assertEqual(short_id, 'jesdga/Qwen3.8-Flash-Next-Basalt')
        self.assertEqual(file_path, 'Qwen3.8-FN-NVFP4-DQ6_K.basalt')
        self.assertEqual(str(Path(target_dir)), str(self.models_dir))
        self.assertEqual(
            self.dlg._last_dst,
            str(self.models_dir / 'Qwen3.8-FN-NVFP4-DQ6_K.basalt'))

    def test_start_download_basalt_asks_when_unset(self):
        self._write_config()
        self._set_basalt_url()
        with patch.object(basalt_manager.QFileDialog, 'getExistingDirectory',
                          return_value=str(self.models_dir)), \
                patch.object(self.dlg, '_get_file_size', return_value=None), \
                patch.object(self.dlg, '_spawn_download_worker') as spawn:
            self.dlg._start_download()
        self.assertEqual(str(Path(spawn.call_args[0][2])), str(self.models_dir))
        self.assertEqual(
            self._read_config()['basalt_model_directory'], str(self.models_dir))

    def test_start_download_basalt_cancelled_aborts(self):
        self._write_config()
        self._set_basalt_url()
        with patch.object(basalt_manager.QFileDialog, 'getExistingDirectory',
                          return_value=''), \
                patch.object(self.dlg, '_spawn_download_worker') as spawn:
            self.dlg._start_download()
        spawn.assert_not_called()

    # --- Download-Bestaetigung mit Statistik ---

    def test_format_duration(self):
        from ui.hf_download_dialog import _format_duration
        self.assertEqual(_format_duration(12.34), '12.3 s')
        self.assertEqual(_format_duration(59.9), '59.9 s')
        self.assertEqual(_format_duration(125), '2 min 5 s')
        self.assertEqual(_format_duration(3700), '1 h 1 min')
        self.assertEqual(_format_duration(-5), '0.0 s')

    def test_stats_line(self):
        stats = {
            'duration': 125.0,
            'bytes': 50 * 1024 * 1024,
            'total_bytes': 1024 * 1024 * 1024,
            'speed_mbs': 42.56,
        }
        line = self.dlg._stats_line(stats)
        self.assertIn('2 min 5 s', line)
        self.assertIn('42.6', line)
        self.assertIn('1.00 GiB', line)
        self.assertEqual(self.dlg._stats_line(None), '')

    def test_download_finished_shows_stats_and_closes(self):
        from ui import hf_download_dialog as hfd
        stats = {
            'duration': 65.0,
            'bytes': 10 * 1024 * 1024,
            'total_bytes': 10 * 1024 * 1024,
            'speed_mbs': 0.16,
        }
        self.dlg.worker = _FakeWorker(stats)
        captured = []
        with patch.object(hfd.QMessageBox, 'information',
                          side_effect=lambda *a: captured.append(a)), \
                patch.object(self.dlg, 'reject') as reject:
            self.dlg._on_download_finished(True, 'Download abgeschlossen: x.basalt')
        self.assertEqual(len(captured), 1)
        text = captured[0][2]
        self.assertIn('1 min 5 s', text)
        self.assertIn('MB/s', text)
        # Kein GGUF-Scan moeglich (.basalt/.gguf-Filter) → Dialog schliesst
        reject.assert_called_once()

    def test_batch_finished_shows_stats_and_closes(self):
        from ui import hf_download_dialog as hfd
        stats = {
            'duration': 300.0,
            'bytes': 100 * 1024 * 1024,
            'total_bytes': 100 * 1024 * 1024,
            'speed_mbs': 0.34,
            'count': 2,
        }
        self.dlg.batch_worker = _FakeWorker(stats)
        self.dlg._last_batch_files = []  # keine .gguf → kein Scan
        captured = []
        with patch.object(hfd.QMessageBox, 'information',
                          side_effect=lambda *a: captured.append(a)), \
                patch.object(self.dlg, 'reject') as reject:
            self.dlg._on_batch_finished(True, 'Batch fertig')
        self.assertEqual(len(captured), 1)
        self.assertIn('5 min 0 s', captured[0][2])
        reject.assert_called_once()

    def test_download_finished_without_stats_keeps_message(self):
        from ui import hf_download_dialog as hfd
        self.dlg.worker = _FakeWorker(None)
        captured = []
        with patch.object(hfd.QMessageBox, 'information',
                          side_effect=lambda *a: captured.append(a)), \
                patch.object(self.dlg, 'reject'):
            self.dlg._on_download_finished(True, 'Download abgeschlossen: x')
        self.assertEqual(captured[0][2], 'Download abgeschlossen: x')


class BasaltSwitchTests(_HomePatchMixin, unittest.TestCase):
    """Umschaltung auf die neue Basalt-Installation im ECHTEN Hauptfenster.

    Harness wie test_basalt_panel_ui: echtes llauncher-Fenster offscreen,
    Timer gestoppt (live-Server auf :8080), Init-Adoption zurueckgesetzt.
    """

    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        super().setUp()
        # storage-Konstanten sind Import-Zeit gebunden — pro Test aufs
        # gepatchte Home umbinden (config.json des Tests).
        from core import storage
        storage.CONFIG_DIR = self.home / '.llauncher'
        storage.CONFIG_FILE = storage.CONFIG_DIR / 'config.json'

        from llauncher import llauncher
        self.window = llauncher()
        self.window.show()
        self.app.processEvents()
        if hasattr(self.window, 'process_check_timer'):
            self.window.process_check_timer.stop()
        mon = getattr(self.window, 'gpu_monitor', None)
        if mon is not None:
            mon.stop()
        # Init koennte einen live-Server adoptioniert haben —zuruecksetzen
        self.window.external_runner_pid = None
        self.window.external_runner_args = None
        self.window.basalt_path = None
        self.window.selected_model = ""
        self.addCleanup(self._teardown_window)

        # Fake-Basalt-Installation (bin/basalt als Binary-Marker)
        self.install = self.home / 'basalt-install'
        (self.install / 'bin').mkdir(parents=True)
        (self.install / 'bin' / 'basalt').write_bytes(b'#!/bin/sh\nexit 0\n')
        (self.install / 'bin' / 'basalt').chmod(0o755)
        self.basalt_bin = str(self.install / 'bin' / 'basalt')

        from ui.basalt_manager import BasaltManagerDialog
        self.dlg = BasaltManagerDialog(parent=self.window)
        self.addCleanup(self.dlg.close)
        self.dlg.target_dir = self.install

    def _engine_display_text(self):
        return self.window.engine_display.text()

    def _teardown_window(self):
        """Tailer + Timer stoppen VOR dem Zerstören des Fensters — ein
        laufender ServerLogTailer-QThread beim GC des Fensters segfaultet
        (der live-Server auf :8080 hält server.log offen → Adoption
        startet den Tailer bereits im Init-Lauf)."""
        try:
            self.window._stop_server_log_tailer()
        except Exception:
            pass
        if hasattr(self.window, 'process_check_timer'):
            self.window.process_check_timer.stop()
        mon = getattr(self.window, 'gpu_monitor', None)
        if mon is not None:
            try:
                mon.stop()  # wartet selbst (QThread.wait)
            except Exception:
                pass
        self.window.close()
        self.app.processEvents()

    # --- Engine-Erkennung: basalt bei gesetztem basalt_path ---

    def test_detect_engine_basalt_with_basalt_path(self):
        from engines.gguf_utils import detect_engine
        self.window.basalt_path = str(self.install)
        self.window.apply_engine_mode()
        self.assertEqual(detect_engine(self.window), 'basalt')
        # Das Display zeigt die Basalt-Engine
        self.assertTrue(self._engine_display_text().startswith('basalt'),
                        self._engine_display_text())

    def test_detect_engine_default_is_llama_server(self):
        from engines.gguf_utils import detect_engine
        self.window.basalt_path = None
        self.window.selected_model = ''
        self.window.selected_executable = None
        self.assertEqual(detect_engine(self.window), 'llama-server')

    def test_detect_engine_basalt_model_suffix(self):
        from engines.gguf_utils import detect_engine
        self.window.selected_model = '/x/models/Qwen4.basalt'
        self.assertEqual(detect_engine(self.window), 'basalt')

    def test_detect_engine_selected_executable_name(self):
        from engines.gguf_utils import detect_engine
        self.window.selected_model = ''
        self.window.basalt_path = None
        self.window.selected_executable = str(self.install / 'bin' / 'basalt')
        self.assertEqual(detect_engine(self.window), 'basalt')
        self.window.selected_executable = '/opt/llama.cpp/build/bin/llama-server'
        self.assertEqual(detect_engine(self.window), 'llama-server')

    # --- Übernahme-Flow (_switch_to_basalt) ---

    def test_switch_sets_basalt_path_and_selected_executable(self):
        self.dlg._switch_to_basalt()
        self.assertEqual(self.window.basalt_path, str(self.install))
        cfg = json.loads((self.home / '.llauncher' / 'config.json').read_text())
        self.assertEqual(cfg.get('basalt_path'), str(self.install))
        self.assertEqual(cfg.get('selected_executable'), self.basalt_bin)

    def test_switch_selects_basalt_engine(self):
        from engines.gguf_utils import exe_display_name, detect_engine
        self.dlg._switch_to_basalt()
        self.assertEqual(detect_engine(self.window), 'basalt')
        self.assertEqual(exe_display_name(self._engine_display_text()), 'basalt')

    def test_switch_switches_panel_to_basalt_mode(self):
        from engines.command_builder import is_basalt_model
        self.dlg._switch_to_basalt()
        self.app.processEvents()
        self.assertTrue(is_basalt_model(self.window))
        # Header + Verzeichnis-Feld zeigen den Basalt-Root
        self.assertEqual(self.window.exe_dir_header.text(), 'Basalt-Verzeichnis:')
        self.assertEqual(self.window.exe_line.text(), str(self.install))
        # Labels tragen Basalt-Flag-Namen; llama.cpp-only-Zeilen versteckt
        rows = self.window.param_row_widgets
        self.assertTrue(
            rows['-c']['label'].text().endswith('(--max-context)'),
            rows['-c']['label'].text())
        self.assertFalse(rows['-n']['label'].isVisible())
        # Kontrollgruppe: nicht versteckte Zeile bleibt sichtbar
        self.assertTrue(rows['-c']['label'].isVisible())

    def test_switch_via_question_yes(self):
        from engines.gguf_utils import exe_display_name, detect_engine
        with patch.object(basalt_manager, '_ask_question', return_value=True):
            self.dlg._ask_set_path()
        self.assertEqual(detect_engine(self.window), 'basalt')
        self.assertEqual(exe_display_name(self._engine_display_text()), 'basalt')

    def test_switch_via_question_no_leaves_state(self):
        with patch.object(basalt_manager, '_ask_question', return_value=False):
            self.dlg._ask_set_path()
        self.assertIsNone(self.window.basalt_path)
        cfg_path = self.home / '.llauncher' / 'config.json'
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text())
            self.assertNotIn('basalt_path', cfg)

    # --- Engine-Wechsel ohne Combo: set_selected_executable ---

    def test_engine_display_is_populated_at_startup(self):
        # Das Engine-Display-Label muss beim Start gefuellt sein
        # (apply_engine_mode laeuft im Startup-Block).
        self.assertTrue(self._engine_display_text(),
                        'engine_display ist leer — apply_engine_mode lief nicht')

    def test_set_selected_executable_updates_config_and_engine(self):
        from engines.command_builder import is_basalt_model
        self.window.set_selected_executable(self.basalt_bin)
        self.app.processEvents()
        # Config wurde gespeichert
        cfg_path = self.home / '.llauncher' / 'config.json'
        self.assertTrue(cfg_path.exists(), 'set_selected_executable hat nicht gespeichert')
        cfg = json.loads(cfg_path.read_text())
        self.assertEqual(cfg.get('selected_executable'), self.basalt_bin)
        # Engine-Erkennung + Basalt-Modus folgen
        self.assertTrue(is_basalt_model(self.window))
        self.assertTrue(self._engine_display_text().startswith('basalt'),
                        self._engine_display_text())

    def test_set_selected_executable_without_persist(self):
        # persist=False darf keinen Config-Save ausloesen
        cfg_path = self.home / '.llauncher' / 'config.json'
        before = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        self.window.set_selected_executable('/opt/llama.cpp/build/bin/llama-server',
                                            persist=False)
        self.app.processEvents()
        after = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        self.assertEqual(after.get('selected_executable'),
                         before.get('selected_executable'))
        # Der Window-Zustand ist trotzdem gesetzt
        self.assertEqual(self.window.selected_executable,
                         '/opt/llama.cpp/build/bin/llama-server')


if __name__ == '__main__':
    unittest.main()