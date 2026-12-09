"""Basalt-Manager: Zustands-Erkennung, basalt.json, Dialog-Smoke.

Die "Installationen" sind tmp-Fixturen — keine host-abhaengigen Pfade.
Der Dialog-Test laeuft offscreen mit echtem Qt und einem gepatchten
Path.home, damit basalt.json nach ~/.llauncher des tmp-Home schreibt.

Run with .venv/bin/python -m unittest test_basalt_manager.
"""
import atexit
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import basalt_manager
from basalt_manager import (
    DEFAULT_BASALT_BUILD,
    DEFAULT_BASALT_REPO,
    BasaltManagerDialog,
    detect_basalt_state,
    load_basalt_config,
    ensure_basalt_config,
    save_basalt_config,
)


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
        from i18n import I18nManager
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

    def test_no_git_target_disables_button(self):
        target = _tmpdir() / 'release'
        (target / 'bin').mkdir(parents=True)
        (target / 'bin' / 'basalt').write_bytes(b'')
        self.dlg.dir_path_edit.setText(str(target))
        self.assertEqual(self.dlg.state, 'no_git')
        self.assertFalse(self.dlg.action_btn.isEnabled())

    def test_blocked_target_disables_button(self):
        target = _tmpdir() / 'fremd'
        target.mkdir()
        (target / 'random.txt').write_text('x')
        self.dlg.dir_path_edit.setText(str(target))
        self.assertEqual(self.dlg.state, 'blocked')
        self.assertFalse(self.dlg.action_btn.isEnabled())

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

    def test_elapsed_format(self):
        self.assertEqual(self.dlg._format_elapsed(3661), '01:01:01')
        self.assertEqual(self.dlg._format_elapsed(59), '00:00:59')


if __name__ == '__main__':
    unittest.main()