#!/usr/bin/env python3
"""
basalt_manager - Dialog zum Installieren (Klonen + Bauen) und Aktualisieren
von Basalt.

Parallele zum llama.cpp-Fork-Manager (fork_manager.py), aber für die
Basalt-Engine. Das gewählte Zielverzeichnis IST der Installations-Root
(<root>/bin/basalt, <root>/serve, <root>/.venv) — genau das Layout, das
llaunchers resolve_basalt() erwartet:

- Fehlt das Verzeichnis oder ist es leer, wird Basalt aus seinem Git-Repo
  direkt hinein geklont und lokal gebaut (cmake).
- Liegt dort schon ein Basalt-Git-Repo, wird nur aktualisiert
  (git pull + erneuter Build).
- Eine Installation ohne Git-Repo (z. B. ein Release-Archiv) kann nicht
  per Git aktualisiert; der Dialog weist darauf hin und blockiert.
- Git-URL und Build-Befehl werden in ~/.llauncher/basalt.json gespeichert
  (wird beim ersten Öffnen des Dialogs angelegt, falls nicht vorhanden).

Die Worker (Clone/Pull/Build) werden aus fork_manager.py wiederverwendet.
QThread.terminate() wird bewusst NICHT verwendet (siehe TODO.md): laufende
Worker werden kooperativ canceln und notfalls geparct (Keep-Alive), bis sie
von selbst fertig sind.
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QFileDialog, QMessageBox, QTextEdit, QGroupBox
)

from ui.fork_manager import (
    GitCloneWorker, GitPullWorker, BuildWorker,
    _ask_question, DARK_THEME, LIGHT_THEME,
)
from engines.gguf_utils import find_exe_by_name

try:
    from core.i18n import I18nManager
    gettext = I18nManager.get_instance().gettext
except ImportError:
    def gettext(key):
        return key


DEFAULT_BASALT_REPO = "https://github.com/jesdga95/basalt"
DEFAULT_BASALT_BUILD = (
    "cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all"
    " && cmake --build build -j$(nproc)"
    # Der python_env-Target eines jeden Basalt-Builds legt .venv an
    # (uv sync --locked --inexact; uv wird bei Bedarf von CMake geholt) —
    # requirements.txt gibt es im aktuellen Basalt nicht mehr.
)

# Keep-alive: QThreads, die beim Schließen/Ersetzen noch laufen, dürfen nicht
# garbage-collected werden (würde den Prozess aborten). Finished -> wieder frei.
_RETIRED_WORKERS = []


def _retire_worker(worker):
    """Park a running QThread until it finishes on its own (no terminate())."""
    if worker is None:
        return
    _RETIRED_WORKERS.append(worker)
    worker.finished.connect(lambda w=worker: _release_retired(w))


def _release_retired(worker):
    try:
        _RETIRED_WORKERS.remove(worker)
    except ValueError:
        pass


def _disconnect_thread(worker):
    """Signale eines geparcten/geschlossenen Dialogs trennen, damit der
    abgeschlossene Worker nicht mehr auf geschlossenen Widgets agiert."""
    if worker is None:
        return
    for signal_name in ("finished_signal", "output_signal", "cancelled_signal"):
        signal = getattr(worker, signal_name, None)
        if signal is None:
            continue
        try:
            signal.disconnect()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# basalt.json (~/.llauncher/basalt.json): Git-URL + Build-Befehl
# ---------------------------------------------------------------------------

def _basalt_json_path() -> Path:
    return Path.home() / ".llauncher" / "basalt.json"


def load_basalt_config() -> dict:
    """basalt.json laden, mit Defaults gemischt. Toleriert fehlend/kaputt."""
    cfg = {"repo": DEFAULT_BASALT_REPO, "build": DEFAULT_BASALT_BUILD}
    try:
        with open(_basalt_json_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            for key in ("repo", "build"):
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    cfg[key] = value.strip()
    except (OSError, json.JSONDecodeError):
        pass
    return cfg


def ensure_basalt_config() -> dict:
    """basalt.json laden; im ~/.llauncher-Verzeichnis anlegen (Defaults),
    falls sie nicht existiert."""
    path = _basalt_json_path()
    cfg = load_basalt_config()
    if not path.exists():
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2, ensure_ascii=False)
        except OSError as e:
            sys.stderr.write(f"[BASALT] konnte basalt.json nicht anlegen: {e}\n")
    return cfg


def save_basalt_config(**updates) -> None:
    """Geänderte Keys nach basalt.json schreiben (best effort)."""
    try:
        path = _basalt_json_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = load_basalt_config()
        cfg.update({k: v for k, v in updates.items() if isinstance(v, str)})
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    except OSError as e:
        sys.stderr.write(f"[BASALT] konnte basalt.json nicht schreiben: {e}\n")


# ---------------------------------------------------------------------------
# Basalt >= 0.8.0: automatische Migration des Build-Befehls
# ---------------------------------------------------------------------------

# Seit Basalt 0.8.0 gibt es keine requirements.txt mehr: Dependencies
# stehen in pyproject.toml/uv.lock, .venv erzeugt der python_env-Target
# des Builds (uv sync --locked --inexact; uv wird bei Bedarf von CMake
# selbst geholt).
MODERN_BASALT_VERSION = (0, 8, 0)

# Cache: root -> erkannte Version. Gecacht werden nur erfolgreiche
# Erkennungen, damit _update_state bei jedem Tastendruck im Pfad-Feld
# nicht erneut '<basalt> --version' startet.
_VERSION_CACHE: dict = {}


def parse_basalt_version(text):
    """Erste x.y.z-Version aus einem --version-Output holen.

    Returns:
        Tuple wie (0, 8, 0) oder None, wenn keine Version auffindbar ist.
    """
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", text or "")
    if not match:
        return None
    return tuple(int(part) for part in match.groups())


def detect_basalt_version(basalt_root):
    """Version einer Basalt-Installation via '<root>/bin/basalt --version'.

    Das Binary wird im Installations-Root gesucht (bin/basalt oder
    basalt direkt). Ohne Binary, bei Fehler oder Timeout: None.
    """
    root = Path(basalt_root)
    cache_key = str(root)
    if cache_key in _VERSION_CACHE:
        return _VERSION_CACHE[cache_key]
    exe = None
    for candidate in (root / "bin" / "basalt", root / "basalt"):
        if candidate.is_file():
            exe = candidate
            break
    if exe is None:
        return None
    try:
        proc = subprocess.run([str(exe), "--version"],
                              capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    version = parse_basalt_version(f"{proc.stdout}\n{proc.stderr}")
    if version is not None:
        _VERSION_CACHE[cache_key] = version
    return version


def migrate_build_command(basalt_root):
    """basalt.json-Migration: alter requirements.txt-Befehl -> neuer Default.

    Enthält der gespeicherte Build-Befehl noch requirements.txt (alter
    Default von vor 0.8.0) und liegt eine Basalt-Installation ab 0.8.0
    vor, wird der Befehl durch DEFAULT_BASALT_BUILD ersetzt und in
    basalt.json persistiert. Editierte, andere Befehle bleiben
    unangetastet.

    Args:
        basalt_root: Installations-Root (enthält bin/basalt).

    Returns:
        (version, DEFAULT_BASALT_BUILD) wenn migriert wurde, sonst None.
    """
    if not basalt_root:
        return None
    build = load_basalt_config().get("build", "")
    if "requirements.txt" not in build:
        return None  # schon modern oder ein eigener, editierter Befehl
    version = detect_basalt_version(basalt_root)
    if version is None or version < MODERN_BASALT_VERSION:
        return None
    save_basalt_config(build=DEFAULT_BASALT_BUILD)
    return version, DEFAULT_BASALT_BUILD


# ---------------------------------------------------------------------------
# Zustands-Erkennung im Zielverzeichnis (= geplanter Installations-Root)
# ---------------------------------------------------------------------------

def detect_basalt_state(target_dir) -> str:
    """Zielverzeichnis für eine Basalt-Installation klassifizieren.

    Returns:
      'fresh'   - fehlt oder leer: hier klonen + bauen
      'update'  - Git-Repo vorhanden: Pull + Build
      'no_git'  - bin/basalt vorhanden, aber kein .git: Git-Update unmöglich
      'blocked' - vorhanden, weder leer noch Basalt-Repo: nicht anfassen
    """
    target = Path(target_dir)
    if not target.exists():
        return "fresh"
    if not target.is_dir():
        return "blocked"
    if (target / ".git").exists():
        return "update"
    if (target / "bin" / "basalt").exists():
        return "no_git"
    try:
        if any(target.iterdir()):
            return "blocked"
    except OSError:
        return "blocked"
    return "fresh"


# ---------------------------------------------------------------------------
# .basalt-Modelle-Verzeichnis (config.json: basalt_model_directory)
# ---------------------------------------------------------------------------

def _config_json_path() -> Path:
    return Path.home() / ".llauncher" / "config.json"


def _read_llauncher_config() -> dict:
    try:
        with open(_config_json_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def get_basalt_model_directory(parent=None, ask: bool = True):
    """Verzeichnis für .basalt-Modelldateien (Config-Key `basalt_model_directory`).

    Mehrere Basalt-Installationen teilen sich dieses Verzeichnis (der
    Installations-Dialog verlinkt <root>/models per Symlink darauf). Ist der
    Key nicht gesetzt und ask=True, wird der Anwender per Verzeichnisauswahl
    gefragt und die Antwort persistiert.

    Returns:
        Pfad als str, oder None wenn nicht konfiguriert und ask=False
        bzw. die Auswahl abgebrochen wurde.
    """
    directory = str(_read_llauncher_config().get("basalt_model_directory") or "").strip()
    if directory:
        return str(Path(directory).expanduser())
    if not ask:
        return None

    # Vorgeschlagener Startpunkt: models/ einer vorhandenen Basalt-
    # Installation, sonst das reguläre Modell-Verzeichnis, sonst Home.
    config = _read_llauncher_config()
    start = str(Path.home())
    basalt_path = str(config.get("basalt_path") or "").strip()
    if basalt_path:
        p = Path(basalt_path).expanduser()
        if p.is_file() and p.parent.name == "bin":
            p = p.parent.parent
        candidate = p / "models"
        if candidate.is_dir():
            start = str(candidate)
        elif p.is_dir():
            start = str(p)
    elif str(config.get("model_directory") or "").strip():
        start = str(config["model_directory"]).strip()

    path = QFileDialog.getExistingDirectory(
        parent, gettext("lbl_basalt_models_dir"), start,
        QFileDialog.Option.ShowDirsOnly,
    )
    if not path:
        return None

    # Antwort persistieren (best effort)
    try:
        cfg_path = _config_json_path()
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg = _read_llauncher_config()
        cfg["basalt_model_directory"] = path
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    except OSError as e:
        sys.stderr.write(f"[BASALT] konnte basalt_model_directory nicht speichern: {e}\n")
    return str(Path(path).expanduser())


# ---------------------------------------------------------------------------
# Dialog
# ---------------------------------------------------------------------------

def target_dir_writable(target_dir) -> bool:
    """True, wenn auf target_dir geschrieben werden kann — oder es dort
    angelegt werden kann (naechster vorhandener Vorfahre wird geprueft).

    Basis fuer die Fruehpruefung in _run_action: ohne Schreibrechte
    scheitern Clone/Build sonst erst spaeter mit kryptischer Meldung.
    """
    try:
        d = Path(target_dir)
        if d.exists():
            return os.access(d, os.W_OK) and os.access(d, os.X_OK)
        # noch nicht vorhanden: naechsten vorhandenen Vorfahren finden
        probe = d
        while probe != probe.parent and not probe.exists():
            probe = probe.parent
        return os.access(probe, os.W_OK) and os.access(probe, os.X_OK)
    except OSError:
        return False


class BasaltManagerDialog(QDialog):
    """Dialog zum Klonen+Bauen bzw. Aktualisieren einer Basalt-Installation."""

    def __init__(self, parent=None, current_light_theme: bool = False):
        super().__init__(parent)
        self.current_light_theme = current_light_theme
        self.target_dir = None
        self.state = None

        self.clone_thread = None
        self._pull_thread = None
        self.build_thread = None
        self._build_command = ""
        self._build_start_time = None
        self._build_cancelled = False

        self.setup_ui()
        self.apply_theme(current_light_theme)
        self.setWindowTitle(gettext("basalt_dialog_title"))
        self.setMinimumHeight(480)

        # basalt.json soll beim Anwender in ~/.llauncher landen, falls sie
        # noch nicht existiert; URL-Feld mit gespeichertem Wert befüllen.
        self._config = ensure_basalt_config()
        self.url_edit.setText(self._config["repo"])
        self._update_state()

    # ---- UI ----

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(20, 20, 20, 20)

        # --- Zielverzeichnis (editierbar: auch noch nicht existierende
        #     Pfade für die Erstinstallation tipbar) ---
        dir_layout = QHBoxLayout()
        dir_label = QLabel(gettext("lbl_fork_directory"))
        self.dir_path_edit = QLineEdit()
        self.dir_path_edit.setPlaceholderText(
            gettext("lbl_basalt_dir_placeholder"))
        self.dir_path_edit.setMinimumWidth(300)
        self.dir_path_edit.textChanged.connect(self._on_dir_text_changed)
        browse_dir_btn = QPushButton(gettext("btn_browse_dir"))
        browse_dir_btn.clicked.connect(self._browse_directory)
        dir_layout.addWidget(dir_label)
        dir_layout.addWidget(self.dir_path_edit, 1)
        dir_layout.addWidget(browse_dir_btn)
        layout.addLayout(dir_layout)

        # --- Hinweis: Zielverzeichnis = Installations-Root ---
        hint_label = QLabel(gettext("lbl_basalt_hint"))
        hint_label.setWordWrap(True)
        hint_label.setStyleSheet("color: #888888; font-size: 9pt;")
        layout.addWidget(hint_label)

        # --- Erkannter Zustand ---
        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #888888; font-size: 9pt;")
        layout.addWidget(self.status_label)

        # --- Git-URL ---
        url_layout = QHBoxLayout()
        url_label = QLabel(gettext("lbl_basalt_url"))
        self.url_edit = QLineEdit()
        self.url_edit.setMinimumWidth(300)
        url_layout.addWidget(url_label)
        url_layout.addWidget(self.url_edit, 1)
        layout.addLayout(url_layout)

        layout.addStretch()

        # --- Aktions-Buttons ---
        btn_layout = QHBoxLayout()
        self.action_btn = QPushButton(gettext("btn_basalt_clone_build"))
        self.action_btn.setEnabled(False)
        cancel_btn = QPushButton(gettext("btn_cancel"))
        self.action_btn.clicked.connect(self._run_action)
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)
        btn_layout.addWidget(self.action_btn)
        btn_layout.setSpacing(10)
        layout.addLayout(btn_layout)

        # --- Build-Bereich (versteckt bis zum Build) ---
        self._build_group = QGroupBox()
        build_layout = QVBoxLayout(self._build_group)
        build_layout.setSpacing(8)

        self.build_text = QTextEdit()
        self.build_text.setReadOnly(True)
        mono_font = self.build_text.font()
        mono_font.setFamily("Monospace")
        mono_font.setPointSize(9)
        self.build_text.setFont(mono_font)
        self.build_text.setMaximumHeight(200)
        self.build_text.setPlaceholderText(gettext("msg_build_running"))
        build_layout.addWidget(self.build_text)

        self.build_status_label = QLabel("")
        self.build_status_label.setStyleSheet("color: #888888; font-size: 9pt;")
        build_layout.addWidget(self.build_status_label)

        build_btn_layout = QHBoxLayout()
        self.build_btn = QPushButton(gettext("btn_build"))
        self.build_cancel_btn = QPushButton(gettext("btn_cancel_build"))
        self.build_cancel_btn.setEnabled(False)
        self.build_btn.clicked.connect(self._on_build_clicked)
        self.build_cancel_btn.clicked.connect(self._cancel_build)
        build_btn_layout.addWidget(self.build_cancel_btn)
        build_btn_layout.addWidget(self.build_btn)
        build_btn_layout.setSpacing(10)
        build_layout.addLayout(build_btn_layout)

        build_layout.addStretch()
        self._build_group.setVisible(False)
        layout.addWidget(self._build_group)

    def apply_theme(self, use_light: bool):
        self.setStyleSheet(LIGHT_THEME if use_light else DARK_THEME)

    # ---- Zustand / Directory ----

    def _on_dir_text_changed(self, text: str):
        text = os.path.expanduser(text.strip())
        self.target_dir = Path(text) if text else None
        self._update_state()

    def _browse_directory(self):
        path = QFileDialog.getExistingDirectory(
            self, gettext("btn_browse_dir"),
            str(Path.home()),
            QFileDialog.Option.ShowDirsOnly
        )
        if path:
            self.dir_path_edit.setText(path)  # textChanged -> _update_state

    def _update_state(self):
        """Zustand im Zielverzeichnis bestimmen, Status + Button anpassen."""
        if not self.target_dir:
            self.state = None
            self.status_label.setText("")
            self.action_btn.setEnabled(False)
            self.action_btn.setText(gettext("btn_basalt_clone_build"))
            return

        self.state = detect_basalt_state(self.target_dir)

        # Basalt >= 0.8.0: alten requirements.txt-Build-Befehl in
        # basalt.json automatisch migrieren, bevor der Build-Dialog
        # ihn dem Nutzer vorbelegt.
        migrated = migrate_build_command(self.target_dir)
        if migrated:
            version, new_build = migrated
            self._config["build"] = new_build
            self._dump_to_debug(
                "[BASALT] " + gettext("msg_basalt_build_migrated")
                .format(version=".".join(str(part) for part in version)))

        texts = {
            "fresh": gettext("msg_basalt_state_fresh"),
            "update": gettext("msg_basalt_state_update"),
            "no_git": gettext("msg_basalt_state_no_git"),
            "blocked": gettext("msg_basalt_state_blocked"),
        }
        self.status_label.setText(texts.get(self.state, ""))

        # Button fuer alle Zustaende aktiv lassen — auch no_git/blocked
        # sollen beim Klick eine Rueckmeldung geben (kein stilles Disable).
        self.action_btn.setEnabled(True)
        if self.state == "update":
            self.action_btn.setText(gettext("btn_basalt_update_build"))
        else:
            self.action_btn.setText(gettext("btn_basalt_clone_build"))

    def _dump_to_debug(self, message: str):
        parent = self.parent()
        if parent is not None and hasattr(parent, 'debug_text'):
            parent.debug_text.append(message)

    # ---- Aktion: Klonen oder Pullen ----

    def _run_action(self):
        if not self.target_dir or self.state not in ("fresh", "update", "no_git", "blocked"):
            QMessageBox.warning(self, gettext("basalt_result_title"),
                                gettext("msg_no_directory_selected"))
            return

        url = self.url_edit.text().strip()
        if not url:
            QMessageBox.warning(self, gettext("basalt_result_title"),
                                gettext("msg_no_url_entered"))
            return

        # Schreibrechte auf das Zielverzeichnis pruefen, bevor ein Worker
        # startet — sonst scheitert Clone/Build erst spaeter mit kryptischer
        # Fehlermeldung aus git/cmake.
        if not target_dir_writable(self.target_dir):
            QMessageBox.warning(self, gettext("basalt_result_title"),
                                gettext("msg_basalt_no_write_permission").format(path=self.target_dir))
            return

        # (ggf. geänderte) URL persistieren
        save_basalt_config(repo=url)

        self.action_btn.setEnabled(False)
        self.action_btn.setText(gettext("lbl_loading"))

        if self.state == "fresh":
            self._dump_to_debug("[BASALT]" + gettext("msg_basalt_cloning")
                                .format(url=url, path=self.target_dir))
            self._do_clone(url)
        elif self.state == "update":
            self._do_pull()
        elif self.state == "no_git":
            QMessageBox.information(self, gettext("basalt_result_title"),
                                     gettext("msg_basalt_state_no_git"))
            self._update_state()
        elif self.state == "blocked":
            QMessageBox.information(self, gettext("basalt_result_title"),
                                     gettext("msg_basalt_state_blocked"))
            self._update_state()

    def _do_clone(self, url):
        # Alten Thread sicher parken (nie QThread.terminate())
        if self.clone_thread is not None:
            _disconnect_thread(self.clone_thread)
            if self.clone_thread.isRunning():
                _retire_worker(self.clone_thread)
        # Fehlende Eltern-Verzeichnisse anlegen (git clone erzeugt nur den
        # letzten Pfadteil, nicht tieferliegende Eltern).
        try:
            self.target_dir.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            QMessageBox.critical(self, gettext("basalt_result_title"),
                                 gettext("msg_basalt_mkdir_failed").format(path=self.target_dir, error=e))
            self._update_state()
            return
        self.clone_thread = GitCloneWorker(url, str(self.target_dir))
        self.clone_thread.finished_signal.connect(self._on_clone_finished)
        self.clone_thread.start()

    def _on_clone_finished(self, returncode: int, combined_output: str):
        if self.clone_thread is not None:
            self.clone_thread.wait(5000)
        self._update_state()

        if returncode == 0:
            if combined_output.strip():
                self._dump_to_debug("[BASALT] " + combined_output.strip())
            self._dump_to_debug("[BASALT] " + gettext("msg_basalt_clone_complete")
                                .format(path=self.target_dir))
            # models/ als Symlink aufs geteilte Model-Verzeichnis (bei
            # unbekanntem Verzeichnis hier noch fragen)
            self._ensure_models_symlink(ask=True)
            self._ask_build()
        else:
            error = combined_output.strip() or gettext("msg_build_failed").format(code=returncode)
            self._dump_to_debug("[BASALT] " + error)
            QMessageBox.critical(self, gettext("basalt_result_title"),
                                 gettext("fork_result_error").format(error=error))

    def _do_pull(self):
        if self._pull_thread is not None:
            _disconnect_thread(self._pull_thread)
            if self._pull_thread.isRunning():
                _retire_worker(self._pull_thread)
        self._dump_to_debug("[BASALT] " + gettext("msg_pulling"))
        self._pull_thread = GitPullWorker(str(self.target_dir))
        self._pull_thread.output_signal.connect(
            lambda line: self._dump_to_debug(f"[BASALT] {line}")
        )
        self._pull_thread.finished_signal.connect(self._on_pull_finished)
        self._pull_thread.start()

    def _on_pull_finished(self, returncode: int):
        if self._pull_thread is not None:
            self._pull_thread.wait(5000)
        self._update_state()

        if returncode == 0:
            self._dump_to_debug("[BASALT] " + gettext("msg_pull_complete"))
            # Bei Updates nicht nachfragen — nur setzen, wenn das
            # Model-Verzeichnis schon konfiguriert ist.
            self._ensure_models_symlink(ask=False)
            self._ask_build()
        else:
            self._dump_to_debug("[BASALT] " + gettext("msg_basalt_pull_failed")
                                .format(code=returncode))

    # ---- Build ----

    def _ask_build(self):
        reply = _ask_question(self, gettext("basalt_result_title"),
                              gettext("msg_build_now"))
        if reply:
            self._show_build_group()
            self._build_command = self._ask_build_command()
            if self._build_command:
                self._start_build()
            # Sonst: Build-Gruppe bleibt sichtbar, der User kann mit
            # "Bauen" einen (editierten) Befehl nachziehen.
        else:
            self._update_state()

    def _ask_build_command(self) -> str:
        dialog = QDialog(self)
        dialog.setWindowTitle(gettext("lbl_building"))
        dialog.setMinimumWidth(600)
        layout = QVBoxLayout(dialog)

        hint = QLabel(gettext("msg_enter_build_command"))
        layout.addWidget(hint)

        hint2 = QLabel(gettext("msg_basalt_build_hint"))
        hint2.setWordWrap(True)
        hint2.setStyleSheet("color: #888888; font-size: 9pt;")
        layout.addWidget(hint2)

        text_edit = QTextEdit()
        mono = text_edit.font()
        mono.setFamily("Monospace")
        mono.setPointSize(9)
        text_edit.setFont(mono)
        text_edit.setPlainText(self._config.get("build") or DEFAULT_BASALT_BUILD)
        layout.addWidget(text_edit)

        btn_layout = QHBoxLayout()
        ok_btn = QPushButton(gettext("btn_ok"))
        cancel_btn2 = QPushButton(gettext("btn_cancel"))
        ok_btn.clicked.connect(dialog.accept)
        cancel_btn2.clicked.connect(dialog.reject)
        btn_layout.addWidget(cancel_btn2)
        btn_layout.addWidget(ok_btn)
        layout.addLayout(btn_layout)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            cmd = text_edit.toPlainText().strip()
            if cmd:
                self._config["build"] = cmd
                save_basalt_config(build=cmd)
                return cmd
            return DEFAULT_BASALT_BUILD
        return ""

    def _show_build_group(self):
        self._build_group.setVisible(True)
        self.build_btn.setEnabled(True)
        self.build_cancel_btn.setEnabled(False)
        self.build_status_label.setText("")
        self.build_text.clear()

    def _on_build_clicked(self):
        if not self._build_command:
            self._build_command = self._ask_build_command()
            if not self._build_command:
                return
        self._start_build()

    def _start_build(self):
        if not self.target_dir or not self.target_dir.is_dir():
            QMessageBox.warning(self, gettext("basalt_result_title"),
                                gettext("msg_no_directory_selected"))
            return

        if self.build_thread is not None:
            _disconnect_thread(self.build_thread)
            if self.build_thread.isRunning():
                self.build_thread.cancel()
                _retire_worker(self.build_thread)

        self._build_cancelled = False
        self._build_start_time = time.time()
        self.build_btn.setEnabled(False)
        self.build_cancel_btn.setEnabled(True)
        self.build_status_label.setText(gettext("lbl_building"))
        self.build_text.clear()

        # Kein build_env aus der Config: deren Defaults (CC/CXX=gcc-12) sind
        # für llama.cpp-Forks; Basalt braucht GCC 13+/CUDA 13. Compiler-
        # Overrides gehören bei Bedarf in den (editierbaren) Build-Befehl.
        self.build_thread = BuildWorker(self._build_command, str(self.target_dir), None)
        self.build_thread.output_signal.connect(self._on_build_output)
        self.build_thread.finished_signal.connect(self._on_build_finished)
        self.build_thread.start()

    def _on_build_output(self, line: str):
        error_patterns = ["error", "fatal", "failed", "undefined", "cannot"]
        is_error = any(p in line.lower() for p in error_patterns)
        if is_error:
            self.build_text.append(f'<span style="color: #ff6b6b;">{line}</span>')
        else:
            self.build_text.append(line)
        self.build_text.verticalScrollBar().setValue(
            self.build_text.verticalScrollBar().maximum()
        )
        self._dump_to_debug(f"[BASALT-BUILD] {line}")

    def _on_build_finished(self, returncode: int, summary: str):
        if self.build_thread is not None:
            self.build_thread.wait(5000)
        self.build_thread = None
        self.build_btn.setEnabled(True)
        self.build_cancel_btn.setEnabled(False)
        self.build_status_label.setText(summary)

        if self._build_cancelled:
            return

        elapsed = ""
        if self._build_start_time is not None:
            elapsed = self._format_elapsed(time.time() - self._build_start_time)

        if returncode == 0:
            self._dump_to_debug("[BASALT] " + gettext("msg_build_complete"))
            self._ask_set_path()
            self.close()
            self._show_build_completed(elapsed)
        else:
            self._dump_to_debug("[BASALT] " + summary)
            self._update_state()
            reply = _ask_question(
                self, gettext("basalt_result_title"),
                summary + "\n\n" + gettext("msg_build_retry")
            )
            if reply:
                self._start_build()

    def _cancel_build(self):
        self._build_cancelled = True
        if self.build_thread is not None and self.build_thread.isRunning():
            self.build_thread.cancel()
        self.build_status_label.setText(gettext("status_cancelled"))
        self.build_btn.setEnabled(True)
        self.build_cancel_btn.setEnabled(False)

    # ---- Übernahme: basalt_path + Detected executables + Basalt-Modus ----

    def _ask_set_path(self):
        reply = _ask_question(self, gettext("basalt_result_title"),
                              gettext("msg_basalt_set_path"))
        if not reply:
            return
        self._switch_to_basalt()

    def _switch_to_basalt(self):
        """Die neue Installation im Hauptfenster aktivschalten.

        1. basalt_path + selected_executable in config.json schreiben,
        2. 'Detected executables' neu scannen (find_executables nimmt das
           basalt-Binary aus dem Root auf) und 'basalt' selektieren —
           signal-blockiert, damit on_exe_changed nicht mit einem
           falschen Pfad speichert,
        3. update_engine_param_ui: Labels/Zeilen/Header/Verzeichnis-Feld
           auf Basalt umschalten (is_basalt_model erkennt 'basalt').
        """
        root = str(self.target_dir)
        basalt_bin = str(Path(root) / "bin" / "basalt")
        parent = self.parent()
        self._dump_to_debug(gettext("msg_basalt_basalt_path_set").format(path=root))
        if parent is None:
            return

        if hasattr(parent, "basalt_path"):
            parent.basalt_path = root
        try:
            from core.storage import save_config
            save_config({"basalt_path": root, "selected_executable": basalt_bin})
        except Exception as e:
            self._dump_to_debug(f"[BASALT] save_config fehlgeschlagen: {e}")

        try:
            combo = getattr(parent, "exe_combo", None)
            if combo is not None and hasattr(parent, "find_executables"):
                combo.blockSignals(True)
                try:
                    parent.find_executables()
                    idx = find_exe_by_name(combo, "basalt")
                    if idx >= 0:
                        combo.setCurrentIndex(idx)
                finally:
                    combo.blockSignals(False)
        except Exception as e:
            self._dump_to_debug(f"[BASALT] exe_combo aktualisieren fehlgeschlagen: {e}")

        try:
            from engines.command_builder import update_engine_param_ui
            update_engine_param_ui(parent)
        except Exception:
            pass
        self._dump_to_debug("[BASALT] " + gettext("msg_basalt_mode_switched"))

    # ---- models/ als Symlink auf das geteilte .basalt-Modelle-Verzeichnis ----

    def _ensure_models_symlink(self, ask: bool) -> None:
        """<target>/models als Symlink auf das .basalt-Modelle-Verzeichnis anlegen.

        Mehrere Basalt-Installationen teilen sich ein Model-Verzeichnis —
        keine doppelten Modelldateien auf der Platte. Unbekanntes
        Verzeichnis: fragen (ask=True) oder still überspringen (ask=False).
        Ein echtes models/-Verzeichnis wird nur bei Leere ersetzt; Inhalt
        wird niemals angefasst.
        """
        models_link = self.target_dir / "models"
        if models_link.is_symlink():
            return  # bereits geteilt — nichts zu tun

        models_dir = get_basalt_model_directory(self, ask=ask)
        if not models_dir:
            self._dump_to_debug("[BASALT] " + gettext("msg_basalt_models_symlink_skipped"))
            return

        models_path = Path(models_dir).expanduser()
        try:
            # Model-Verzeichnis anlegen, falls es fehlt — ein hängender
            # Symlink hilft niemandem.
            models_path.mkdir(parents=True, exist_ok=True)
            models_path = models_path.resolve()
            if models_link.exists():
                if any(models_link.iterdir()):
                    self._dump_to_debug(
                        "[BASALT] " + gettext("msg_basalt_models_dir_nonempty"))
                    return
                models_link.rmdir()
            models_link.symlink_to(models_path)
            self._dump_to_debug("[BASALT] " + gettext("msg_basalt_models_symlink")
                                .format(path=models_path))
        except OSError as e:
            self._dump_to_debug(f"[BASALT] models/-Symlink fehlgeschlagen: {e}")

    # ---- Helpers ----

    def _format_elapsed(self, seconds: float) -> str:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    def _show_build_completed(self, elapsed: str):
        QMessageBox.information(
            self, gettext("basalt_result_title"),
            gettext("msg_build_completed").format(elapsed=elapsed)
        )

    def closeEvent(self, event):
        """Laufende Worker kooperativ beenden; nie QThread.terminate().

        Signale werden getrennt, damit ein fertig werdender Worker nicht
        mehr auf geschlossenen Widgets agiert. Läuft ein Worker nach dem
        Cancel weiter (z. B. git clone ohne Cancel-Pfad), wird er geparct
        (Keep-Alive), bis er von selbst fertig ist.
        """
        for attr in ("clone_thread", "_pull_thread", "build_thread"):
            thread = getattr(self, attr, None)
            if thread is None:
                continue
            if thread.isRunning():
                if hasattr(thread, "cancel"):
                    thread.cancel()
                thread.wait(3000)
            _disconnect_thread(thread)
            if thread.isRunning():
                _retire_worker(thread)
            setattr(self, attr, None)
        self._build_cancelled = True
        event.accept()