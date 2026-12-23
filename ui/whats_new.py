#!/usr/bin/env python3
"""
What's New — Startup-Dialog für Neuigkeiten aus NEWS.md.

Beim Start von llauncher wird NEWS.md (Repo-Wurzel) gelesen und der
Abschnitt zur App-Sprache (`## Deutsch` / `## English`) in einem
Fenster angezeigt. Eine Checkbox "Nicht mehr anzeigen" speichert den
SHA-256-Hash der Datei in config.json (`whatsnew_hash`); ändert sich
die Datei, wird die Neuigkeit für alle erneut angezeigt.
"""

import hashlib
import sys
from pathlib import Path

from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
)

from core.i18n import I18nManager
from core.storage import load_config, save_config

# NEWS.md liegt in der Repo-Wurzel (eine Ebene ueber ui/)
NEWS_FILE = Path(__file__).resolve().parent.parent / "NEWS.md"

# Sprach-Code → Heading-Aliasse fuer "## "-Uebereinstimmung
_LANG_ALIASES = {
    "de": ("deutsch", "de", "german"),
    "en": ("english", "en"),
}


def extract_language_section(text: str, lang: str) -> str:
    """Extrahiert den Text eines '## <Sprache>'-Abschnitts.

    Headings werden alias-basiert gematcht ('deutsch'/'de'/'german' -> de,
    'english'/'en' -> en). Hat die gewuenschte Sprache keinen Abschnitt,
    wird der erste Abschnitt verwendet; ohne '## '-Headings der ganze Text.
    """
    sections = []  # Liste aus (heading, [body-zeilen])
    current_heading = None
    current_body = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            if current_heading is not None:
                sections.append((current_heading, current_body))
            current_heading = stripped[3:].strip()
            current_body = []
        elif current_heading is not None:
            current_body.append(line)
    if current_heading is not None:
        sections.append((current_heading, current_body))

    if not sections:
        return text.strip()

    lang_aliases = _LANG_ALIASES.get((lang or "").lower(), ())
    for heading, body in sections:
        heading_l = heading.lower()
        if any(alias in heading_l for alias in lang_aliases):
            return "\n".join(body).strip()
    # Fallback: erster Abschnitt
    return "\n".join(sections[0][1]).strip()


def read_news(lang: str = None) -> str:
    """NEWS.md lesen und den Abschnitt fuer die Sprache liefern.

    Ohne `lang` wird die aktuelle App-Sprache (I18nManager) verwendet.
    Fehlende oder unlesbare Datei ergibt einen leeren String.
    """
    if not NEWS_FILE.exists():
        return ""
    try:
        text = NEWS_FILE.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        sys.stderr.write(f"[whatsnew] cannot read {NEWS_FILE}: {e}\n")
        return ""
    if lang is None:
        lang = I18nManager.get_instance().current_lang
    return extract_language_section(text, lang)


def news_file_hash() -> str:
    """SHA-256 ueber die gesamte NEWS.md (jede Inhaltsaenderung ->
    neuer Hash -> Neuigkeit wird erneut angezeigt)."""
    return hashlib.sha256(NEWS_FILE.read_bytes()).hexdigest()


def is_news_current(config: dict) -> bool:
    """True, wenn der gespeicherte whatsnew_hash zur aktuellen NEWS.md passt."""
    stored = config.get("whatsnew_hash")
    if not stored:
        return False
    try:
        return stored == news_file_hash()
    except OSError:
        return False


class WhatsNewDialog(QDialog):
    """Fenster mit der Neuigkeit + 'Nicht mehr anzeigen'-Checkbox."""

    def __init__(self, parent=None, news_text: str = "", news_hash: str = ""):
        super().__init__(parent)
        self._news_hash = news_hash
        gettext = I18nManager.get_instance().gettext
        self.setWindowTitle(gettext("msg_whatsnew_title"))
        self.resize(560, 420)

        layout = QVBoxLayout(self)
        self.text_edit = QTextEdit()
        self.text_edit.setReadOnly(True)
        self.text_edit.setPlainText(news_text)
        layout.addWidget(self.text_edit)

        self.dont_show_again = QCheckBox(
            gettext("msg_whatsnew_dont_show_again"))
        layout.addWidget(self.dont_show_again)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        ok_btn = QPushButton(gettext("btn_ok"))
        ok_btn.clicked.connect(self._on_ok)
        btn_row.addWidget(ok_btn)
        layout.addLayout(btn_row)

    def _on_ok(self):
        if self.dont_show_again.isChecked():
            try:
                save_config({"whatsnew_hash": self._news_hash})
            except Exception as e:
                sys.stderr.write(
                    f"[whatsnew] config save failed: {e}\n")
        self.accept()


def maybe_show_whats_new(parent=None) -> bool:
    """Neuigkeiten-Dialog zeigen, wenn sich NEWS.md seit dem letzten
    'Nicht mehr anzeigen' geaendert hat.

    Returnt True, wenn der Dialog gezeigt wurde. Wirft niemals — eine
    kaputte NEWS.md oder Config darf den Launcher nicht stoppen.
    """
    try:
        text = read_news()
        if not text.strip():
            return False
        config = load_config()
        if is_news_current(config):
            return False
        digest = news_file_hash()
        dialog = WhatsNewDialog(parent, text, digest)
        dialog.exec()
        return True
    except Exception as e:
        sys.stderr.write(f"[whatsnew] error: {e}\n")
        return False