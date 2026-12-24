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

from PyQt6.QtCore import QEvent, QObject, Qt, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
)

from core.i18n import I18nManager
from core.markdown_render import markdown_to_html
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


class _LinkClickFilter(QObject):
    """Oeffnet anklickbare Links bei Klick im Default-Browser.

    Unabhaengig vom PyQt6-Build: faengt Press/Release auf einem
    <a href>-Link ab und ruft QDesktopServices.openUrl auf (das
    oeffnet den System-Default-Browser). Press und Release werden
    verschluckt, damit Qt — je nach Build — nicht zusaetzlich
    reagiert (keine doppelte Oeffnung).

    Zusaetzlich wird der Cursor bei MouseMove umgeschaltet:
    Pointing-Hand ueber Links, I-Beam ueber normalem Text — damit
    der Link auch optisch als klickbar erkennbar ist.
    """

    def __init__(self, text_edit, parent=None):
        super().__init__(parent)
        self._text_edit = text_edit

    def eventFilter(self, watched, event):
        et = event.type()
        if et == QEvent.Type.MouseMove:
            url = self._text_edit.anchorAt(event.pos())
            if url:
                watched.setCursor(Qt.CursorShape.PointingHandCursor)
            else:
                watched.setCursor(Qt.CursorShape.IBeamCursor)
            return False  # Ereignis durchlassen (internes Handling)
        if et not in (QEvent.Type.MouseButtonPress,
                      QEvent.Type.MouseButtonRelease):
            return False
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        url = self._text_edit.anchorAt(event.pos())
        if not url:
            return False
        if et == QEvent.Type.MouseButtonRelease:
            QDesktopServices.openUrl(QUrl(url))
        return True  # Ereignis verschlucken: keine Doppel-Oeffnung


def enable_external_links(text_edit) -> None:
    """Links in einem QTextEdit klickbar machen und im Default-Browser oeffnen.

    Drei Schritte:
    1. LinksAccessibleByMouse zu den Interaktions-Flags ergaenzen —
       ohne das Flag bleibt der Cursor ueber Links als I-Beam stehen
       und ein Klick waere nur Textauswahl. Bestehende Flags
       (z.B. TextSelectableByMouse) bleiben erhalten.
    2. openExternalLinks setzen — best effort ueber typisierten
       Accessor oder Property-System (manche PyQt6-Builds exponieren
       den Accessor nicht).
    3. EventFilter auf dem Viewport: Klick auf einen Link oeffnet
       ihn per QDesktopServices.openUrl im System-Default-Browser —
       funktioniert unabhaengig davon, ob der Build openExternalLinks
       unterstuetzt.
    """
    flags = text_edit.textInteractionFlags()
    text_edit.setTextInteractionFlags(
        flags | Qt.TextInteractionFlag.LinksAccessibleByMouse)
    if hasattr(text_edit, "setOpenExternalLinks"):
        text_edit.setOpenExternalLinks(True)
    else:
        text_edit.setProperty("openExternalLinks", True)
    filt = _LinkClickFilter(text_edit, parent=text_edit)
    text_edit.viewport().installEventFilter(filt)
    # Referenz halten, damit der Filter nicht eingesammelt wird
    text_edit._link_click_filter = filt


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
        # Markdown-Markup parsen: **fett**, *kursiv*, `code`,
        # [Links](url) und nackte URLs werden als HTML gerendert —
        # Links sind im QTextEdit anklickbar.
        self.text_edit.setHtml(markdown_to_html(news_text))
        # Klick auf einen Link oeffnet ihn im Default-Browser.
        enable_external_links(self.text_edit)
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