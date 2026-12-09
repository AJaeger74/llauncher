#!/usr/bin/env python3
"""
gguf_scan_dialog – GGUF Radar Security-Scan für heruntergeladene Modell-Dateien.

Nach einem HF-Download (Trigger in hf_download_dialog.py) wird die neue Datei
im QThread vom vendored gguf_radar-Paket gescannt (gguf-radar 609765d, MIT,
© 2026 @Root0ne): versteckte Payloads, EOF-Overlays, vergiftete Chat-Templates.
Das Ergebnis zeigt ein farbcodiertes Verdict-Dialog:

- CLEAN        grün
- SUSPICIOUS   gelb
- MALICIOUS    rot
- ERROR        lila

dazu Risk-Score, Findings-Liste, "Details kopieren" (Clipboard, LLM-ready)
und für Verdachtsfälle "Datei bereinigen…" (verlustfreier CDR-Rebuild).
"""

import time
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal, Qt, QTimer
from PyQt6.QtGui import QGuiApplication, QFont
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QTextEdit,
    QFileDialog, QMessageBox, QProgressDialog,
)

# Import i18n gettext function
try:
    from i18n import I18nManager
    gettext = I18nManager.get_instance().gettext
except ImportError:
    def gettext(key):
        return key

from gguf_radar import __version__ as RADAR_VERSION, FileScanResult, scan_local_gguf
from gguf_radar.cdr import CDRSanitizationResult, sanitize_gguf_file
from gguf_radar.safe_text import escape_control

# Verdict → Farbe (lesbar auf dunklem und hellem Hintergrund)
VERDICT_COLORS = {
    "CLEAN": "#1e8e3e",
    "SUSPICIOUS": "#9a6700",
    "MALICIOUS": "#c5221f",
    "ERROR": "#7b1fa2",
}
VERDICT_ORDER = {"CLEAN": 0, "ERROR": 1, "SUSPICIOUS": 2, "MALICIOUS": 3}


# ===================================================================
# Report-Format (Clipboard / LLM-ready)
# ===================================================================

def format_scan_details(res: FileScanResult) -> str:
    """Text-Report eines Scan-Ergebnisses, sicher gegen Control-Chars."""
    lines = [f"gguf-radar {RADAR_VERSION} — {escape_control(res.target)}"]
    lines.append(f"Verdict: {res.verdict}")
    meta = []
    if res.gguf_version is not None:
        meta.append(f"GGUF v{res.gguf_version}")
    if res.architecture:
        meta.append(f"arch={escape_control(res.architecture)}")
    if res.file_size is not None:
        meta.append(f"size={res.file_size} bytes")
    if res.alignment is not None:
        meta.append(f"alignment={res.alignment}B")
    if meta:
        lines.append(", ".join(meta))
    if res.error:
        lines.append(f"Error: {escape_control(res.error)}")
    if res.overlay_bytes > 0:
        magic = f", magic={escape_control(', '.join(res.overlay_magic))}" if res.overlay_magic else ""
        lines.append(
            f"Overlay: +{res.overlay_bytes} bytes past expected EOF "
            f"(entropy={res.overlay_entropy:.2f}{magic})"
        )
    if res.slack_nonzero_bytes > 0:
        lines.append(f"Alignment slack: {res.slack_nonzero_bytes} non-zero hidden bytes")
    if res.zero_scale_content:
        lines.append(f"Zero-scale blocks: hidden content ({escape_control(', '.join(res.zero_scale_content))})")
    if res.dead_block_payloads > 0:
        lines.append(f"Zero-scale blocks: {res.dead_block_payloads} block(s) do not look like quantizer output")
    if res.neg_zero_scales > 0:
        lines.append(f"Zero-scale blocks: {res.neg_zero_scales} negative-zero scale(s)")
    if res.duplicate_keys:
        lines.append(f"Duplicate keys: {escape_control(', '.join(res.duplicate_keys))}")
    if res.template_findings:
        lines.append(
            f"Chat template findings (risk={res.template_risk_score}/100, "
            f"sha256={res.template_sha256[:16]}...):"
        )
        for tf in res.template_findings:
            lines.append(f"  - [{tf.severity}] {escape_control(tf.category)}: {escape_control(tf.description)}")
    for anom in res.anomalies:
        # Diese Anomalien stehen schon oben als eigene Zeilen
        if "Trailing EOF overlay" in anom or "Zero-scale blocks" in anom or "Non-zero hidden bytes" in anom:
            continue
        lines.append(f"Anomaly: {escape_control(anom)}")
    return "\n".join(lines)


# ===================================================================
# Worker threads
# ===================================================================

class GgufScanWorker(QThread):
    """Scannt eine Liste von GGUF-Dateien nacheinander im Hintergrund."""

    progress = pyqtSignal(object)      # (file_index, bytes_done, bytes_total)
    file_done = pyqtSignal(object)     # FileScanResult je abgeschlossener Datei
    finished_signal = pyqtSignal(list) # list[FileScanResult]

    def __init__(self, paths, parent=None):
        super().__init__(parent)
        self.paths = [str(p) for p in paths]
        self._cancelled = False
        self.results: list[FileScanResult] = []

    def cancel(self):
        """Stopp zwischen den Dateien anfordern (jederzeit aufrufbar)."""
        self._cancelled = True

    def run(self):
        for i, path in enumerate(self.paths):
            if self._cancelled:
                break

            def _progress(done: int, total: int, i=i):
                self.progress.emit((i, done, total))

            try:
                # Magic-Dispatch: BASALTMF-Container gehen an den
                # basalt_scan, alles andere an den GGUF-Radar (eine
                # falsche Endung aendert nichts — die Magic zaehlt).
                with open(path, "rb") as _pf:
                    _magic = _pf.read(8)
                if _magic == b"BASALTMF":
                    from basalt_scan import scan_basalt_file
                    res = scan_basalt_file(path, progress_cb=_progress)
                else:
                    res = scan_local_gguf(path, progress_cb=_progress)
            except Exception as exc:
                res = FileScanResult(
                    target=path, source_type="local",
                    error=str(exc), verdict="ERROR",
                )
            self.results.append(res)
            self.file_done.emit(res)
        self.finished_signal.emit(self.results)


class GgufSanitizeWorker(QThread):
    """Erzeugt eine verlustfreie, bereinigte Kopie einer GGUF-Datei (CDR).

    `finished_signal` liefert CDRSanitizationResult bei Erfolg oder die
    Exception bei Fehlschlag (die teilweise Kopie wird dann entfernt).
    """

    finished_signal = pyqtSignal(object)

    def __init__(self, src: str, dst: str, parent=None):
        super().__init__(parent)
        self.src = src
        self.dst = dst

    def run(self):
        try:
            self.finished_signal.emit(sanitize_gguf_file(self.src, self.dst))
        except Exception as exc:
            try:
                Path(self.dst).unlink(missing_ok=True)
            except Exception:
                pass
            self.finished_signal.emit(exc)


# ===================================================================
# Verdict-Dialog
# ===================================================================

class GgufScanResultDialog(QDialog):
    """Farbcodiertes Verdict-Dialog mit Findings, Copy-Button und CDR-Reinigung."""

    def __init__(self, parent, results: list[FileScanResult], light_theme: bool = False):
        super().__init__(parent)
        self.results = results
        self.light_theme = light_theme
        self._sanitize_worker = None

        self.setWindowTitle(gettext("scan_dialog_title"))
        self.setMinimumWidth(680)
        self.resize(720, 460)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(16, 16, 16, 16)

        # --- Verdict (gross, farbcodiert, eine Zeile je Datei) ---
        verdict_label = QLabel()
        verdict_label.setWordWrap(True)
        verdict_html = ""
        for res in results:
            color = VERDICT_COLORS.get(res.verdict, "#666")
            name = escape_control(Path(res.target).name)
            desc_key = {
                "CLEAN": "scan_verdict_clean_desc",
                "SUSPICIOUS": "scan_verdict_suspicious_desc",
                "MALICIOUS": "scan_verdict_malicious_desc",
                "ERROR": "scan_verdict_error_desc",
            }.get(res.verdict, "")
            desc = escape_control(gettext(desc_key)) if desc_key else ""
            verdict_html += (
                f'<span style="color:{color}; font-size:18pt; font-weight:bold;">{res.verdict}</span>'
                f"&nbsp;&nbsp;{name}<br>"
                f'<span style="font-size:9pt; color:#888;">{desc}</span><br>'
            )
        verdict_label.setText(verdict_html.rstrip("<br>"))
        layout.addWidget(verdict_label)

        # --- Risk-Score-Zeile ---
        score_lines = []
        for res in results:
            if res.template_findings or res.template_risk_score > 0:
                score_lines.append(
                    f"{Path(res.target).name}: "
                    + gettext("scan_risk_score").format(score=res.template_risk_score)
                )
        if score_lines:
            score_label = QLabel("  |  ".join(score_lines))
            score_label.setStyleSheet("color: #b8860b; font-size: 10pt; font-weight: bold;")
            layout.addWidget(score_label)

        # --- Findings / Details ---
        details_label = QLabel(gettext("scan_details_label"))
        layout.addWidget(details_label)

        self.details_view = QTextEdit()
        self.details_view.setReadOnly(True)
        self.details_view.setMaximumHeight(220)
        font = QFont("Monospace")
        font.setStyleHint(QFont.StyleHint.Monospace)
        font.setPointSize(9)
        self.details_view.setFont(font)
        self.details_view.setPlainText(
            "\n\n".join(format_scan_details(r) for r in results)
            or gettext("scan_no_findings")
        )
        layout.addWidget(self.details_view)

        # --- Buttons ---
        btn_layout = QHBoxLayout()
        self.copy_btn = QPushButton(gettext("btn_copy_details"))
        self.copy_btn.setMinimumHeight(34)
        self.copy_btn.setToolTip(gettext("tooltip_copy_details"))
        self.copy_btn.clicked.connect(self._copy_details)

        self.sanitize_btn = QPushButton(gettext("btn_sanitize"))
        self.sanitize_btn.setMinimumHeight(34)
        self.sanitize_btn.setToolTip(gettext("tooltip_sanitize"))
        self.sanitize_btn.clicked.connect(self._sanitize)

        close_btn = QPushButton(gettext("btn_close"))
        close_btn.setMinimumHeight(34)
        close_btn.clicked.connect(self.accept)

        # CDR-Reinigung nur bei Verdacht/Verdachtsfall auf genau eine Datei
        suspicious = [r for r in results if r.verdict in ("SUSPICIOUS", "MALICIOUS")]
        if len(results) == 1 and suspicious:
            btn_layout.addWidget(self.sanitize_btn)
        else:
            self.sanitize_btn.setVisible(False)

        btn_layout.addStretch()
        btn_layout.addWidget(self.copy_btn)
        btn_layout.addWidget(self.sanitize_btn)
        btn_layout.addWidget(close_btn)
        layout.addLayout(btn_layout)

        self.apply_theme(light_theme)

    # ------------------------------------------------------------------
    def _copy_details(self):
        text = "\n\n".join(format_scan_details(r) for r in self.results)
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        self.copy_btn.setText(gettext("msg_details_copied"))
        QTimer.singleShot(2000, self._restore_copy_label)

    def _restore_copy_label(self):
        if self.isVisible():
            self.copy_btn.setText(gettext("btn_copy_details"))

    # ------------------------------------------------------------------
    def _sanitize(self):
        res = self.results[0]
        src = res.target
        default_name = Path(src).stem + ".clean.gguf"
        dst, _ = QFileDialog.getSaveFileName(
            self, gettext("btn_sanitize"), str(Path(src).with_name(default_name)), "GGUF (*.gguf)"
        )
        if not dst or Path(dst).resolve() == Path(src).resolve():
            return

        prog = QProgressDialog(gettext("msg_sanitize_running"), None, 0, 0, self)
        prog.setWindowTitle(self.windowTitle())
        prog.setWindowModality(Qt.WindowModality.WindowModal)
        prog.setMinimumDuration(0)
        prog.setCancelButton(None)

        worker = GgufSanitizeWorker(src, dst, parent=self)
        self._sanitize_worker = worker
        worker.finished_signal.connect(lambda r: self._on_sanitize_done(prog, r))
        worker.start()
        # Modal halten, bis der Worker fertig ist
        while worker.isRunning():
            QGuiApplication.processEvents()
            time.sleep(0.01)
        self._sanitize_worker = None

    def _on_sanitize_done(self, prog: QProgressDialog, result):
        prog.close()
        if isinstance(result, CDRSanitizationResult):
            QMessageBox.information(
                self, self.windowTitle(),
                gettext("msg_sanitize_done").format(
                    path=result.output_path,
                    reclaimed=f"{result.bytes_reclaimed:,} B",
                ),
            )
        else:
            QMessageBox.critical(
                self, self.windowTitle(),
                gettext("msg_sanitize_failed").format(error=escape_control(str(result))),
            )

    # ------------------------------------------------------------------
    def apply_theme(self, use_light: bool):
        if use_light:
            self.setStyleSheet("""
                QDialog { background-color: #f5f5f5; }
                QLabel { color: #333; }
                QTextEdit { background-color: #fff; border: 1px solid #ccc; color: #222; }
                QPushButton {
                    background-color: #e0e0e0; border: 1px solid #bbb;
                    border-radius: 3px; padding: 6px 12px;
                }
                QPushButton:hover { background-color: #d0d0d0; }
            """)
        else:
            self.setStyleSheet("""
                QDialog { background-color: #1e1e1e; }
                QLabel { color: #ddd; }
                QTextEdit { background-color: #2a2a2a; border: 1px solid #444; color: #ddd; }
                QPushButton {
                    background-color: #3a3a3a; border: 1px solid #555;
                    border-radius: 3px; padding: 6px 12px; color: #ddd;
                }
                QPushButton:hover { background-color: #4a4a4a; }
            """)
