#!/usr/bin/env python3
"""
gguf_scan_dialog – GGUF Radar Security-Scan für heruntergeladene Modell-Dateien.

Nach einem HF-Download (Trigger in hf_download_dialog.py) wird die neue Datei
im QThread vom vendored gguf_radar-Paket gescannt (gguf-radar v0.2.0 d304306,
MIT, © 2026 @Root0ne): versteckte Payloads, EOF-Overlays, vergiftete
Chat-Templates. Das Ergebnis zeigt ein farbcodiertes Verdict-Dialog:

- CLEAN        grün
- INCOMPLETE   blau   (nichts gefunden, aber Teile ungeprüft)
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
    from core.i18n import I18nManager
    gettext = I18nManager.get_instance().gettext
except ImportError:
    def gettext(key):
        return key

from gguf_radar import __version__ as RADAR_VERSION, FileScanResult, scan_local_gguf
from gguf_radar.cdr import CDRSanitizationResult, sanitize_gguf_file
from gguf_radar.safe_text import escape_control
from engines.basalt_scan import (
    apply_full_verification,
    human_bytes,
    scan_basalt_file,
    verify_basalt_hashes,
)

# Verdict → Farbe (lesbar auf dunklem und hellem Hintergrund)
VERDICT_COLORS = {
    "CLEAN": "#1e8e3e",
    "INCOMPLETE": "#1971c2",
    "SUSPICIOUS": "#9a6700",
    "MALICIOUS": "#c5221f",
    "ERROR": "#7b1fa2",
}
# Reihenfolge wie upstream _combine_verdicts: CLEAN < INCOMPLETE < ERROR <
# SUSPICIOUS < MALICIOUS (für die "schlechtestes Verdict"-Anzeige).
VERDICT_ORDER = {"CLEAN": 0, "INCOMPLETE": 1, "ERROR": 2, "SUSPICIOUS": 3, "MALICIOUS": 4}


# ===================================================================
# Report-Format (Clipboard / LLM-ready)
# ===================================================================

def format_scan_details(res: FileScanResult) -> str:
    """Text-Report eines Scan-Ergebnisses, sicher gegen Control-Chars."""
    facts = getattr(res, "basalt_facts", None)
    if facts:
        lines = [f"basalt_scan — {escape_control(res.target)}"]
    else:
        lines = [f"gguf-radar {RADAR_VERSION} — {escape_control(res.target)}"]
    lines.append(f"Verdict: {res.verdict}")
    if facts:
        # BASALTMF-Report: Container-Fakten statt GGUF-Meta
        size_str = human_bytes(facts.get("file_bytes") or res.file_size or 0)
        lines.append(gettext("scan_basalt_header").format(
            version=facts.get("version", "?"),
            sections=facts.get("sections", 0),
            size=size_str))
        fh = facts.get("full_hash")
        if fh:
            if fh.get("mismatched"):
                lines.append(gettext("scan_basalt_hash_mismatch").format(
                    mismatch=len(fh["mismatched"]),
                    names=escape_control(", ".join(fh["mismatched"]))))
            else:
                lines.append(gettext("scan_basalt_hash_full_ok").format(
                    verified=fh.get("verified", 0),
                    total=fh.get("total", 0)))
        else:
            qm = facts.get("quick_hash_mismatch", 0)
            note = ""
            if qm:
                note = gettext("scan_basalt_hash_quick_mismatch_note").format(
                    mismatch=qm)
            lines.append(gettext("scan_basalt_hash_quick").format(
                checked=facts.get("quick_hash_checked", 0), note=note))
        # Padding-Triage-Details (llauncher-Erweiterung): benannte Luecken
        # mit Nonzero-Anteil, Content-Hint und Stichprobe.
        pads = facts.get("padding_gaps") or []
        if pads:
            lines.append(gettext("scan_basalt_padding_header"))
            for g in pads:
                pct = round(100 * g["nonzero_bytes"] / max(g["size"], 1))
                lines.append(gettext("scan_basalt_padding_gap").format(
                    gap=escape_control(g["gap"]),
                    size=f"{g['size']:,}",
                    nonzero=f"{g['nonzero_bytes']:,}",
                    pct=pct,
                    hint=escape_control(g.get("hint") or "?"),
                    sample=escape_control(g.get("sample") or "")))
        # Template-Headerzeile kommt weiter unten (gemeinsam mit GGUF);
        # ohne Template das benannte Protokoll zeigen (INFO).
        if not (res.template_findings or res.template_risk_score) \
                and facts.get("chat_protocol"):
            lines.append(gettext("scan_basalt_protocol").format(
                protocol=escape_control(facts["chat_protocol"])))
        prov = []
        if facts.get("model_name"):
            prov.append(escape_control(facts["model_name"]))
        if facts.get("sources_count"):
            prov.append(gettext("scan_basalt_sources").format(
                count=facts["sources_count"]))
        if facts.get("license"):
            prov.append(escape_control(facts["license"]))
        if facts.get("converter"):
            prov.append(escape_control(facts["converter"]))
        if prov:
            lines.append(gettext("scan_basalt_provenance").format(
                detail=" | ".join(prov)))
        if res.verdict in ("SUSPICIOUS", "MALICIOUS"):
            lines.append(gettext("scan_basalt_no_sanitize"))
    else:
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
        lines.append(gettext("scan_gguf_error").format(
            text=escape_control(res.error)))
    for nc in getattr(res, "not_checked", []):
        lines.append(gettext("scan_not_checked_line").format(
            part=escape_control(nc.get("part", "?")),
            status=escape_control(nc.get("status", "?")),
            reason=escape_control(nc.get("reason", "")),
        ))
    if res.overlay_bytes > 0:
        magic = f", magic={escape_control(', '.join(res.overlay_magic))}" if res.overlay_magic else ""
        lines.append(gettext("scan_gguf_overlay").format(
            overlay=res.overlay_bytes,
            entropy=f"{res.overlay_entropy:.2f}",
            magic=magic))
    if res.slack_nonzero_bytes > 0:
        lines.append(gettext("scan_gguf_slack").format(
            count=f"{res.slack_nonzero_bytes:,}"))
    if res.zero_scale_content:
        lines.append(gettext("scan_gguf_zero_content").format(
            content=escape_control(", ".join(res.zero_scale_content))))
    if res.dead_block_payloads > 0:
        lines.append(gettext("scan_gguf_zero_payloads").format(
            count=res.dead_block_payloads))
    if res.neg_zero_scales > 0:
        lines.append(gettext("scan_gguf_zero_neg").format(
            count=res.neg_zero_scales))
    if res.duplicate_keys:
        lines.append(gettext("scan_gguf_dup_keys").format(
            keys=escape_control(", ".join(res.duplicate_keys))))
    if res.template_findings:
        lines.append(gettext("scan_gguf_tmpl_findings").format(
            score=res.template_risk_score,
            sha16=res.template_sha256[:16]))
        for tf in res.template_findings:
            lines.append(f"  - [{tf.severity}] {escape_control(tf.category)}: {escape_control(tf.description)}")
    for anom in res.anomalies:
        # Diese Anomalien stehen schon oben als eigene Zeilen
        if "Trailing EOF overlay" in anom or "Zero-scale blocks" in anom or "Non-zero hidden bytes" in anom:
            continue
        lines.append(gettext("scan_gguf_anomaly").format(
            text=escape_control(anom)))
    # --- Quellen-Verifikation + Provenance-Detail (basalt, am Ende) -----
    if facts:
        if facts.get("sources"):
            lines.append(gettext("scan_basalt_sources_header"))
            for s in facts["sources"]:
                lines.append(
                    f"  {escape_control(s['path'])}  "
                    f"{human_bytes(s['size'])}  {s['fingerprint']}")
        if facts.get("config_sha256"):
            lines.append(gettext("scan_basalt_config_sha").format(
                sha=facts["config_sha256"]))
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

class _BasaltFullVerifyWorker(QThread):
    """SHA-256 aller Sections einer .basalt-Datei (on demand).

    Liefert per finished_signal das Verifikations-Dict — oder die
    Exception bei Fehlschlag (Mirror von GgufSanitizeWorker).
    """

    progress = pyqtSignal(int)            # 0-100
    finished_signal = pyqtSignal(object)  # dict | Exception

    def __init__(self, path, parent=None):
        super().__init__(parent)
        self.path = path

    def run(self):
        try:
            def _cb(done, total):
                if total > 0:
                    self.progress.emit(int(done * 100 / total))
            self.finished_signal.emit(
                verify_basalt_hashes(self.path, progress_cb=_cb))
        except Exception as exc:
            self.finished_signal.emit(exc)


class GgufScanResultDialog(QDialog):
    """Farbcodiertes Verdict-Dialog mit Findings, Copy-Button und CDR-Reinigung."""

    def __init__(self, parent, results: list[FileScanResult], light_theme: bool = False):
        super().__init__(parent)
        self.results = results
        self.light_theme = light_theme
        self._sanitize_worker = None
        self._verify_worker = None
        # .basalt-Erkenntnisse? Dann: CDR-Sanitize verstecken (GGUF-only),
        # stattdessen on-demand-Vollverifikation anbieten.
        self._is_basalt = any(getattr(r, "basalt_facts", None) for r in results)

        self.setWindowTitle(gettext("scan_dialog_title"))
        self.setMinimumWidth(680)
        self.resize(720, 460)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(16, 16, 16, 16)

        # --- Verdict (gross, farbcodiert, eine Zeile je Datei) ---
        self.verdict_label = QLabel()
        self.verdict_label.setWordWrap(True)
        layout.addWidget(self.verdict_label)

        # --- Risk-Score-Zeile ---
        self.score_label = QLabel()
        self.score_label.setStyleSheet("color: #b8860b; font-size: 10pt; font-weight: bold;")
        layout.addWidget(self.score_label)

        self._render_verdict()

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

        # CDR-Reinigung nur bei Verdacht/Verdachtsfall auf genau einer
        # GGUF-Datei (.basalt: kein verlustfreier Rebuild moeglich)
        suspicious = [r for r in results if r.verdict in ("SUSPICIOUS", "MALICIOUS")]
        if len(results) == 1 and suspicious and not self._is_basalt:
            btn_layout.addWidget(self.sanitize_btn)
        else:
            self.sanitize_btn.setVisible(False)

        # On-demand-Vollverifikation nur fuer eine .basalt-Datei
        self.full_verify_btn = QPushButton(gettext("btn_full_verify"))
        self.full_verify_btn.setMinimumHeight(34)
        self.full_verify_btn.setToolTip(gettext("tooltip_full_verify"))
        self.full_verify_btn.clicked.connect(self._full_verify)
        if self._is_basalt and len(results) == 1:
            btn_layout.addWidget(self.full_verify_btn)
        else:
            self.full_verify_btn.setVisible(False)

        btn_layout.addStretch()
        btn_layout.addWidget(self.copy_btn)
        btn_layout.addWidget(self.sanitize_btn)
        btn_layout.addWidget(self.full_verify_btn)
        btn_layout.addWidget(close_btn)
        layout.addLayout(btn_layout)

        self.apply_theme(light_theme)

    def _render_verdict(self):
        """Verdict-Label + Risk-Score-Zeile aus self.results zeichnen.

        Als eigene Methode, damit der Full-Verify-Button das Display
        in-place aktualisieren kann, ohne den Dialog neu zu oeffnen.
        """
        verdict_html = ""
        for res in self.results:
            color = VERDICT_COLORS.get(res.verdict, "#666")
            name = escape_control(Path(res.target).name)
            desc_key = {
                "CLEAN": "scan_verdict_clean_desc",
                "INCOMPLETE": "scan_verdict_incomplete_desc",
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
        self.verdict_label.setText(verdict_html.rstrip("<br>"))

        score_lines = []
        for res in self.results:
            if res.template_findings or res.template_risk_score > 0:
                score_lines.append(
                    f"{Path(res.target).name}: "
                    + gettext("scan_risk_score").format(score=res.template_risk_score)
                )
        self.score_label.setText("  |  ".join(score_lines))
        self.score_label.setVisible(bool(score_lines))

    def _full_verify(self):
        """On-demand: SHA-256 aller Sections (liest die ganze Datei)."""
        prog = QProgressDialog(gettext("msg_full_verify_running"), None, 0, 100, self)
        prog.setWindowTitle(self.windowTitle())
        prog.setWindowModality(Qt.WindowModality.WindowModal)
        prog.setMinimumDuration(0)
        prog.setCancelButton(None)

        worker = _BasaltFullVerifyWorker(self.results[0].target, parent=self)
        self._verify_worker = worker

        def _verify_progress(value):
            # Queued-Signale nach Dialog-Zerstörung abfangen (siehe
            # llauncher._run_manual_model_scan.on_progress).
            try:
                prog.setValue(value)
            except RuntimeError:
                pass

        worker.progress.connect(_verify_progress)
        worker.finished_signal.connect(
            lambda r: self._on_full_verify_done(prog, worker, r))
        worker.start()
        # Modal halten, bis der Worker fertig ist (wie beim Sanitize)
        while worker.isRunning():
            QGuiApplication.processEvents()
            time.sleep(0.01)
        self._verify_worker = None
        prog.close()

    def _on_full_verify_done(self, prog: QProgressDialog, worker, result):
        prog.close()
        if isinstance(result, Exception):
            QMessageBox.critical(
                self, self.windowTitle(),
                gettext("msg_full_verify_failed").format(
                    error=escape_control(str(result))),
            )
            return
        res = self.results[0]
        apply_full_verification(res, result)
        self._render_verdict()
        self.details_view.setPlainText(
            "\n\n".join(format_scan_details(r) for r in self.results))
        # Einmal probiert — Button verschwindet, Result steht im Report
        self.full_verify_btn.setVisible(False)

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
