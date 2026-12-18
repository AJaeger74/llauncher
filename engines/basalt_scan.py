"""llauncher – Security-Scan für .basalt-Modelldateien (BASALTMF-Container).

Gleiches Threat-Model wie der vendored gguf_radar für GGUF: versteckte
Payloads in Slack/EOF-Overlays, vergiftete Chat-Templates, strukturelle
Manipulation — plus das eigene Integritätsformat des .basalt-Containers:
SHA-256 pro Section in der Section-Tabelle (autoritativ:
include/basalt/core/model_format.hpp aus dem Basalt-Repo).

Scantiefe (Entschieden mit Andreas, 2026-12-09):
- Quick-Scan (Default nach Download): Header, Truncation/EOF-Overlay,
  Section-Struktur (Alignment, Bounds, Overlaps), Null-Padding-Check,
  SHA-256 aller Sections bis QUICK_HASH_MAX_BYTES (meta/tokenizer/
  Indizes/Layouts — die Sections mit eingebetteten Strings), Chat-
  Template via gguf_radar analyze_chat_template, Provenance-Zusammen-
  fassung aus dem Meta.
- Volle Verifikation (on demand, Button im Verdict-Dialog):
  verify_basalt_hashes() — SHA-256 ALLER Sections, streamt die ganze
  Datei (34-GB-Pack: grob 10–40 s).

Ergebnis: FileScanResult-kompatibel (Verdict-Dialog, Farbcodierung und
Copy-Button funktionieren unverändert). .basalt-spezifische Fakten
haengen als dynamisches Attribut `basalt_facts` (Dict) am Result —
FileScanResult ist ein Plain-Dataclass ohne __slots__. Das vendored
gguf_radar-Paket bleibt unangetastet.

Verdict-Eskalation des Scanners (nach compute_verdict):
- EOF-Overlay (Bytes hinter file_bytes) → MALICIOUS: das Format
  definiert die exakte Dateigröße, jedes Byte dahinter ist Manipulation
  (strenger als die GGUF-Schwelle).
- SHA-256-Mismatch (Quick oder Voll) → MALICIOUS: verifizierbare
  Manipulation der Section-Daten.
- Truncation → bleibt SUSPICIOUS über die anomaly-Regel (unvollständiger
  Download ist der wahrscheinlichste Fall).
- Padding-Triage (17.12.2026): jede Lücke wird benannt und characterisiert
  (facts["padding_gaps"]: Name, Größe, Nonzero-Anteil, Content-Hint
  json/text/binary, Stichprobe). Reines JSON-Padding — z. B. veraltete
  Meta-Drafts aus dem Build — stuft MALICIOUS auf SUSPICIOUS herab,
  sofern keine anderen harten Funde dagegensprechen. Anlass: der
  Qwen4-35B-A3B-BE-mlfix-v3.2-Pack, dessen hc8→meta-Lücke ein
  Meta-Draft ohne head_lora-Key enthielt.
"""

import hashlib
import json
import struct
from pathlib import Path
from typing import Callable, Optional

from gguf_radar.safe_text import escape_control

try:
    from core.i18n import I18nManager
    gettext = I18nManager.get_instance().gettext
except Exception:
    def gettext(key):
        return key

MAGIC = b"BASALTMF"
HEADER_FMT = struct.Struct("<8sIIQ40s")     # 64 Byte
ENTRY_FMT = struct.Struct("<64sQQ32s16s")   # 128 Byte
HEADER_BYTES = 64 * 1024
SECTION_ALIGN = 2 * 1024 * 1024
MAX_SECTIONS = (HEADER_BYTES - HEADER_FMT.size) // ENTRY_FMT.size  # 511

# Sections bis zu dieser Groesse werden im Quick-Scan per SHA-256 geprueft.
# Im echten Qwen4-35B-A3B-Pack erfassen das alle Text-Sections (max
# 16,1 MB vision/text_vocab); alle Weight-Blobs (ab 44 MB mtp/dense)
# liegen sicher darueber.
QUICK_HASH_MAX_BYTES = 32 * 1024 * 1024

_CHUNK = 4 * 1024 * 1024


def human_bytes(nbytes) -> str:
    """Bytes menschenlesbar (1024er-Basis, wie human_size im HF-Dialog)."""
    try:
        nbytes = abs(int(nbytes))
    except (TypeError, ValueError):
        return "?"
    if nbytes <= 0:
        return "0 B"
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    import math
    exp = min(int(math.log(nbytes, 1024)), len(units) - 1)
    val = nbytes / (1024 ** exp)
    return f"{val:.2f} {units[exp]}"


def parse_basalt_header(path):
    """Header + Section-Tabelle lesen.

    Liefert (version, file_bytes, sections) mit sections = Liste von
    Dicts {name, offset, size, sha256 (32 Bytes)}.
    ValueError bei falscher Magic, unbekannter Version oder
    abgeschnittener/inkonsistenter Tabelle.
    """
    with open(path, "rb") as f:
        header = f.read(HEADER_FMT.size)
        if len(header) < HEADER_FMT.size:
            raise ValueError(gettext("scan_basalt_err_too_small"))
        magic, version, n_sections, file_bytes, _ = HEADER_FMT.unpack(header)
        if magic != MAGIC:
            raise ValueError(gettext("scan_basalt_err_bad_magic"))
        # Engine liest nur v2; v1-Dateien (Migrationstool) werden mit
        # Notiz gescannt, nicht abgelehnt.
        if version not in (1, 2):
            raise ValueError(gettext("scan_basalt_err_bad_version").format(version=version))
        if not (0 < n_sections <= MAX_SECTIONS):
            raise ValueError(gettext("scan_basalt_err_bad_count").format(n_sections=n_sections))
        table = f.read(n_sections * ENTRY_FMT.size)
        if len(table) < n_sections * ENTRY_FMT.size:
            raise ValueError(gettext("scan_basalt_err_table_truncated"))
    sections = []
    for i in range(n_sections):
        name, off, size, sha, _ = ENTRY_FMT.unpack(
            table[i * ENTRY_FMT.size:(i + 1) * ENTRY_FMT.size])
        sections.append({
            "name": name.rstrip(b"\x00").decode("utf-8", "replace"),
            "offset": off, "size": size, "sha256": sha,
        })
    return version, file_bytes, sections


def _sha256_of(f, offset, size):
    """SHA-256 über size Bytes ab offset (streamend, kurze Reads ok)."""
    h = hashlib.sha256()
    f.seek(offset)
    remaining = size
    while remaining > 0:
        chunk = f.read(min(_CHUNK, remaining))
        if not chunk:
            break
        h.update(chunk)
        remaining -= len(chunk)
    return h.digest()


def quick_hash_candidates(sections):
    """Sections, die im Quick-Scan per SHA-256 geprueft werden.

    Schwelle QUICK_HASH_MAX_BYTES: erfasst Text-/Meta-Sections (im echten
    Pack max. 16,1 MB), laesst Weight-Blobs (ab 44 MB) weg — deren
    Pruefung ist die on-demand-Vollverifikation.
    """
    return [s for s in sections if s["size"] <= QUICK_HASH_MAX_BYTES]


def _classify_padding(data: bytes) -> str:
    """Grobes Format-Intent der Nonzero-Inhalte einer Padding-Luecke.

    'json'   — der Nullen-bereinigte Nonzero-Bereich parst als JSON
               (abgeschnitten bei 64 MiB).
    'text'   — >= 90 % der ersten 4096 Nonzero-Bytes sind druckbare
               ASCII-Zeichen (inkl. Tab/CR/LF).
    'binary' — alles andere.
    """
    nz = data.strip(b"\x00")
    if not nz:
        return ""
    try:
        json.loads(nz[:64 * 1024 * 1024])
        return "json"
    except ValueError:
        pass
    probe = nz[:4096]
    printable = sum(1 for b in probe if 32 <= b < 127 or b in (9, 10, 13))
    if printable >= 0.9 * len(probe):
        return "text"
    return "binary"


def _gap_detail(name: str, start: int, data: bytes, nonzero: int) -> dict:
    """Messwert-Eintrag fuer eine Padding-Luecke mit Nonzero-Inhalten.

    llauncher-Erweiterung (17.12.2026): benennt die Luecke und liefert
    Groesse, Nonzero-Anteil, Content-Hint und eine Stichprobe — eine
    nackte Gesamtzahl ohne Ort und Inhalt war bei der Triage kaum
    verwertbar.
    """
    first = next((i for i, b in enumerate(data) if b != 0), None)
    sample = ""
    if first is not None:
        sample = escape_control(data[first:first + 64].decode("utf-8", "replace"))
    return {
        "gap": name,
        "offset": start,
        "size": len(data),
        "nonzero_bytes": nonzero,
        "first_nonzero_offset": None if first is None else start + first,
        "hint": _classify_padding(data),
        "sample": sample,
    }


def verify_basalt_hashes(path, progress_cb: Optional[Callable[[int, int], None]] = None):
    """SHA-256 ALLER Sections (streamt die ganze Datei) — on demand.

    Liefert {"total", "verified", "mismatched": [namen], "bytes"}.
    progress_cb mit (bytes_done, bytes_total) ueber die Section-Daten.
    """
    _version, _file_bytes, sections = parse_basalt_header(path)
    verified, mismatched, skipped, done = 0, [], 0, 0
    file_size = Path(path).stat().st_size
    total = sum(s["size"] for s in sections)
    with open(path, "rb") as f:
        for sec in sections:
            if sec["offset"] + sec["size"] > file_size:
                # Ragt hinter das echte Dateiende — Struktur-Check meldet
                # das bereits; hier zaehlen wir es nur skip.
                skipped += 1
                continue
            if _sha256_of(f, sec["offset"], sec["size"]) != sec["sha256"]:
                mismatched.append(sec["name"])
            else:
                verified += 1
            done += sec["size"]
            if progress_cb:
                progress_cb(done, max(total, 1))
    return {"total": len(sections), "verified": verified,
            "mismatched": mismatched, "skipped": skipped, "bytes": done}


def apply_full_verification(res, verification):
    """Vollpruef-Ergebnis in ein (Quick-)Result einarbeiten (in place).

    Escaliert auf MALICIOUS bei Mismatch — die anomaly-Regel von
    compute_verdict gaebe nur SUSPICIOUS.
    """
    for name in verification.get("mismatched", []):
        res.anomalies.append(
            gettext("scan_basalt_hash_mismatch_full").format(name=name))
    res.basalt_facts["full_hash"] = {
        "total": verification.get("total", 0),
        "verified": verification.get("verified", 0),
        "mismatched": list(verification.get("mismatched", [])),
    }
    if verification.get("mismatched"):
        res.verdict = "MALICIOUS"
    return res


def scan_basalt_file(path, progress_cb: Optional[Callable[[int, int], None]] = None):
    """Quick-Scan eines .basalt-Packs (Struktur + Text-Sections + Template).

    Rueckgabe: FileScanResult-kompatibel; .basalt-Fakten als
    dynamisches Attribut res.basalt_facts (Dict). progress_cb wird mit
    (bytes_done, bytes_total) des geplanten Lesepfads aufgerufen.
    """
    from gguf_radar import FileScanResult, compute_verdict

    p = Path(path)
    res = FileScanResult(target=str(p), source_type="basalt-local")
    try:
        version, file_bytes, sections = parse_basalt_header(p)
    except (OSError, ValueError) as exc:
        res.error = str(exc)
        res.verdict = "ERROR"
        return res

    file_size = p.stat().st_size
    res.file_size = file_size
    anomalies = res.anomalies
    facts = {"version": version, "sections": len(sections),
             "file_bytes": file_bytes}

    # --- Truncation / EOF-Overlay --------------------------------------
    if file_size < file_bytes:
        anomalies.append(
            gettext("scan_basalt_truncated").format(
                file_size=file_size, file_bytes=file_bytes))
    elif file_size > file_bytes:
        res.overlay_bytes = file_size - file_bytes
        anomalies.append(
            gettext("scan_basalt_eof_overlay").format(
                overlay=res.overlay_bytes, file_bytes=file_bytes))

    # --- Struktur: Alignment, Bounds, Overlaps --------------------------
    prev_end = None
    for sec in sections:
        if sec["offset"] % SECTION_ALIGN:
            anomalies.append(
                gettext("scan_basalt_not_aligned").format(name=sec["name"]))
        if sec["offset"] + sec["size"] > file_bytes:
            anomalies.append(
                gettext("scan_basalt_past_file_bytes").format(
                    name=sec["name"], file_bytes=file_bytes))
        elif sec["offset"] + sec["size"] > file_size:
            anomalies.append(
                gettext("scan_basalt_past_eof").format(
                    name=sec["name"], file_size=file_size))
        if prev_end is not None and sec["offset"] < prev_end:
            anomalies.append(
                gettext("scan_basalt_overlap").format(name=sec["name"]))
        prev_end = max(prev_end or 0, sec["offset"] + sec["size"])

    # --- Slack: Padding zwischen Sections muss null sein -----------------
    # (Format: "the bytes between sections are zero")
    # llauncher-Erweiterung (17.12.2026): jede Luecke benennen, vermessen
    # und characterisieren — Details haengen als facts["padding_gaps"] am
    # Result und landen im Scan-Report.
    slack_nonzero = 0
    gap_details: list = []
    try:
        with open(p, "rb") as f:
            gaps = []
            if sections:
                table_end = (HEADER_FMT.size
                             + len(sections) * ENTRY_FMT.size)
                gaps.append((gettext("scan_basalt_gap_table").format(
                                 first=sections[0]["name"]),
                             table_end,
                             min(s["offset"] for s in sections)))
                for i in range(len(sections) - 1):
                    gaps.append((
                        f"{sections[i]['name']} -> {sections[i + 1]['name']}",
                        sections[i]["offset"] + sections[i]["size"],
                        sections[i + 1]["offset"]))
                last_end = max(s["offset"] + s["size"] for s in sections)
                if file_size >= file_bytes and last_end < file_bytes:
                    # Trailing-Region: Hinter der letzten Section bis
                    # file_bytes muss ebenfalls null sein. Sonst
                    # schliessen der Overlay-Check (file_bytes
                    # mitgeschrieben -> file_size == file_bytes) und der
                    # Section-Slack-Check (Anhang ist keine Section) —
                    # der Anhang waere unentdeckt. Valide Packs enden
                    # exakt am Ende der letzten Section (verifiziert am
                    # Qwen4-35B-A3B-Pack).
                    gaps.append((gettext("scan_basalt_gap_trailing"),
                                 last_end, file_bytes))
            for name, start, end in gaps:
                if end <= start:
                    continue
                f.seek(start)
                data = f.read(end - start)
                nz = sum(1 for b in data if b != 0)
                slack_nonzero += nz
                if nz:
                    gap_details.append(_gap_detail(name, start, data, nz))
    except OSError:
        pass
    facts["padding_gaps"] = gap_details
    res.slack_nonzero_bytes = slack_nonzero
    if slack_nonzero:
        worst = max(gap_details, key=lambda g: g["nonzero_bytes"])
        pct = round(100 * worst["nonzero_bytes"] / max(worst["size"], 1))
        anomalies.append(
            gettext("scan_basalt_padding_anomaly").format(
                count=f"{slack_nonzero:,}", gap=worst["gap"],
                size=f"{worst['size']:,}", pct=pct,
                hint=worst["hint"] or "?"))

    # --- Quick-Hashes: Sections bis QUICK_HASH_MAX_BYTES ----------------
    # (Weight-Blobs laesst der Quick-Scan; Vollpruefung ist on demand)
    quick_sections = quick_hash_candidates(sections)
    quick_checked = quick_mismatch = 0
    quick_done = 0
    quick_total = sum(s["size"] for s in quick_sections)
    try:
        with open(p, "rb") as f:
            for sec in quick_sections:
                # Sections, die hinter das echte Dateiende ragen, sind
                # bereits als Struktur-Anomalie gemeldet — nicht doppelt
                # als Hash-Mismatch werten (sonst zaehlt eine
                # truncated Datei als Manipulation).
                if sec["offset"] + sec["size"] > file_size:
                    continue
                quick_checked += 1
                if _sha256_of(f, sec["offset"], sec["size"]) != sec["sha256"]:
                    quick_mismatch += 1
                    anomalies.append(
                        gettext("scan_basalt_hash_mismatch_section").format(
                            name=sec["name"]))
                quick_done += sec["size"]
                if progress_cb:
                    progress_cb(quick_done, max(quick_total, 1))
    except OSError:
        pass
    facts["quick_hash_checked"] = quick_checked
    facts["quick_hash_mismatch"] = quick_mismatch

    # --- Meta-Section (Provenance, License, gguf_kv) ---------------------
    meta_sec = next((s for s in sections if s["name"] == "meta"), None)
    meta = {}
    if meta_sec:
        try:
            with open(p, "rb") as f:
                f.seek(meta_sec["offset"])
                raw = f.read(meta_sec["size"])
            parsed = json.loads(raw.decode("utf-8"))
            if isinstance(parsed, dict):
                meta = parsed
            else:
                anomalies.append(gettext("scan_basalt_meta_not_json"))
        except (OSError, ValueError, UnicodeDecodeError):
            anomalies.append(gettext("scan_basalt_meta_unreadable"))
    facts["model_name"] = meta.get("name") or ""
    _lic = meta.get("license")
    if isinstance(_lic, dict):
        facts["license"] = _lic.get("name") or ""
    _srcs = meta.get("sources")
    if isinstance(_srcs, list):
        facts["sources_count"] = len(_srcs)
        # Vollstaendige Liste fuer den Provenance-Abschnitt im Report
        facts["sources"] = [
            {"path": s.get("path") or "",
             "size": s.get("size") or 0,
             "fingerprint": s.get(
                 "fingerprint_sha256_first_last_64mib_and_size") or ""}
            for s in _srcs if isinstance(s, dict)
        ]
    _ckpt = meta.get("checkpoint")
    if isinstance(_ckpt, dict) and _ckpt.get("config_sha256"):
        facts["config_sha256"] = _ckpt["config_sha256"]
    _conv = meta.get("converter")
    if isinstance(_conv, dict):
        facts["converter"] = _conv.get("tool") or ""

    # --- Chat-Template ----------------------------------------------------
    # Quelle prior: Section tokenizer/chat_template.jinja, dann
    # gguf_kv.tokenizer.chat_template. Beides fehlt (z. B. Qwen4-Pack
    # mit tokenizer.chat_protocol='qwen4'): Protokoll-Name als INFO —
    # keine anomaly, sonst waer jeder solche Pack SUSPICIOUS.
    _kv = meta.get("gguf_kv")
    gguf_kv: dict = _kv if isinstance(_kv, dict) else {}
    template, source = None, None
    tmpl_sec = next((s for s in sections
                     if s["name"] == "tokenizer/chat_template.jinja"), None)
    if tmpl_sec:
        try:
            with open(p, "rb") as f:
                f.seek(tmpl_sec["offset"])
                template = f.read(tmpl_sec["size"]).decode("utf-8", "replace")
            source = "section"
        except OSError:
            pass
    if template is None:
        kv_tmpl = gguf_kv.get("tokenizer.chat_template")
        if isinstance(kv_tmpl, str) and kv_tmpl:
            template, source = kv_tmpl, "gguf_kv"

    if template is not None:
        from gguf_radar import analyze_chat_template
        report = analyze_chat_template(template)
        res.template_risk_score = report.risk_score
        res.template_sha256 = report.sha256
        res.template_findings = list(report.findings)
        if report.parse_error:
            anomalies.append(gettext("scan_basalt_template_parse_error").format(error=report.parse_error))
        facts["template_source"] = source
        facts["template_chars"] = report.char_length
    else:
        protocol = gguf_kv.get("tokenizer.chat_protocol")
        if isinstance(protocol, str) and protocol:
            facts["chat_protocol"] = protocol

    res.bytes_inspected = HEADER_BYTES + quick_done
    if progress_cb:
        progress_cb(res.bytes_inspected, max(file_size, 1))

    res.verdict = compute_verdict(res)
    # Scanner-Eskalationen: verifizierbare Manipulation ist hoeher zu
    # gewichten als die anomaly-Regel (die gaebe nur SUSPICIOUS).
    if quick_mismatch or res.overlay_bytes > 0:
        res.verdict = "MALICIOUS"
    # Padding-Triage: reines JSON-Padding (gutartige Build-Restlinge,
    # z. B. veraltete Meta-Drafts) soll nicht automatisch MALICIOUS
    # bedeuten — herabstufen auf SUSPICIOUS, sofern keine anderen
    # harten Funde dagegensprechen.
    if (res.verdict == "MALICIOUS" and slack_nonzero and gap_details
            and all(g["hint"] == "json" for g in gap_details)
            and not quick_mismatch and res.overlay_bytes == 0
            and not res.zero_scale_content
            and "CRITICAL" not in {f.severity for f in res.template_findings}):
        res.verdict = "SUSPICIOUS"
        facts["padding_benign_json"] = True
        anomalies.append(gettext("scan_basalt_padding_benign"))
    res.basalt_facts = facts
    return res