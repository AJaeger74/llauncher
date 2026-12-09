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
"""

import hashlib
import json
import struct
from pathlib import Path
from typing import Callable, Optional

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
            raise ValueError("Datei zu klein für BASALTMF-Header")
        magic, version, n_sections, file_bytes, _ = HEADER_FMT.unpack(header)
        if magic != MAGIC:
            raise ValueError("keine BASALTMF-Magic")
        # Engine liest nur v2; v1-Dateien (Migrationstool) werden mit
        # Notiz gescannt, nicht abgelehnt.
        if version not in (1, 2):
            raise ValueError(f"unbekannte BASALTMF-Version {version}")
        if not (0 < n_sections <= MAX_SECTIONS):
            raise ValueError(f"unplausible Section-Anzahl {n_sections}")
        table = f.read(n_sections * ENTRY_FMT.size)
        if len(table) < n_sections * ENTRY_FMT.size:
            raise ValueError("Section-Tabelle abgeschnitten")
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
            f"SHA-256-Mismatch (volle Prüfung): Section '{name}'")
    res.basalt_facts["full_hash"] = {
        "total": verification.get("total", 0),
        "verified": verification.get("verified", 0),
        "mismatched": list(verification.get("mismatched", [])),
    }
    if verification.get("mismatched"):
        res.verdict = "MALICIOUS"
    return res


# ===================================================================
# Quellen-Verifikation (Provenance)
# ===================================================================
# Der Converter (tools/convert/convert.py, Funktion fingerprint())
# zeichnet pro Quelldatei einen Fingerprint auf:
#   sha256(first 64 MiB || last 64 MiB || size als u64 little-endian)
# — "fast, and enough to tell two files apart". Das ist KEIN Voll-
# hash: identischer Kopf + identisches Ende + gleiche Groesse bei
# unterschiedlicher Mitte kollidieren. Fuer Supply-Chain-Vergleich
# (Pack aus diesen Exakt-Quellen gebaut?) trotzdem brauchbar.

FINGERPRINT_BYTES = 64 << 20


def file_fingerprint(path) -> str:
    """sha256 over the first and last 64 MiB and the size.

    Algorithmus 1:1 aus Basalts tools/convert/convert.py uebernommen.
    """
    size = Path(path).stat().st_size
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(FINGERPRINT_BYTES))
        f.seek(max(0, size - FINGERPRINT_BYTES))
        h.update(f.read(FINGERPRINT_BYTES))
    h.update(struct.pack("<Q", size))
    return h.hexdigest()


def verify_source_fingerprints(sources, sources_dir,
                               progress_cb: Optional[Callable[[int, int], None]] = None):
    """Vergleicht die im Pack aufgezeichneten Quellen-Fingerprints mit
    lokalen Originaldateien (Match per Dateiname).

    sources:        Liste aus meta.sources ({path, size, fingerprint}).
    sources_dir:    Verzeichnis mit den Original-Dateien.
    Liefert {"ok": [namen], "mismatch": [namen], "missing": [namen]}.
    progress_cb mit (file_index, total).
    """
    d = Path(sources_dir)
    ok, mismatch, missing = [], [], []
    total = len(sources)
    for i, src in enumerate(sources):
        name = src.get("path") or ""
        fp = src.get("fingerprint") or ""
        if not name or not fp:
            continue
        local = d / name
        if not local.is_file():
            missing.append(name)
        else:
            try:
                actual = file_fingerprint(local)
            except OSError:
                actual = ""
            if actual == fp:
                ok.append(name)
            else:
                mismatch.append(name)
        if progress_cb:
            progress_cb(i + 1, max(total, 1))
    return {"ok": ok, "mismatch": mismatch, "missing": missing}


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
            f"Datei truncated: {file_size} Bytes vorhanden, "
            f"Header erwartet {file_bytes}")
    elif file_size > file_bytes:
        res.overlay_bytes = file_size - file_bytes
        anomalies.append(
            f"EOF-Overlay: {res.overlay_bytes} Bytes hinter file_bytes "
            f"({file_bytes})")

    # --- Struktur: Alignment, Bounds, Overlaps --------------------------
    prev_end = None
    for sec in sections:
        if sec["offset"] % SECTION_ALIGN:
            anomalies.append(
                f"Section '{sec['name']}' nicht 2-MiB-ausgerichtet")
        if sec["offset"] + sec["size"] > file_bytes:
            anomalies.append(
                f"Section '{sec['name']}' ragt hinter file_bytes "
                f"({file_bytes})")
        elif sec["offset"] + sec["size"] > file_size:
            anomalies.append(
                f"Section '{sec['name']}' ragt hinter das echte "
                f"Dateiende ({file_size})")
        if prev_end is not None and sec["offset"] < prev_end:
            anomalies.append(
                f"Section '{sec['name']}' überlappt die vorherige Section")
        prev_end = max(prev_end or 0, sec["offset"] + sec["size"])

    # --- Slack: Padding zwischen Sections muss null sein -----------------
    # (Format: "the bytes between sections are zero")
    slack_nonzero = 0
    try:
        with open(p, "rb") as f:
            gaps = []
            if sections:
                table_end = (HEADER_FMT.size
                             + len(sections) * ENTRY_FMT.size)
                gaps.append((table_end,
                             min(s["offset"] for s in sections)))
            for i in range(len(sections) - 1):
                gaps.append((sections[i]["offset"] + sections[i]["size"],
                             sections[i + 1]["offset"]))
            for start, end in gaps:
                if end <= start:
                    continue
                f.seek(start)
                data = f.read(end - start)
                slack_nonzero += len(data) - data.count(0)
            # Trailing-Region: Hinter der letzten Section bis file_bytes
            # muss ebenfalls null sein. Sonst schliessen der Overlay-Check
            # (file_bytes mitgeschrieben → file_size == file_bytes) und der
            # Section-Slack-Check (Anhang ist keine Section) — der Anhang
            # wäre unentdeckt. Valide Packs enden exakt am Ende der letzten
            # Section (verifiziert am Qwen4-35B-A3B-Pack).
            if sections and file_size >= file_bytes:
                last_end = max(s["offset"] + s["size"] for s in sections)
                if last_end < file_bytes:
                    f.seek(last_end)
                    data = f.read(file_bytes - last_end)
                    slack_nonzero += len(data) - data.count(0)
    except OSError:
        pass
    res.slack_nonzero_bytes = slack_nonzero
    if slack_nonzero:
        anomalies.append(
            f"{slack_nonzero} Nonzero-Bytes im Padding (zwischen Sections "
            f"oder hinter der letzten Section)")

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
                        f"SHA-256-Mismatch: Section '{sec['name']}'")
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
                anomalies.append("meta-Section enthaelt kein JSON-Objekt")
        except (OSError, ValueError, UnicodeDecodeError):
            anomalies.append("meta-Section nicht lesbar oder ungültiges JSON")
    facts["model_name"] = meta.get("name") or ""
    _lic = meta.get("license")
    if isinstance(_lic, dict):
        facts["license"] = _lic.get("name") or ""
    _srcs = meta.get("sources")
    if isinstance(_srcs, list):
        facts["sources_count"] = len(_srcs)
        # Vollstaendige Liste fuer den Report + Quellen-Verifikation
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
            anomalies.append(f"Chat-Template-Parse-Fehler: {report.parse_error}")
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
    res.basalt_facts = facts
    return res