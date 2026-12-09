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