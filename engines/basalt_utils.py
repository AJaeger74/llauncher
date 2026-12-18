"""llauncher – Utilities für das Auslesen von .basalt-Modell-Dateien.

Basalt-Modelle (.basalt) sind keine GGUF-Dateien, haben aber einen eigenen
Container mit Metadaten (Format dokumentiert in Basalts docs/model-file.md
und tools/model_file.py der Basalt-Distribution):

  * 64-KiB-Header: Magic b"BASALTMF" (8s), Version u32 (2),
    Anzahl Sections u32, Gesamtgröße u64, 40 Byte Reserve
    — struct "<8sIIQ40s" (64 Byte)
  * Section-Tabelle ab Offset 64: bis zu 511 Einträge à
    struct "<64sQQ32s16s" (Name, Offset, Größe, sha256, Reserve)
  * Sections sind 2-MiB-ausgerichtet, Offsets sind absolute Datei-Offsets

Die "meta"-Section enthält JSON mit u.a. "gguf_kv" — den GGUF-Metadaten
des Modells. Darin liegt die Kontextlänge unter "<arch>.context_length"
(z. B. "deepseek41.context_length"); genau diese Keys liest die Engine
beim Start. Damit können die Slider-Maxima für -c und -n bei Basalt-
Modellen auf die echte (trainierte) Kontextlänge gesetzt werden statt
auf den statischen 8192-Cap aus params.py.
"""

import json
import struct
from pathlib import Path
from typing import Optional, Union

MAGIC = b"BASALTMF"
HEADER_FMT = struct.Struct("<8sIIQ40s")   # 64 Byte
ENTRY_FMT = struct.Struct("<64sQQ32s16s") # 128 Byte
HEADER_BYTES = 64 * 1024
_MAX_SECTIONS = (HEADER_BYTES - HEADER_FMT.size) // ENTRY_FMT.size  # 511

# Gleicher Sinnbereich wie read_gguf_context_length() in gguf_utils.py
_MIN_CTX = 1024
_MAX_CTX = 10_000_000


def read_basalt_meta(path: Union[str, Path]) -> Optional[dict]:
    """Lese die "meta"-Section einer .basalt-Datei und gebe das JSON zurück.

    None bei: falscher Magic, unbekannter Version, fehlender/leerer
    meta-Section, unlesbarer oder ungültiger Datei.
    """
    try:
        with open(path, "rb") as f:
            header = f.read(HEADER_FMT.size)
            if len(header) < HEADER_FMT.size:
                return None
            magic, version, n_sections, _file_bytes, _reserved = HEADER_FMT.unpack(header)
            if magic != MAGIC:
                return None
            # Engine liest v2; v1-Dateien haben dasselbe Header-Layout
            # (Migrationstool), wir lesen beide.
            if version not in (1, 2):
                return None
            if not (0 < n_sections <= _MAX_SECTIONS):
                return None

            table = f.read(n_sections * ENTRY_FMT.size)
            meta_offset = None
            meta_size = None
            for i in range(n_sections):
                chunk = table[i * ENTRY_FMT.size:(i + 1) * ENTRY_FMT.size]
                if len(chunk) < ENTRY_FMT.size:
                    break
                name, offset, size, _sha256, _reserved = ENTRY_FMT.unpack(chunk)
                if name.rstrip(b"\x00") == b"meta":
                    meta_offset, meta_size = offset, size
                    break

            if meta_offset is None or not meta_size or meta_size <= 0:
                return None

            f.seek(meta_offset)
            raw = f.read(meta_size)
        if len(raw) < meta_size:
            return None
        meta = json.loads(raw.decode("utf-8"))
        return meta if isinstance(meta, dict) else None
    except (OSError, ValueError, struct.error, UnicodeDecodeError):
        return None


def _coerce_int(value) -> Optional[int]:
    """JSON-Wert (Zahl oder Strings wie "262144") robust zu int machen."""
    try:
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(value)
        if isinstance(value, str):
            return int(value.strip())
    except (TypeError, ValueError):
        return None
    return None


def _in_range(value: Optional[int]) -> Optional[int]:
    if value is None:
        return None
    if _MIN_CTX <= value <= _MAX_CTX:
        return value
    return None


def read_basalt_context_length(path: Union[str, Path]) -> Optional[int]:
    """Echte (trainierte) Kontextlänge eines .basalt-Packs aus der meta-Section.

    Key-Priorität (gleiche Konvention wie GGUF und die Basalt-Engine):
      1. "<general.architecture>.context_length" (z. B. deepseek41.context_length)
      2. "general.context_length"
      3. "context_length"
      4. beliebiger "<prefix>.context_length"-Key (Fallback)
      5. "context_length" auf Meta-Top-Level (some packs)

    rope.scaling.original_context_length wird bewusst NICHT verwendet — das
    ist die Basiskontext-Größe eines Yarn-Modells, nicht das Maximum.

    None wenn die Datei kein BASALTMF-Container ist, keine meta-Section
    hat oder keine plausiblen Kontext-Keys enthält.
    """
    meta = read_basalt_meta(path)
    if meta is None:
        return None

    gguf_kv = meta.get("gguf_kv")
    if isinstance(gguf_kv, dict):
        arch = gguf_kv.get("general.architecture")
        candidates = []
        if isinstance(arch, str) and arch.strip():
            candidates.append(f"{arch.strip()}.context_length")
        candidates.extend(["general.context_length", "context_length"])

        for key in candidates:
            val = _in_range(_coerce_int(gguf_kv.get(key)))
            if val is not None:
                return val

        # Fallback: beliebiger "<prefix>.context_length"-Key.
        # rope-/original-Keys ausschließen (siehe Docstring).
        for key, value in gguf_kv.items():
            if not isinstance(key, str) or not key.endswith(".context_length"):
                continue
            if key.startswith("rope.") or "original" in key:
                continue
            val = _in_range(_coerce_int(value))
            if val is not None:
                return val

    # Letzter Fallback: context_length direkt auf Meta-Top-Level
    return _in_range(_coerce_int(meta.get("context_length")))


def read_model_context_length(path: Union[str, Path]) -> Optional[int]:
    """Kontextlänge nach Datei-Magic dispatchen: GGUF oder BASALTMF.

    Zentraler Einstieg für alle Stellen, die zu einem beliebigen Modell
    die Kontextlänge brauchen (Modell-Auswahl, Preset-Load).
    """
    try:
        with open(path, "rb") as f:
            magic = f.read(8)
    except OSError:
        return None

    if magic[:4] == b"GGUF":
        from engines.gguf_utils import read_gguf_context_length
        return read_gguf_context_length(str(path))
    if magic == MAGIC:
        return read_basalt_context_length(path)
    return None