"""Security-Scan für .basalt-Modelldateien: Struktur, Hashes, Template.

Fixturen sind synthetische BASALTMF-Packs in tmp — keine
host-abhaengigen Pfade.

Run: QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest test_basalt_scan
"""
import hashlib
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

MAGIC = b"BASALTMF"
HEADER_FMT = struct.Struct("<8sIIQ40s")
ENTRY_FMT = struct.Struct("<64sQQ32s16s")
HEADER_BYTES = 64 * 1024
ALIGN = 2 * 1024 * 1024


def build_pack(root, sections, *, version=2, file_bytes_override=None,
               tamper=None, truncate=0, append=b"", dirty_slack_at=None):
    """Baut ein (fast) valides BASALTMF-Pack nach root/test.basalt.

    sections: {name: bytes} — Reihenfolge = Section-Table-Reihenfolge.
              Layout wie im echten Format: erste Section bei 2 MiB,
              danach 2-MiB-ausgerichtet, Padding dazwischen null.
    version:    Header-Version (Default 2; Engine liest nur v2).
    file_bytes_override: Header-Wert faelschen (Default: echtes Ende).
    tamper:     Section-Name — deren Daten werden NACH dem Hashen
                mutiert (erzeugt absichtliche SHA-256-Mismatches).
    truncate:   Bytes am Dateiende entfernen (Datei < file_bytes).
    append:     Bytes hinter das letzte Section-Ende (EOF-Overlay).
    dirty_slack_at: Absoluter Datei-Offset — Nonzero-Byte ins Padding.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "test.basalt"

    # Offsets + Hashes aus den (unveraenderten) Daten
    entries = []
    cursor = ALIGN
    for name, data in sections.items():
        entries.append({
            "name": name, "offset": cursor, "size": len(data),
            "sha256": hashlib.sha256(data).digest(),
        })
        cursor = (cursor + len(data) + ALIGN - 1) // ALIGN * ALIGN

    file_bytes = (entries[-1]["offset"] + entries[-1]["size"]
                  if entries else ALIGN)
    if file_bytes_override is not None:
        file_bytes = file_bytes_override

    with open(path, "wb") as f:
        # Header (64 Byte) + Section-Tabelle
        f.write(HEADER_FMT.pack(MAGIC, version, len(entries), file_bytes,
                                b"\x00" * 40))
        f.write(b"".join(
            ENTRY_FMT.pack(e["name"].encode().ljust(64, b"\x00"),
                           e["offset"], e["size"], e["sha256"],
                           b"\x00" * 16)
            for e in entries))
        # Padding bis zur ersten Section (2 MiB)
        f.write(b"\x00" * (ALIGN - f.tell()))
        # Sections + Padding dazwischen (null)
        for e in entries:
            pad = e["offset"] - f.tell()
            if pad > 0:
                f.write(b"\x00" * pad)
            data = sections[e["name"]]
            if tamper == e["name"] and data:
                data = bytes([data[0] ^ 0xFF]) + data[1:]
            f.write(data)
        if append:
            f.write(append)
        if dirty_slack_at is not None:
            f.seek(dirty_slack_at)
            f.write(b"\xde\xad\xbe\xef")
        if truncate:
            f.truncate(f.seek(0, os.SEEK_END) - truncate)
    return path


def _meta_json(**extra):
    m = {"format": "basalt", "version": 2,
         "gguf_kv": {"general.architecture": "test"}}
    m.update(extra)
    return json.dumps(m).encode()


class FixtureTests(unittest.TestCase):
    def test_builder_produces_parseable_pack(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = build_pack(Path(tmp), {
                "meta": _meta_json(),
                "tokenizer/chat_template.jinja": b"{{ messages[0]['content'] }}",
            })
            from basalt_utils import read_basalt_meta
            meta = read_basalt_meta(p)
            self.assertIsNotNone(meta)
            self.assertEqual(meta["format"], "basalt")

    def test_builder_respects_alignment_and_file_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = build_pack(Path(tmp), {"meta": _meta_json(),
                                       "dense": b"\x01" * 5000})
            with open(p, "rb") as f:
                header = f.read(HEADER_FMT.size)
                magic, version, n, file_bytes, _ = HEADER_FMT.unpack(header)
            self.assertEqual(magic, MAGIC)
            self.assertEqual(version, 2)
            self.assertEqual(n, 2)
            # file_bytes = Ende der letzten Section (meta bei 2 MiB,
            # dense bei 4 MiB + 5000)
            self.assertEqual(file_bytes, 2 * ALIGN + 5000)
            self.assertEqual(p.stat().st_size, file_bytes)


if __name__ == '__main__':
    unittest.main()