#!/usr/bin/env python3
"""Tests fuer das Auslesen der echten Kontextlaenge aus .basalt-Modellen.

Hintergrund: .basalt-Packs sind keine GGUF-Dateien, haben aber einen
BASALTMF-Container (64-KiB-Header + Section-Tabelle + 2-MiB-ausgerichtete
Sections). Die "meta"-Section ist JSON mit "gguf_kv" — den GGUF-Metadaten,
inkl. "<arch>.context_length". Damit koennen die Slider-Maxima fuer -c und
-n auf die echte (trainierte) Kontextlaenge gesetzt werden statt auf den
statischen 8192-Cap aus params.py.

Die Tests bauen synthetische .basalt-Dateien nach dem dokumentierten Format
(basalt-analysis/.../tools/model_file.py, docs/model-file.md) — es gibt auf
diesem Host keine echten Packs.

Run: python3 test_basalt_context.py
"""

import sys
from pathlib import Path

# Make repo-root modules importable when tests run from tests/ directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json
import os
import struct
import sys
import tempfile
import types
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

from engines.basalt_utils import (
    read_basalt_context_length,
    read_basalt_meta,
    read_model_context_length,
)

# ── Synthetischer .basalt-Builder (formatgetreu, minimal) ─────────────────

MAGIC = b"BASALTMF"
HEADER = struct.Struct("<8sIIQ40s")    # 64 Byte
ENTRY = struct.Struct("<64sQQ32s16s")  # 128 Byte
HEADER_BYTES = 64 * 1024
ALIGN = 2 * 1024 * 1024


def build_basalt(gguf_kv=None, *, version=2, section_names=("meta",),
                 meta_bytes_override=None, extra_meta=None):
    """Minimale, formatgetreue .basalt-Datei bauen.

    Header (64 KiB) mit Section-Tabelle ab Offset 64; Sections starten bei
    Offset 2 MiB (align(64 KiB) auf 2 MiB). Nur die meta-Section wird
    befuellt (bei section_names=("meta",)).
    """
    if meta_bytes_override is not None:
        meta_bytes = meta_bytes_override
    else:
        meta = {"name": "TestPack"}
        if gguf_kv is not None:
            meta["gguf_kv"] = gguf_kv
        if extra_meta:
            meta.update(extra_meta)
        meta_bytes = json.dumps(meta).encode("utf-8")

    sizes = {name: (len(meta_bytes) if name == "meta" else 0)
             for name in section_names}
    offsets = []
    cursor = ALIGN
    for name in section_names:
        offsets.append(cursor)
        cursor += max(sizes[name], 0)
        cursor = ((cursor + ALIGN - 1) // ALIGN) * ALIGN  # naechste Ausrichtung

    file_bytes = (offsets[-1] + sizes[section_names[-1]]) if section_names else HEADER_BYTES

    header = bytearray(HEADER_BYTES)
    header[0:HEADER.size] = HEADER.pack(
        MAGIC, version, len(section_names), file_bytes, b"\x00" * 40)
    pos = HEADER.size
    for name, off in zip(section_names, offsets):
        header[pos:pos + ENTRY.size] = ENTRY.pack(
            name.encode("utf-8")[:64].ljust(64, b"\x00"),
            off, sizes[name], b"\x00" * 32, b"\x00" * 16)
        pos += ENTRY.size

    data = bytearray(header)
    data.extend(b"\x00" * (ALIGN - HEADER_BYTES))  # Padding bis 2-MiB-Grenze
    data.extend(meta_bytes)
    return bytes(data)


def write_tmp(data, name="TestPack.basalt"):
    fd, path = tempfile.mkstemp(suffix=".basalt")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return Path(path)


# ── read_basalt_context_length: Key-Prioritaeten ──────────────────────────

def test_arch_key_deepseek41():
    p = write_tmp(build_basalt({"general.architecture": "deepseek41",
                                "deepseek41.context_length": 1048576}))
    try:
        assert read_basalt_context_length(p) == 1048576
    finally:
        p.unlink()


def test_arch_key_qwen4exp():
    p = write_tmp(build_basalt({"general.architecture": "qwen4exp",
                                "qwen4exp.context_length": 262144}))
    try:
        assert read_basalt_context_length(p) == 262144
    finally:
        p.unlink()


def test_general_key():
    p = write_tmp(build_basalt({"general.context_length": 32768}))
    try:
        assert read_basalt_context_length(p) == 32768
    finally:
        p.unlink()


def test_plain_key():
    p = write_tmp(build_basalt({"context_length": 16384}))
    try:
        assert read_basalt_context_length(p) == 16384
    finally:
        p.unlink()


def test_arch_key_wins_over_general():
    p = write_tmp(build_basalt({"general.architecture": "qwen35",
                                "qwen35.context_length": 262144,
                                "general.context_length": 4096}))
    try:
        assert read_basalt_context_length(p) == 262144
    finally:
        p.unlink()


def test_rope_original_excluded():
    # rope.scaling.original_context_length ist die Yarn-Basiskontextgroesse,
    # nicht das Maximum — darf nicht als Kontextlaenge durchgehen
    p = write_tmp(build_basalt({"general.architecture": "qwen38",
                                "rope.scaling.original_context_length": 4096,
                                "rope.scaling.factor": 4.0}))
    try:
        assert read_basalt_context_length(p) is None
    finally:
        p.unlink()


def test_generic_arch_fallback():
    # Unbekannter Arch-Key: Fallback auf beliebigen *.context_length
    p = write_tmp(build_basalt({"general.architecture": "somebrandnew",
                                "somebrandnew.context_length": 65536}))
    try:
        assert read_basalt_context_length(p) == 65536
    finally:
        p.unlink()


def test_string_value_coerced():
    p = write_tmp(build_basalt({"qwen4exp.context_length": "262144"}))
    try:
        assert read_basalt_context_length(p) == 262144
    finally:
        p.unlink()


def test_out_of_range_rejected():
    p = write_tmp(build_basalt({"qwen4exp.context_length": 99}))
    try:
        assert read_basalt_context_length(p) is None
    finally:
        p.unlink()


def test_top_level_fallback():
    # Kein gguf_kv, aber context_length auf Meta-Top-Level
    p = write_tmp(build_basalt(None, extra_meta={"context_length": 8192}))
    try:
        assert read_basalt_context_length(p) == 8192
    finally:
        p.unlink()


# ── read_basalt_context_length: Fehlerfaelle ──────────────────────────────

def test_not_basalt():
    p = write_tmp(b"this is not a basalt file at all, just text")
    try:
        assert read_basalt_context_length(p) is None
        assert read_basalt_meta(p) is None
    finally:
        p.unlink()


def test_truncated_header():
    p = write_tmp(build_basalt()[:32])
    try:
        assert read_basalt_context_length(p) is None
    finally:
        p.unlink()


def test_missing_meta_section():
    # Pack ohne meta-Section (nur Gewichts-Sektion)
    p = write_tmp(build_basalt(section_names=("weights",)))
    try:
        assert read_basalt_meta(p) is None
        assert read_basalt_context_length(p) is None
    finally:
        p.unlink()


def test_unknown_version():
    p = write_tmp(build_basalt({"qwen4exp.context_length": 262144}, version=99))
    try:
        assert read_basalt_context_length(p) is None
    finally:
        p.unlink()


def test_version1_accepted():
    # v1-Dateien haben dasselbe Header-Layout (Migrationstool); Engine
    # lehnt sie ab, fuer die Slider-Maxima sind sie aber lesbar
    p = write_tmp(build_basalt({"qwen4exp.context_length": 262144}, version=1))
    try:
        assert read_basalt_context_length(p) == 262144
    finally:
        p.unlink()


def test_corrupt_meta_json():
    p = write_tmp(build_basalt(meta_bytes_override=b"{definitely not json"))
    try:
        assert read_basalt_meta(p) is None
        assert read_basalt_context_length(p) is None
    finally:
        p.unlink()


def test_meta_readable():
    p = write_tmp(build_basalt({"general.architecture": "glm5next",
                                "glm5next.context_length": 202752}))
    try:
        meta = read_basalt_meta(p)
        assert meta is not None
        assert meta["name"] == "TestPack"
        assert meta["gguf_kv"]["glm5next.context_length"] == 202752
    finally:
        p.unlink()


# ── Dispatcher read_model_context_length ──────────────────────────────────

def test_dispatcher_basalt():
    p = write_tmp(build_basalt({"qwen4exp.context_length": 1048576}))
    try:
        assert read_model_context_length(p) == 1048576
    finally:
        p.unlink()


def test_dispatcher_gguf():
    # Minimaler GGUF-Kopf: Magic + Padding + Key + Typ-Byte + u64-Wert
    # (read_gguf_context_length sucht den Key und liest key_end+4..+12)
    payload = (b"GGUF" + b"\x03\x00\x00\x00" + b"padpad"
               + b"context_length" + b"\x00\x00\x00\x00"
               + struct.pack("<Q", 32768))
    p = write_tmp(payload)
    try:
        assert read_model_context_length(p) == 32768
    finally:
        p.unlink()


def test_dispatcher_unknown():
    p = write_tmp(b"random bytes, no known magic")
    try:
        assert read_model_context_length(p) is None
    finally:
        p.unlink()


# ── GUI-Ebene: on_model_selected setzt -c/-n Slider-Maxima ────────────────

def _make_window(tmpdir, ctx=1048576):
    from PyQt6.QtWidgets import QLineEdit, QSlider

    class FakeDebug:
        def __init__(self):
            self.lines = []

        def append(self, text):
            self.lines.append(text)

    window = types.SimpleNamespace()
    window.model_directory = str(tmpdir)
    window.debug_text = FakeDebug()
    window.param_sliders = {
        "-c": {"slider": QSlider(), "edit": QLineEdit()},
        "-n": {"slider": QSlider(), "edit": QLineEdit()},
    }
    # Startzustand wie params.py (statischer 8192-Cap)
    window.param_sliders["-c"]["slider"].setRange(2048, 8192)
    window.param_sliders["-n"]["slider"].setRange(-1, 8192)
    window.on_param_changed = lambda: None
    return window


def test_gui_basalt_sets_slider_maxima():
    from PyQt6.QtWidgets import QApplication
    from engines.model_inspector import on_model_selected

    app = QApplication.instance() or QApplication([])
    tmpdir = tempfile.mkdtemp()
    model_file = Path(tmpdir) / "TestPack-35B.basalt"
    model_file.write_bytes(build_basalt({"general.architecture": "qwen4exp",
                                         "qwen4exp.context_length": 1048576}))
    try:
        window = _make_window(tmpdir)
        on_model_selected(window, "TestPack-35B.basalt")

        assert Path(window.selected_model).name == "TestPack-35B.basalt"
        c = window.param_sliders["-c"]["slider"]
        n = window.param_sliders["-n"]["slider"]
        # -c und -n Maximum auf die echte Kontextlaenge (nicht 8192)
        assert c.maximum() == 1048576, f"-c max = {c.maximum()}"
        assert n.maximum() == 1048576, f"-n max = {n.maximum()}"
        # Frische Modellauswahl (kein Preset/Running-Args): Wert = Kontextlaenge
        assert c.value() == 1048576
        # Debug-Ausgabe nennt die Kontextlaenge
        joined = "\n".join(window.debug_text.lines)
        assert "1048576" in joined
    finally:
        model_file.unlink(missing_ok=True)
        os.rmdir(tmpdir)


def test_gui_basalt_preset_load_keeps_value():
    from PyQt6.QtWidgets import QApplication
    from engines.model_inspector import on_model_selected

    app = QApplication.instance() or QApplication([])
    tmpdir = tempfile.mkdtemp()
    model_file = Path(tmpdir) / "TestPack-35B.basalt"
    model_file.write_bytes(build_basalt({"qwen4exp.context_length": 262144}))
    try:
        window = _make_window(tmpdir)
        window.loading_preset = True
        window.param_sliders["-c"]["slider"].setValue(4096)
        on_model_selected(window, "TestPack-35B.basalt")

        c = window.param_sliders["-c"]["slider"]
        # Maximum hochgesetzt, Wert aber NICHT ueberschrieben (Preset-Load)
        assert c.maximum() == 262144
        assert c.value() == 4096
    finally:
        model_file.unlink(missing_ok=True)
        os.rmdir(tmpdir)


def test_gui_basalt_without_ctx_leaves_slider():
    from PyQt6.QtWidgets import QApplication
    from engines.model_inspector import on_model_selected

    app = QApplication.instance() or QApplication([])
    tmpdir = tempfile.mkdtemp()
    model_file = Path(tmpdir) / "NoMeta.basalt"
    model_file.write_bytes(build_basalt(None))  # kein gguf_kv
    try:
        window = _make_window(tmpdir)
        on_model_selected(window, "NoMeta.basalt")

        c = window.param_sliders["-c"]["slider"]
        # Ohne Metadata aendert sich nichts am Maximum (kein Cap-Lift)
        assert c.maximum() == 8192
        joined = "\n".join(window.debug_text.lines)
        assert ("msg_not_found" in joined) or ("nicht gefunden" in joined)
    finally:
        model_file.unlink(missing_ok=True)
        os.rmdir(tmpdir)


def main():
    tests = [(k, v) for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {name}: {e}")
        except Exception as e:
            failed += 1
            print(f"ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()