#!/usr/bin/env python3
"""Tests fuer den Basalt-Command-Aufbau in command_builder.py.

Ziel-Form (Nutzer-Vorgabe, verifiziert gegen `basalt --help` v0.7.0):

  <root>/bin/basalt serve <root>/models/NAME.basalt --python <root>/.venv/bin/python3 \
      --port 8080 --kv int8 --max-context 262144 --ple-io ram --vision dynamic \
      --alias "Qwen3.5-35B-A3B"

Das Modell ist ein POSITIONALES Argument — niemals `-m`/`--model` (das waere
llama.cpp). Die letzten Flags kommen aus dem Custom-Commands-Feld. llama.cpp-
Parameter (-c, -ngl, --cache-type-*, --mmproj, ...) duerfen nicht in den
Basalt-Command durchsickern.

Run: python3 test_basalt_command.py
"""
import os
import sys
import tempfile
import types
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
PROJ = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJ))

import command_builder
from command_builder import get_current_args, get_full_args, is_basalt_model, resolve_basalt


class FakeCombo:
    def __init__(self, text):
        self._text = text

    def currentText(self):
        return self._text


class FakeLine:
    def __init__(self, text=""):
        self._text = text

    def text(self):
        return self._text


class FakeSlider:
    def __init__(self, value=4096):
        self._value = value

    def value(self):
        return self._value


class FakeLabel:
    def __init__(self, text=""):
        self._text = text

    def setText(self, text):
        self._text = text

    def text(self):
        return self._text


class FakeEdit:
    def __init__(self, text=""):
        self._text = text

    def toPlainText(self):
        return self._text


def make_install_root(tmp: Path) -> Path:
    """Fake-Basalt-Installation anlegen: models/X.basalt, bin/basalt, .venv/bin/python3."""
    root = tmp / "basalt-install"
    (root / "models").mkdir(parents=True)
    (root / "bin").mkdir()
    (root / ".venv" / "bin").mkdir(parents=True)
    (root / "models" / "Test-Model.basalt").write_bytes(b"not really a model")
    (root / "bin" / "basalt").write_bytes(b"#!/bin/sh\nexit 0\n")
    (root / ".venv" / "bin" / "python3").write_bytes(b"")
    return root


def make_window(tmp: Path, model, exe: str = "llama-server", basalt_path=None, custom: str = "", ctx=None):
    param_sliders = {}
    if ctx is not None:
        param_sliders["-c"] = {"slider": FakeSlider(ctx), "edit": FakeLine(str(ctx))}
    return types.SimpleNamespace(
        exe_combo=FakeCombo(exe),
        selected_model=model,
        mmproj_line=FakeLine(""),
        model_directory=str(tmp),
        llama_cpp_path=str(tmp / "llama.cpp"),
        PARAM_DEFINITIONS={},
        param_sliders=param_sliders,
        custom_cmd_edit=FakeEdit(custom),
        basalt_path=basalt_path,
    )


def test_detection():
    tmp = Path(tempfile.mkdtemp())
    assert is_basalt_model(make_window(tmp, "/x/models/a.basalt")) is True
    assert is_basalt_model(make_window(tmp, "/x/models/a.gguf", exe="basalt")) is True
    assert is_basalt_model(make_window(tmp, "/x/models/a.gguf")) is False
    assert is_basalt_model(make_window(tmp, None)) is False
    assert is_basalt_model(make_window(tmp, "")) is False


def test_basalt_command_shape():
    tmp = Path(tempfile.mkdtemp())
    root = make_install_root(tmp)
    model = str(root / "models" / "Test-Model.basalt")
    window = make_window(tmp, model)
    # mmproj ist ein llama.cpp-Konzept — darf den Basalt-Command nicht beeinflussen
    window.mmproj_line = FakeLine("/irgendwo/mmproj.gguf")
    args = get_current_args(window)
    expected = [
        str(root / "bin" / "basalt"), "serve", model,
        "--python", str(root / ".venv" / "bin" / "python3"),
    ]
    assert args == expected, f"got {args}"
    for bad in ("-m", "--model", "-c", "-ngl", "--mmproj", "--cache-type-k",
                "--cache-type-v", "--slot-save-path", "-np", "--temp"):
        assert bad not in args, f"{bad} leaked into Basalt command: {args}"


def test_basalt_explicit_binary():
    tmp = Path(tempfile.mkdtemp())
    root = make_install_root(tmp)
    binpath = str(root / "bin" / "basalt")
    model = str(tmp / "elsewhere" / "Other.basalt")

    # Explizites Binary gewinnt; Root (und damit --python) wird daraus abgeleitet
    window = make_window(tmp, model, basalt_path=binpath)
    args = get_current_args(window)
    assert args[:3] == [binpath, "serve", model], f"got {args}"
    assert "--python" in args, f"no --python in {args}"
    assert args[args.index("--python") + 1] == str(root / ".venv" / "bin" / "python3")

    # basalt_path darf auch das Installations-Root-Verzeichnis sein
    window2 = make_window(tmp, model, basalt_path=str(root))
    args2 = get_current_args(window2)
    assert args2[0] == binpath, f"got {args2}"


def test_basalt_fallback_no_root():
    tmp = Path(tempfile.mkdtemp())
    model = str(tmp / "loose.basalt")
    window = make_window(tmp, model)
    # Keine Installations-Struktur und kein `basalt` im PATH -> nacktes "basalt",
    # kein --python (Basalt-Default greift dann selbst)
    orig_which = command_builder.shutil.which
    command_builder.shutil.which = lambda name: None
    try:
        args = get_current_args(window)
    finally:
        command_builder.shutil.which = orig_which
    assert args[:3] == ["basalt", "serve", model], f"got {args}"
    assert "--python" not in args, f"unexpected --python in {args}"


def test_full_command_with_custom_flags():
    tmp = Path(tempfile.mkdtemp())
    root = make_install_root(tmp)
    model = str(root / "models" / "Test-Model.basalt")
    custom = (
        "--port 8080\n"
        "--kv int8\n"
        "--max-context 262144\n"
        "--ple-io ram\n"
        "--vision dynamic\n"
        '--alias "Qwen3.5-35B-A3B"'
    )
    window = make_window(tmp, model, custom=custom)
    args = get_full_args(window)
    expected = [
        str(root / "bin" / "basalt"), "serve", model,
        "--python", str(root / ".venv" / "bin" / "python3"),
        "--port", "8080",
        "--kv", "int8",
        "--max-context", "262144",
        "--ple-io", "ram",
        "--vision", "dynamic",
        "--alias", "Qwen3.5-35B-A3B",
    ]
    assert args == expected, f"got {args}"


def test_custom_flags_single_line():
    """Regression: alle Flags in EINER Zeile (Einfügen einer manuellen
    Kommandozeile) müssen korrekt tokenisiert werden. Der alte Parser
    zerschrieb jede Zeile per split(None, 1) in höchstens zwei Tokens und
    übergab alles nach dem ersten Flag als EINEN Wert an --port."""
    tmp = Path(tempfile.mkdtemp())
    root = make_install_root(tmp)
    model = str(root / "models" / "Test-Model.basalt")
    custom = "--port 8080 --kv int8 --max-context 262144 --ple-io ram --vision dynamic --alias localmodel"
    window = make_window(tmp, model, custom=custom)
    args = get_full_args(window)
    expected = [
        str(root / "bin" / "basalt"), "serve", model,
        "--python", str(root / ".venv" / "bin" / "python3"),
        "--port", "8080",
        "--kv", "int8",
        "--max-context", "262144",
        "--ple-io", "ram",
        "--vision", "dynamic",
        "--alias", "localmodel",
    ]
    assert args == expected, f"got {args}"
    # Explizit: --port darf NICHT den Rest der Zeile als Wert bekommen
    port_idx = args.index("--port")
    assert args[port_idx + 1] == "8080", f"--port got {args[port_idx + 1]!r}"
    assert "--alias" in args and args[args.index("--alias") + 1] == "localmodel"


def test_llamacpp_regression():
    tmp = Path(tempfile.mkdtemp())
    cpp = tmp / "llama.cpp"
    (cpp / "build" / "bin").mkdir(parents=True)
    server = cpp / "build" / "bin" / "llama-server"
    server.write_bytes(b"#!/bin/sh\nexit 0\n")
    model = str(tmp / "test.gguf")
    Path(model).write_bytes(b"GGUF" + b"\x00" * 100)

    window = make_window(tmp, model)
    args = get_current_args(window)
    assert args[0] == str(server), f"binary resolution failed: {args[0]}"
    assert "-m" in args and args[args.index("-m") + 1] == model, f"got {args}"

    # mmproj fuer Vision-Modelle muss weiterhin funktionieren
    mmproj = tmp / "mmproj.gguf"
    mmproj.write_bytes(b"GGUF" + b"\x00" * 100)
    window.mmproj_line = FakeLine(str(mmproj))
    args = get_current_args(window)
    assert "--mmproj" in args and args[args.index("--mmproj") + 1] == str(mmproj), f"got {args}"


def test_resolve_basalt_root_from_model_only():
    tmp = Path(tempfile.mkdtemp())
    root = make_install_root(tmp)
    model = str(root / "models" / "Test-Model.basalt")
    info = resolve_basalt(make_window(tmp, model))
    assert info["root"] == str(root)
    assert info["binary"] == str(root / "bin" / "basalt")
    assert info["python"] == str(root / ".venv" / "bin" / "python3")


def test_basalt_max_context_from_slider():
    """Context-Size-Slider-Wert wird bei Basalt als --max-context angehaengt
    (llama.cpp-Aequivalent -c duerfen nicht durchsickern)."""
    tmp = Path(tempfile.mkdtemp())
    root = make_install_root(tmp)
    model = str(root / "models" / "Test-Model.basalt")
    window = make_window(tmp, model, ctx=262144)
    args = get_current_args(window)
    assert "--max-context" in args, f"got {args}"
    assert args[args.index("--max-context") + 1] == "262144", f"got {args}"
    assert "-c" not in args, f"-c leaked into Basalt command: {args}"


def test_basalt_custom_max_context_deduped():
    """Ein alter --max-context-Eintrag im Custom-Commands-Feld wird
    zugunsten des Slider-Werts verworfen (kein Doppel-Flag)."""
    tmp = Path(tempfile.mkdtemp())
    root = make_install_root(tmp)
    model = str(root / "models" / "Test-Model.basalt")
    custom = "--port 8080\n--max-context 999\n--kv int8"
    window = make_window(tmp, model, custom=custom, ctx=262144)
    args = get_full_args(window)
    assert args.count("--max-context") == 1, f"got {args}"
    assert args[args.index("--max-context") + 1] == "262144", f"got {args}"
    assert "--port" in args and "--kv" in args, f"got {args}"


def test_context_label_switches_with_engine():
    """Label hinter 'Context Size': (-c) fuer llama.cpp, (--max-context)
    fuer Basalt — umschaltbar in beide Richtungen."""
    from command_builder import update_engine_context_label
    tmp = Path(tempfile.mkdtemp())
    root = make_install_root(tmp)
    model = str(root / "models" / "Test-Model.basalt")
    label = FakeLabel("Context Size (-c)")
    window = make_window(tmp, model)
    window.param_sliders["-c"] = {"label": label, "slider": FakeSlider(4096), "edit": FakeLine("4096")}
    update_engine_context_label(window)
    assert label.text().endswith("(--max-context)"), f"got {label.text()!r}"
    # Zurueck zu llama.cpp
    window.selected_model = str(tmp / "x.gguf")
    update_engine_context_label(window)
    assert label.text().endswith("(-c)"), f"got {label.text()!r}"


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