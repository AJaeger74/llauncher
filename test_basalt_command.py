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
    from command_builder import update_engine_param_ui
    tmp = Path(tempfile.mkdtemp())
    root = make_install_root(tmp)
    model = str(root / "models" / "Test-Model.basalt")
    label = FakeLabel("Context Size (-c)")
    window = make_window(tmp, model)
    window.param_sliders["-c"] = {"label": label, "slider": FakeSlider(4096), "edit": FakeLine("4096")}
    update_engine_param_ui(window)
    assert label.text().endswith("(--max-context)"), f"got {label.text()!r}"
    # Zurueck zu llama.cpp
    window.selected_model = str(tmp / "x.gguf")
    update_engine_param_ui(window)
    assert label.text().endswith("(-c)"), f"got {label.text()!r}"


def test_sampling_labels_switch_with_engine():
    """Sampling-Labels zeigen die aktiven Flag-Namen: (--temp) <-> (--temperature),
    (--repeat-penalty) <-> (--repetition-penalty); gleichnamige Flags bleiben."""
    from command_builder import update_engine_param_ui
    tmp = Path(tempfile.mkdtemp())
    root = make_install_root(tmp)
    model = str(root / "models" / "Test-Model.basalt")
    window = make_window(tmp, model)
    labels = {
        "--temp": FakeLabel("Temperature (--temp)"),
        "--top-p": FakeLabel("Top P (--top-p)"),
        "--top-k": FakeLabel("Top K (--top-k)"),
        "--min-p": FakeLabel("Min P (--min-p)"),
        "--repeat-penalty": FakeLabel("Repeat Penalty (--repeat-penalty)"),
    }
    window.param_row_widgets = {k: {"label": v, "field": FakeLine()} for k, v in labels.items()}
    # Basalt-Modus
    update_engine_param_ui(window)
    assert labels["--temp"].text().endswith("(--temperature)"), labels["--temp"].text()
    assert labels["--repeat-penalty"].text().endswith("(--repetition-penalty)"), labels["--repeat-penalty"].text()
    assert labels["--top-p"].text().endswith("(--top-p)"), labels["--top-p"].text()
    # llama.cpp-Modus
    window.selected_model = str(tmp / "x.gguf")
    update_engine_param_ui(window)
    assert labels["--temp"].text().endswith("(--temp)"), labels["--temp"].text()
    assert labels["--repeat-penalty"].text().endswith("(--repeat-penalty)"), labels["--repeat-penalty"].text()


class FakeVisibilityWidget:
    def __init__(self):
        self._visible = True

    def setVisible(self, visible):
        self._visible = bool(visible)

    def isVisible(self):
        return self._visible


def test_llama_only_params_hidden_in_basalt_mode():
    """llama.cpp-only-Parameter (-n, -t, -b, -ngl, --flash-attn,
    --slot-save-path, cache-type-k/v, -np) werden im Basalt-Modus ausgeblendet
    und im llama.cpp-Modus wieder eingeblendet. -np darf NICHT als
    --max-running-Ding durchgehen — er ist einfach weg."""
    from command_builder import update_engine_param_ui, BASELT_HIDDEN_PARAMS
    tmp = Path(tempfile.mkdtemp())
    root = make_install_root(tmp)
    model = str(root / "models" / "Test-Model.basalt")
    window = make_window(tmp, model)
    widgets = {}
    for key in BASELT_HIDDEN_PARAMS:
        label_w = FakeVisibilityWidget()
        field_w = FakeVisibilityWidget()
        widgets[key] = {"label": label_w, "field": field_w}
    # Ein nicht versteckter Parameter als Kontrollgruppe
    control = {"label": FakeVisibilityWidget(), "field": FakeVisibilityWidget()}
    widgets["--top-p"] = control
    window.param_row_widgets = widgets
    # Basalt-Modus: alles ausgeblendet, Kontrollgruppe sichtbar
    update_engine_param_ui(window)
    for key in BASELT_HIDDEN_PARAMS:
        assert not widgets[key]["label"].isVisible(), f"{key} label visible in Basalt mode"
        assert not widgets[key]["field"].isVisible(), f"{key} field visible in Basalt mode"
    assert control["label"].isVisible() and control["field"].isVisible()
    # llama.cpp-Modus: alles sichtbar
    window.selected_model = str(tmp / "x.gguf")
    update_engine_param_ui(window)
    for key in BASELT_HIDDEN_PARAMS:
        assert widgets[key]["label"].isVisible(), f"{key} label hidden in llama mode"
        assert widgets[key]["field"].isVisible(), f"{key} field hidden in llama mode"


def make_sampling_window(tmp: Path, model, values: dict):
    """Window mit PARAM_DEFINITIONS-Defaults aus params.py und Setz-Werten fuer
    die Sampling-Slider. values: {key: (widget_wert, ...)} — Float-Slider als
    Edit-Text, Integer-Slider (--top-k) als Slider-Wert."""
    from params import PARAM_DEFINITIONS_BASE
    definitions = {k: dict(v) for k, v in PARAM_DEFINITIONS_BASE.items()}
    param_sliders = {}
    for key, value in values.items():
        cfg = definitions.get(key, {})
        if cfg.get("type") == "float_slider":
            param_sliders[key] = {"slider": None, "edit": FakeLine(f"{value:.2f}")}
        else:
            param_sliders[key] = {"slider": FakeSlider(int(value)), "edit": FakeLine(str(int(value)))}
    window = make_window(tmp, model)
    window.PARAM_DEFINITIONS = definitions
    window.param_sliders.update(param_sliders)
    return window


def test_basalt_sampling_flags_sent_on_deviation():
    """Abweichende Sampling-Slider werden als Basalt-Flags gesendet
    (--temperature, --repetition-penalty, ...); llama.cpp-Flag-Namen
    (--temp, --repeat-penalty) duerfen nicht durchsickern."""
    tmp = Path(tempfile.mkdtemp())
    root = make_install_root(tmp)
    model = str(root / "models" / "Test-Model.basalt")
    window = make_sampling_window(tmp, model, {
        "--temp": 1.10,
        "--top-p": 0.80,
        "--top-k": 64,
        "--min-p": 0.10,
        "--repeat-penalty": 1.30,
    })
    args = get_current_args(window)
    assert "--temperature" in args and args[args.index("--temperature") + 1] == "1.10", f"got {args}"
    assert "--top-p" in args and args[args.index("--top-p") + 1] == "0.80", f"got {args}"
    assert "--top-k" in args and args[args.index("--top-k") + 1] == "64", f"got {args}"
    assert "--min-p" in args and args[args.index("--min-p") + 1] == "0.10", f"got {args}"
    assert "--repetition-penalty" in args and args[args.index("--repetition-penalty") + 1] == "1.30", f"got {args}"
    # llama.cpp-Namen duerfen nicht im Basalt-Command landen
    for llama_flag in ("--temp", "--repeat-penalty", "-c", "-np", "-ngl"):
        assert llama_flag not in args, f"{llama_flag} leaked into Basalt command: {args}"


def test_basalt_sampling_defaults_not_sent():
    """Unangetastete Slider (Wert == Default aus params.py) senden KEINE Flags —
    Basalts Modell-file-Defaults bleiben wirksam."""
    from params import PARAM_DEFINITIONS_BASE
    tmp = Path(tempfile.mkdtemp())
    root = make_install_root(tmp)
    model = str(root / "models" / "Test-Model.basalt")
    defaults = {k: PARAM_DEFINITIONS_BASE[k]["default"] for k in
                ("--temp", "--top-p", "--top-k", "--min-p", "--repeat-penalty")}
    window = make_sampling_window(tmp, model, defaults)
    args = get_current_args(window)
    for flag in ("--temperature", "--top-p", "--top-k", "--min-p", "--repetition-penalty"):
        assert flag not in args, f"{flag} sent although slider at default: {args}"


def test_basalt_sampling_deduped_against_custom_field():
    """Ein --temperature-Eintrag im Custom-Commands-Feld wird verworfen, wenn
    der Slider ihn liefert (Slider-Wert gewinnt); --max-running bleibt
    Custom-Feld-Sache (nicht slider-gesteuert)."""
    tmp = Path(tempfile.mkdtemp())
    root = make_install_root(tmp)
    model = str(root / "models" / "Test-Model.basalt")
    custom = "--temperature 0.50\n--max-running 4\n--port 8080"
    window = make_sampling_window(tmp, model, {"--temp": 1.10})
    window.custom_cmd_edit = FakeEdit(custom)
    args = get_full_args(window)
    assert args.count("--temperature") == 1, f"got {args}"
    assert args[args.index("--temperature") + 1] == "1.10", f"slider value must win: {args}"
    assert "--max-running" in args and args[args.index("--max-running") + 1] == "4", f"got {args}"
    assert "--port" in args, f"got {args}"


def test_llama_mode_custom_flags_untouched():
    """Im llama.cpp-Modus darf die Dedupe benutzerdefinierte Einträge nicht
    anfassen (BASELT_MANAGED_FLAGS sind dort nie in base_args)."""
    from command_builder import _dedupe_custom_managed, BASELT_MANAGED_FLAGS
    base = ["/usr/bin/llama-server", "-m", "x.gguf", "--temp", "0.80"]
    custom = ["--temperature", "0.50", "--max-context", "999"]
    result = _dedupe_custom_managed(base, custom, BASELT_MANAGED_FLAGS)
    assert result == custom, f"llama-mode dedupe must be a no-op: {result}"


def test_basalt_display_root():
    """Directory-Feld im Basalt-Modus zeigt den Installations-Root:
    basalt_path (Binary -> Root-Ableitung) gewinnt, sonst aus dem
    Modellpfad abgeleiteter Root; nichts ableitbar -> leerer String."""
    tmp = Path(tempfile.mkdtemp())
    root = make_install_root(tmp)
    model = str(root / "models" / "Test-Model.basalt")
    # basalt_path als Root -> unveraendert
    w = make_window(tmp, model, basalt_path=str(root))
    assert command_builder.basalt_display_root(w) == str(root)
    # basalt_path als Binary -> Ableitung ueber <root>/bin/basalt
    w2 = make_window(tmp, model, basalt_path=str(root / "bin" / "basalt"))
    assert command_builder.basalt_display_root(w2) == str(root)
    # Kein basalt_path -> aus dem Modellpfad ableiten
    w3 = make_window(tmp, model)
    assert command_builder.basalt_display_root(w3) == str(root)
    # Nichts ableitbar -> leer
    w4 = make_window(tmp, str(tmp / "loose.basalt"))
    assert command_builder.basalt_display_root(w4) == ""


def test_dir_field_and_header_switch_with_engine():
    """Das Directory-Feld schaltet im Basalt-Modus den Header auf
    'Basalt directory' und zeigt den Installations-Root; im llama.cpp-Modus
    zurueck auf llama_cpp_path."""
    from command_builder import update_engine_param_ui
    from i18n import I18nManager
    I18nManager.get_instance().load_language("en")
    tmp = Path(tempfile.mkdtemp())
    root = make_install_root(tmp)
    model = str(root / "models" / "Test-Model.basalt")
    window = make_window(tmp, model, basalt_path=str(root))
    header = FakeLabel("")
    line = FakeLabel(window.llama_cpp_path)
    window.exe_dir_header = header
    window.exe_line = line
    # Basalt-Modus
    update_engine_param_ui(window)
    assert header.text() == "Basalt directory:", repr(header.text())
    assert line.text() == str(root), repr(line.text())
    # llama.cpp-Modus
    window.selected_model = str(tmp / "x.gguf")
    update_engine_param_ui(window)
    assert header.text() == "llama.cpp directory:", repr(header.text())
    assert line.text() == window.llama_cpp_path, repr(line.text())


def test_save_active_preset_basalt_uses_basalt_path():
    """Basalt-Presets speichern den Installations-Root unter `basalt_path`
    statt `llama_cpp_path` (Nutzer-Konvention, 2026-12-08)."""
    import json
    import storage
    import preset_manager
    tmp = Path(tempfile.mkdtemp())
    root = make_install_root(tmp)
    model = str(root / "models" / "Test-Model.basalt")
    window = make_window(tmp, model, basalt_path=str(root))
    window.custom_cmd_edit = FakeEdit("--port 8080")
    cfg_dir = tmp / "cfg"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(json.dumps({
        "preset_name": "Basalt Test",
        "llama_cpp_path": str(tmp / "llama.cpp"),
        "basalt_path": str(root),
    }))
    orig_dir, orig_presets = storage.CONFIG_DIR, storage.PRESETS_FILE
    storage.CONFIG_DIR = cfg_dir
    storage.PRESETS_FILE = cfg_dir / "presets.json"
    try:
        preset_manager.save_active_preset(window)
        presets = json.loads((cfg_dir / "presets.json").read_text())
    finally:
        storage.CONFIG_DIR, storage.PRESETS_FILE = orig_dir, orig_presets
    entry = presets.get("Basalt Test", {})
    assert "llama_cpp_path" not in entry, f"llama_cpp_path darf nicht gespeichert werden: {entry}"
    assert entry.get("basalt_path") == str(root), f"got {entry}"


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