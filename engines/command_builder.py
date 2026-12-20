#!/usr/bin/env python3
"""
command_builder.py - Command building utilities for llauncher

Zentralisiertes Building von llama.cpp- und Basalt-Kommandozeilen aus UI-Parametern.
Liefert get_current_args() und build_full_command() als freie Funktionen.
"""

import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from engines.gguf_utils import get_binary_path, detect_engine, get_exe_version_info, format_exe_item


# ---------------------------------------------------------------------------
# Basalt-Modell-Erkennung und Command-Aufbau
#
# Basalt ist eine eigene Inferenz-Engine. Ihre Modelle sind .basalt-Modelldateien
# und werden als POSITIONALES Argument nach `basalt serve` uebergeben — NICHT
# ueber das llama.cpp-Flag `-m`. Verifiziert gegen `basalt --help` (v0.7.0):
#
#   basalt serve MODEL.basalt [--python PY] [server args...]
#
# ("the model is the config's or MODEL.basalt, which stands for --model")
# Der Context-Size-Slider-Wert wird bei Basalt als --max-context
# angehaengt (dieselbe UI-Quelle wie das llama.cpp-Flag -c). Uebrige
# Basalt-eigene Tuning-Flags (--port, --kv, --ple-io, --vision, --alias,
# ...) haben kein llauncher-UI-Aequivalent und werden ueber das
# Custom-Commands-Feld angehaengt (get_full_args); ein dort verbliebener
# --max-context-Eintrag wird zugunsten des Slider-Werts verworfen.
#
# Typische Installations-Layout (wird aus dem Modellpfad abgeleitet):
#   <root>/bin/basalt            Engine-Launcher
#   <root>/.venv/bin/python3     Venv-Python (--python)
#   <root>/models/NAME.basalt    Modelldateien
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Basalt-Modus: Parameter-Panel-Umschaltung und Sampling-Mapping
#
# Entscheidung (BASALT-PLAN.md, "Parameter Mapping"): Im Basalt-Modus zeigt
# das Panel Basalts EIGENE Parameterbezeichnungen — keine umetikettierten
# llama.cpp-Regler. -np und --max-running werden NICHT gleichgesetzt
# (unterschiedliche Semantik: llama teilt -c durch -np, Basalts
# --max-context ist pro Konversation). llama.cpp-only-Parameter werden im
# Basalt-Modus ausgeblendet.
# ---------------------------------------------------------------------------

# llama.cpp-Key -> Basalt-Flag (Label-Klammer folgt der aktiven Engine).
# Nur Parameter mit gleicher Semantik (Basalt-Sampling-Defaults sind
# Server-Defaults fuer Requests, die keins setzen — wie bei llama.cpp).
BASELT_PARAM_LABELS = {
    "-c": "--max-context",
    "--temp": "--temperature",
    "--top-p": "--top-p",
    "--top-k": "--top-k",
    "--min-p": "--min-p",
    "--repeat-penalty": "--repetition-penalty",
}

# llama.cpp-only-Parameter: im Basalt-Modus ausgeblendet (Basalt kennt sie
# nicht). benchmark_file_path und --host bleiben sichtbar (Benchmark-UI /
# Basalt hat --host ebenfalls, wird aber ueber Custom-Commands gefuehrt).
BASELT_HIDDEN_PARAMS = (
    "-n", "-t", "-b", "-ngl", "--flash-attn",
    "--slot-save-path", "--cache-type-k", "--cache-type-v", "-np",
)

# Basalt-only-Parameter: im llama.cpp-Modus ausgeblendet, im Basalt-Modus
# sichtbar. --kv ist bei Basalt EIN kombiniertes Flag (llama.cpp teilt den
# KV-Cache in --cache-type-k/--cache-type-v — die Zeilen sind hier
# BASELT_HIDDEN_PARAMS). --max-running sitzt an der Position der -np-Zeile
# (build_order verankert sie via insert_after) — -np und --max-running
# werden NICHT ueber dieselbe Zeile abgebildet (Semantik, siehe
# BASALT-PLAN.md), sondern haben je eine eigene Zeile.
BASELT_ONLY_PARAMS = ("--kv", "--max-running")

# Default des Basalt-Sliders --max-running (Range 1..64): 64 = "so viele
# Läufe, wie das Modell zulässt". Sendeverhalten deviation-only — liegt
# der Slider auf 64, wird kein Flag gesendet und Basalts eigenes
# Default ("the model's most") greift. Ein fest gesendeter Wert koennte
# das Modell-Cap ueberschreiten; Basalt lehnt das beim Start ab
# (docs/architecture/batching.md).
BASELT_MAX_RUNNING_DEFAULT = 64

# Default des Basalt-Flags --kv (Engine-Help: "default fp16"). Das Combo-
# Feld sendet --kv nur bei Abweichung davon (gleiche Regel wie die
# Sampling-Slider: unangetastete Controls ueberschreiben Basalts
# modell-eigene Defaults nicht).
BASELT_KV_DEFAULT = "fp16"

# Fallback-Optionen fuer das KV-Combo, falls das Basalt-Binary-Help nicht
# lesbar/parsebar ist. Abgeleitet aus `bin/basalt --help` (v0.7.0):
# "--kv fp16|int8", "--kv nvfp4", "--kv q4_0", "--kv k8v4", "--kv k8v5",
# "--kv fp8".
BASELT_KV_FALLBACK = ["fp16", "int8", "nvfp4", "q4_0", "k8v4", "k8v5", "fp8"]

# llama.cpp-Slider-Key -> (Basalt-Flag, ist_float). Wert wird nur gesendet,
# wenn der Slider vom Default abweicht (gleiche Regel wie im llama.cpp-Zweig:
# unangetastete Slider duerfen die Basalt-Defaults aus dem Modell-file
# nicht ueberschreiben).
BASELT_SAMPLING_MAP = {
    "--temp": ("--temperature", True),
    "--top-p": ("--top-p", True),
    "--top-k": ("--top-k", False),
    "--min-p": ("--min-p", True),
    "--repeat-penalty": ("--repetition-penalty", True),
}


def is_basalt_model(window) -> bool:
    """True, wenn die aktive Engine Basalt ist.

    Die Engine wird automatisch bestimmt (gguf_utils.detect_engine):
    .basalt-Modell, selected_executable='basalt' oder gesetzter
    basalt_path => Basalt, sonst llama-server. Es gibt keine manuelle
    Combo-Auswahl mehr.
    """
    return detect_engine(window) == "basalt"


def update_engine_display(window) -> None:
    """Read-only-Label 'Engine' fuellen: <name> · <version> · built <datum>.

    Der Text zeigt Name, Version und Build-Zeit der AKTUELLEN Engine
    (detect_engine); die Binär-Auflösung läuft ueber resolve_basalt()
    bzw. get_binary_path(). Volle --version-Ausgabe + Pfad landen als
    Tooltip. Toleriert Test-Fenster ohne Label-Widget (getattr/try).
    """
    try:
        label = getattr(window, "engine_display", None)
        if label is None:
            return
        engine = detect_engine(window)
        if engine == "basalt":
            name = "basalt"
            binary = (resolve_basalt(window).get("binary") or "").strip()
        else:
            name = "llama-server"
            binary = (get_binary_path(window) or "").strip()
        info = get_exe_version_info(binary) if binary else {}
        label.setText(format_exe_item(name, info))
        tooltip_parts = []
        if binary:
            tooltip_parts.append(binary)
        else:
            # Binary nicht aufloesbar — Engine-Name steht trotzdem, der
            # Tooltip weist darauf hin (uebersetzter Locale-Key).
            try:
                from core.i18n import I18nManager
                tooltip_parts.append(I18nManager.get_instance().gettext("exe_not_found"))
            except Exception:
                tooltip_parts.append("engine binary not resolved")
        if info.get("detail"):
            tooltip_parts.append(info["detail"])
        label.setToolTip("\n".join(tooltip_parts))
    except Exception:
        pass


def _get_context_size(window):
    """Context-Size-Slider-Wert (interner Key "-c") als int — oder None.

    Dieselbe Slider-Quelle fuer beide Engines: llama.cpp uebergibt den
    Wert als `-c`, Basalt als `--max-context`.
    """
    try:
        param_sliders = getattr(window, "param_sliders", None)
        if not isinstance(param_sliders, dict):
            return None
        c_data = param_sliders.get("-c")
        if not isinstance(c_data, dict):
            return None
        slider_widget = c_data.get("slider")
        if slider_widget is None:
            return None
        config = (getattr(window, "PARAM_DEFINITIONS", None) or {}).get("-c", {})
        multiplier = config.get("multiplier", 1.0)
        raw = slider_widget.value()
        return int(raw // int(multiplier)) if multiplier > 1.0 else int(raw)
    except Exception:
        return None


def _param_label_widget(window, param_key: str):
    """Label-Widget einer Parameter-Zeile — ueber param_row_widgets (ui_builder)
    oder Fallback aufs Slider-Dict (aeltere Referenz fuer -c)."""
    row_widgets = getattr(window, "param_row_widgets", None)
    if isinstance(row_widgets, dict):
        widgets = row_widgets.get(param_key)
        if isinstance(widgets, dict) and widgets.get("label") is not None:
            return widgets["label"]
    param_sliders = getattr(window, "param_sliders", None)
    if isinstance(param_sliders, dict):
        slider_data = param_sliders.get(param_key)
        if isinstance(slider_data, dict):
            return slider_data.get("label")
    return None


def update_engine_param_ui(window) -> None:
    """Parameter-Panel an die aktive Engine anpassen.

    1. Labels: Die Flag-Namen in Klammer folgen der Engine
       (-c <-> --max-context, --temp <-> --temperature,
       --repeat-penalty <-> --repetition-penalty, ...).
    2. Sichtbarkeit: llama.cpp-only-Parameter (BASELT_HIDDEN_PARAMS) werden
       im Basalt-Modus ausgeblendet — Basalt kennt sie nicht. -np und
       --max-running werden NICHT ueber dieselbe Zeile abgebildet
       (unterschiedliche Semantik, siehe BASALT-PLAN.md).

    Aufgerufen bei Modell-Auswahl, exe-Wechsel, Config-/Prozess-Load und
    Preset-Load. Toleriert Test-Fenster ohne vollstaendige UI: fehlende
    Widgets werden uebersprungen.
    """
    try:
        basalt = is_basalt_model(window)
        row_widgets = getattr(window, "param_row_widgets", None)
        if not isinstance(row_widgets, dict):
            row_widgets = {}
        # 1) Labels
        for param_key, basalt_flag in BASELT_PARAM_LABELS.items():
            label = _param_label_widget(window, param_key)
            if label is None:
                continue
            config = (getattr(window, "PARAM_DEFINITIONS", None) or {}).get(param_key, {})
            label_key = config.get("label_key", param_key)
            try:
                from core.i18n import I18nManager
                label_text = I18nManager.get_instance().gettext(label_key)
            except Exception:
                label_text = label_key
            flag = basalt_flag if basalt else param_key
            try:
                label.setText(f"{label_text} ({flag})")
            except Exception:
                pass
        # 2) Sichtbarkeit llama.cpp-only-Parameter
        visible = not basalt
        for param_key in BASELT_HIDDEN_PARAMS:
            widgets = row_widgets.get(param_key)
            if not isinstance(widgets, dict):
                continue
            for widget in widgets.values():
                if widget is not None:
                    try:
                        widget.setVisible(visible)
                    except Exception:
                        pass
        # 2b) Sichtbarkeit Basalt-only-Parameter (KV-Combo --kv): umgekehrte
        #     Regel — im llama.cpp-Modus ausgeblendet.
        for param_key in BASELT_ONLY_PARAMS:
            widgets = row_widgets.get(param_key)
            if not isinstance(widgets, dict):
                continue
            for widget in widgets.values():
                if widget is not None:
                    try:
                        widget.setVisible(basalt)
                    except Exception:
                        pass
        # 3) Directory-Feld + Header: Im Basalt-Modus zeigt das Feld den
        #    Basalt-Installations-Root (Header "Basalt directory"), im
        #    llama.cpp-Modus llama_cpp_path. Reine Anzeige — die echte
        #    Binary-Aufloesen bleibt in resolve_basalt()/get_binary_path().
        header = getattr(window, "exe_dir_header", None)
        exe_line = getattr(window, "exe_line", None)
        if header is not None or exe_line is not None:
            try:
                from core.i18n import I18nManager
                _gettext = I18nManager.get_instance().gettext
            except Exception:
                _gettext = lambda key: key
            if header is not None:
                try:
                    header.setText(_gettext(
                        "lbl_basalt_directory" if basalt else "lbl_exe_directory"))
                except Exception:
                    pass
            if exe_line is not None:
                try:
                    if basalt:
                        exe_line.setText(basalt_display_root(window))
                    else:
                        exe_line.setText(str(getattr(window, "llama_cpp_path", "") or ""))
                except Exception:
                    pass
        # 4) Engine-Display-Label (Name · Version · Build-Zeit) mitziehen —
        #    update_engine_param_ui ist der zentrale Aufrufpunkt bei jedem
        #    Engine-/Modell-Wechsel, damit das read-only Label nie veraltet.
        update_engine_display(window)
    except Exception:
        pass


def _basalt_kv_args(window) -> list:
    """--kv aus dem KV-Combo — nur bei Abweichung vom Default fp16.

    Gleiche Regel wie die Sampling-Slider: unangetastete Controls
    ueberschreiben Basalts modell-eigene Defaults nicht ("Each model takes
    its own --kv values" — Engine-Help). Liegt das Combo auf fp16, fehlt
    --kv im Base-Command und ein Custom-Commands-Feld-Eintrag laeuft via
    Dedupe-Mechanik ungestoert durch; weicht das Combo ab, gewinnt der
    Combo-Wert (BASELT_MANAGED_FLAGS-Dedupe).
    """
    try:
        param_sliders = getattr(window, "param_sliders", None)
        if not isinstance(param_sliders, dict):
            return []
        slider_data = param_sliders.get("--kv")
        if not isinstance(slider_data, dict):
            return []
        combo = slider_data.get("combo")
        if combo is None:
            return []
        value = (combo.currentText() or "").strip()
        if not value or value == BASELT_KV_DEFAULT:
            return []
        return ["--kv", value]
    except Exception:
        return []


def _basalt_max_running_args(window) -> list:
    """--max-running aus dem Slider — nur bei Abweichung vom Default 64.

    Default 64 heisst "so viele Laeufe, wie das Modell zulaesst": dann
    wird kein Flag gesendet und Basalts eigenes Default ("the model's
    most") greift — gleiche Regel wie Sampling-Slider und --kv. Ein
    fester Sende-Wert koennte das Modell-Cap ueberschreiten; Basalt
    lehnt Starts mit zu vielen Slots ab (Engine-Fehlermeldung nennt
    Modell + Limit); ueber dem Cap zu liegen ist eine bewusste
    Bedienungs-Entscheidung.
    """
    try:
        param_sliders = getattr(window, "param_sliders", None)
        if not isinstance(param_sliders, dict):
            return []
        slider_data = param_sliders.get("--max-running")
        if not isinstance(slider_data, dict):
            return []
        slider_widget = slider_data.get("slider")
        if slider_widget is None:
            return []
        value = int(slider_widget.value())
        if value == BASELT_MAX_RUNNING_DEFAULT:
            return []
        return ["--max-running", str(value)]
    except Exception:
        return []


def _parse_basalt_kv_values(help_text: "str | None") -> list:
    """KV-Werte aus dem Basalt-Engine-Help ziehen.

    Das --kv-Flag ist ein Engine-Flag (nicht in `serve --help`); sein Help
    listet die Wertezeilen als `--kv fp16|int8`, `--kv nvfp4`, ... —
    rohr-getrennte Alternativen werden aufgesplittet. Reihenhaltend,
    dedupliziert; leer wenn nichts gefunden.
    """
    import re
    values = []
    for match in re.finditer(r"--kv\s+([A-Za-z0-9_]+(?:\|[A-Za-z0-9_]+)*)", help_text or ""):
        for value in match.group(1).split("|"):
            if value and value not in values:
                values.append(value)
    return values


def update_basalt_kv_options(window) -> None:
    """KV-Combo mit den Werten aus dem Basalt-Binary-`--help` fuellen.

    Aufgerufen bei Basalt-Modell-Auswahl, Preset-Load und Config-Load.
    Schlägt das Parsen fehl (Binary nicht da, Help leer), bleibt die
    Fallback-Liste aus BASELT_PARAM_DEFINITIONS stehen. Der aktuell
    gewaehlte Wert ueberlebt die Neufuellung, wenn er noch gueltig ist;
    Signale sind blockiert (kein on_param_changed waehrend des Aufbuens —
    gleiches Muster wie update_cache_type_options).
    """
    try:
        if not is_basalt_model(window):
            return
        param_sliders = getattr(window, "param_sliders", None)
        if not isinstance(param_sliders, dict):
            return
        slider_data = param_sliders.get("--kv")
        if not isinstance(slider_data, dict):
            return
        combo = slider_data.get("combo")
        if combo is None:
            return
        values = list(BASELT_KV_FALLBACK)
        binary = (resolve_basalt(window).get("binary") or "").strip()
        if binary and Path(binary).is_file():
            try:
                proc = subprocess.run([binary, "--help"], capture_output=True,
                                      text=True, timeout=5)
                parsed = _parse_basalt_kv_values(proc.stdout or "")
                if parsed:
                    values = parsed
            except Exception:
                pass
        current = combo.currentText()
        combo.blockSignals(True)
        try:
            combo.clear()
            for value in values:
                combo.addItem(value)
            if current in values:
                combo.setCurrentIndex(combo.findText(current))
            else:
                default_idx = combo.findText(BASELT_KV_DEFAULT)
                combo.setCurrentIndex(default_idx if default_idx >= 0 else 0)
        finally:
            combo.blockSignals(False)
    except Exception:
        pass


def _basalt_sampling_args(window) -> list:
    """Basalt-Sampling-Flags aus den Slidern — nur bei Abweichung vom Default.

    Dieselben Slider-Quellen wie im llama.cpp-Zweig (--temp -> --temperature,
    --repeat-penalty -> --repetition-penalty, --top-p/--top-k/--min-p unveraendert).
    floats werden wie dort mit zwei Nachkommastellen formatiert, ints als
    Ganzzahl. Unangetastete Slider senden nichts — Basalts Modell-file-Defaults
    sollen nicht ueberschrieben werden, wenn der Nutzer sie nicht angefasst hat.
    Fehlende Widgets/Definitionen werden uebersprungen (Test-Fakes).
    """
    args = []
    param_sliders = getattr(window, "param_sliders", None)
    if not isinstance(param_sliders, dict):
        return args
    definitions = getattr(window, "PARAM_DEFINITIONS", None) or {}
    for param_key, (basalt_flag, is_float) in BASELT_SAMPLING_MAP.items():
        config = definitions.get(param_key)
        if not isinstance(config, dict):
            continue
        slider_data = param_sliders.get(param_key)
        if not isinstance(slider_data, dict):
            continue
        try:
            default = float(config.get("default", 0))
            if is_float:
                edit = slider_data.get("edit")
                if edit is None:
                    continue
                value = float(edit.text())
            else:
                slider_widget = slider_data.get("slider")
                if slider_widget is None:
                    continue
                value = float(slider_widget.value())
            if abs(value - default) <= 0.01:
                continue
            args.append(basalt_flag)
            args.append(f"{value:.2f}" if is_float else str(int(value)))
        except (ValueError, TypeError, AttributeError):
            continue
    return args


def _basalt_root(model_path: str = "", configured_binary: "str | None" = None):
    """Basalt-Installations-Root aufloesen oder None.

    Kandidaten (erste Trefferquelle mit <kandidat>/bin/basalt wins):
      - konfiguriertes Binary selbst bzw. dessen Elternverzeichnis
        (<root>/bin/basalt -> <root>)
      - Modellverzeichnis bzw. dessen Eltern (<root>/models/X.basalt -> <root>)
    """
    candidates = []
    if configured_binary:
        p = Path(configured_binary)
        candidates.append(p.parent if p.is_file() else p)
        candidates.append(p.parent.parent)
    if model_path:
        m = Path(model_path)
        candidates.append(m.parent)
        candidates.append(m.parent.parent)
    for directory in candidates:
        try:
            if (directory / "bin" / "basalt").is_file():
                return directory
        except OSError:
            continue
    return None


def basalt_display_root(window) -> str:
    """Anzeigewert fuer das Directory-Feld im Basalt-Modus: Installations-Root.

    Prioritaet: window.basalt_path (config-Key `basalt_path`; Binary
    `<root>/bin/basalt` -> `<root>`, Verzeichnis bleibt wie gesetzt),
    sonst aus dem Modellpfad abgeleiteter Root
    (<root>/models/X.basalt -> <root>), sonst leerer String.
    """
    configured = getattr(window, "basalt_path", None)
    if configured:
        p = Path(configured)
        if p.is_file() and p.parent.name == "bin":
            return str(p.parent.parent)
        return str(p)
    root = _basalt_root(getattr(window, "selected_model", "") or "", None)
    return str(root) if root else ""


def resolve_basalt(window) -> dict:
    """Basalt-Binary, Venv-Python und Installations-Root bestimmen.

    Binary-Prioritaet:
      1. window.basalt_path (config-Key `basalt_path`), wenn vorhanden
         (als Binary ODER als Installations-Root-Verzeichnis),
      2. <root>/bin/basalt, aus dem Modellpfad abgeleitet,
      3. `basalt` aus dem PATH, sonst nacktes "basalt".

    `--python` wird nur angehaengt wenn <root>/.venv/bin/python3 (oder python)
    existiert; sonst gilt Basalts eigener Default (.venv im Source-Tree,
    sonst python3).

    Returns:
        dict mit Keys: binary (str), python (str|None), root (str|None)
    """
    configured = getattr(window, "basalt_path", None)
    binary = None

    if configured:
        p = Path(configured)
        if p.is_file():
            binary = str(p)
        elif p.is_dir() and (p / "bin" / "basalt").is_file():
            binary = str(p / "bin" / "basalt")

    root = _basalt_root(getattr(window, "selected_model", "") or "", configured)
    if binary is None and root is not None:
        binary = str(root / "bin" / "basalt")
    if binary is None:
        binary = shutil.which("basalt") or "basalt"

    python = None
    if root is not None:
        for name in ("python3", "python"):
            candidate = root / ".venv" / "bin" / name
            if candidate.is_file():
                python = str(candidate)
                break

    return {"binary": binary, "python": python, "root": str(root) if root else None}



def get_current_args(window) -> list:
    """Baut Parameterliste für llama.cpp Prozess aus UI-Werten.
    
    Args:
        window: llauncher main window instance mit param_sliders, PARAM_DEFINITIONS, etc.
        
    Returns:
        list: Kommandozeilen-Parameter als String-Liste
    """
    if is_basalt_model(window):
        # Basalt-Engine: `basalt serve MODEL.basalt [--python PY]`.
        # Das Modell ist ein POSITIONALES Argument — weder `-m` (llama.cpp)
        # noch `--model`. Basalt kennt keine der llama.cpp-Parameter unten
        # (-ngl, --cache-type-*, --mmproj, --slot-save-path, ...), daher
        # EARLY RETURN. Der Context-Size-Slider-Wert wird als
        # --max-context angehaengt (llama.cpp-Aequivalent: -c). Die
        # Sampling-Slider (--temp, --top-p, --top-k, --min-p,
        # --repeat-penalty) werden ueber BASELT_SAMPLING_MAP als Basalt-Flags
        # (--temperature, --repetition-penalty, ...) gesendet — nur bei
        # Abweichung vom Default. Uebrige Basalt-eigene Tuning-Flags
        # (--port, --kv, --ple-io, --vision, --alias, --max-running, ...)
        # kommen aus dem Custom-Commands-Feld (angehaengt von
        # get_full_args()).
        info = resolve_basalt(window)
        args = [info["binary"], "serve"]
        if window.selected_model:
            args.append(str(window.selected_model))
        if info.get("python"):
            args.extend(["--python", info["python"]])
        ctx_value = _get_context_size(window)
        if ctx_value is not None:
            args.extend(["--max-context", str(ctx_value)])
        args.extend(_basalt_kv_args(window))
        args.extend(_basalt_max_running_args(window))
        args.extend(_basalt_sampling_args(window))
        return args

    # llama.cpp-Engine: Binary + `-m <modell>` (bisheriges Verhalten).
    # get_binary_path() loest das llama-server-Binary auf (selected_executable
    # bzw. exe_line/llama_cpp_path-Suche); der Fallback konstruiert den
    # klassischen Pfad unter build/bin/.
    binary = get_binary_path(window)
    args = [binary or str(Path(window.llama_cpp_path) / "build" / "bin" / "llama-server")]
    # Modell-Pfad (nur einmal!)
    if window.selected_model:
        args.extend(["-m", window.selected_model])
    
    # mmproj für Vision-Modelle
    mmproj_text = window.mmproj_line.text().strip()
    if mmproj_text:
        mmproj_path = Path(mmproj_text)
        if not mmproj_path.is_absolute():
            mmproj_path = Path(window.model_directory) / mmproj_path
        if mmproj_path.exists():
            args.extend(["--mmproj", str(mmproj_path)])
    
    # Parameter aus Slidern (nur wenn vom Default abweichen)
    for param_key, config in window.PARAM_DEFINITIONS.items():
        if param_key not in window.param_sliders:
            continue
        slider = window.param_sliders[param_key]
        
        if config.get("type") == "float_slider":
            # Float-Slider: Wert aus Edit-Widget lesen
            value_edit = slider["edit"]
            try:
                value = float(value_edit.text())
            except ValueError:
                continue
            
            if abs(value - config["default"]) > 0.01:
                args.append(param_key)
                args.append(f"{value:.2f}")
        
        elif config.get("type") == "combo":
            # ComboBox – Wert als String lesen
            combo = slider["combo"]
            value = combo.currentText()
            # cache-type-k/v immer explizit setzen (nicht nur bei Abweichung vom Default)
            if param_key in ("--cache-type-k", "--cache-type-v"):
                args.append(param_key)
                args.append(value)
            elif value != config["default"]:
                args.append(param_key)
                args.append(value)
        
        elif config.get("type") in ("text_input", "path_input", "file_input"):
            # Textfeld, Pfad oder Datei-Eingabe – Wert als String lesen
            # WICHTIG: benchmark_file_path NICHT in Command Line (nur für Benchmark)
            if param_key == "benchmark_file_path":
                continue
            
            text_edit = slider["edit"]
            value = text_edit.text()
            
            # --slot-save-path IMMER hinzufügen (auch wenn Default), damit llama.cpp
            # den Wert explizit setzen kann (nicht nur wenn != default)
            if param_key == "--slot-save-path":
                if value:
                    args.append(param_key)
                    args.append(value)
            elif value and value != config["default"]:
                args.append(param_key)
                args.append(value)
        
        else:
            # Integer-Slider
            if isinstance(slider, dict):
                # Direkt vom Slider-Widget lesen – das Edit-Feld kann veraltet sein
                # aufgrund von Signal-Timing (textChanged → handler → setValue → valueChanged
                # → sync_from_slider), wo get_current_args() das Edit liest BEVOR sync
                # vom slider.valueChanged-Sync den Text aktualisiert hat.
                edit_widget = slider.get("edit")
                slider_widget = slider.get("slider")
                
                if slider_widget:
                    raw_value = slider_widget.value()
                    multiplier = config.get("multiplier", 1.0)
                    # Durch Multiplikator teilen für user-facing value
                    if multiplier > 1.0:
                        value = raw_value // int(multiplier)
                    else:
                        value = raw_value
                    # Edit-Feld mit Slider-Wert syncen (Display-Update als Side-Effect)
                    if edit_widget:
                        if multiplier > 1.0:
                            edit_widget.setText(f"{value:.2f}")
                        elif (param_key == "-ngl"
                              and hasattr(window, "ngl_all_checkbox")
                              and window.ngl_all_checkbox.isChecked()):
                            # "all"-Checkbox angekreuzt: Edit muss "all" zeigen
                            # und nicht die Slider-Zahl (0) — sonst überschreibt
                            # jeder on_param_changed-Aufruf das Preset-Zeichen "all".
                            edit_widget.setText("all")
                        else:
                            edit_widget.setText(str(value))
                else:
                    value = 0
            else:
                value = slider.value()
            
            # -c (context_size): IMMER zum Kommando hinzufügen – der Default
            # ist das Modell's context_length (ctx_length), nicht 4096.
            # Der Wert auf dem Slider ist die gewählte Kontextgröße.
            if param_key == "-c":
                args.append(param_key)
                args.append(str(value))
            
            # Sonderfall: -ngl mit "all" Checkbox
            elif param_key == "-ngl":
                if hasattr(window, "ngl_all_checkbox") and window.ngl_all_checkbox.isChecked():
                    args.append(param_key)
                    args.append("all")
                elif value != config["default"]:
                    args.append(param_key)
                    args.append(str(value))
            elif value != config["default"]:
                args.append(param_key)
                args.append(str(value))
    
    return args


def _split_quoted_segments(line: str) -> list:
    """Split one line into whitespace-separated segments, respecting quotes.

    Quote characters are PRESERVED in the segments (only used for grouping),
    so inner quotes of unquoted JSON like ``{"a":"b"}`` survive intact and
    backslashes are never eaten (unlike shlex). Quoted sections never split
    on whitespace: ``'{"think": false}'`` stays ONE segment.
    """
    segments = []
    current = []
    quote = None  # active quote character (' or ") or None
    for ch in line:
        if quote:
            current.append(ch)
            if ch == quote:
                quote = None
        elif ch in ('"', "'"):
            quote = ch
            current.append(ch)
        elif ch.isspace():
            if current:
                segments.append(''.join(current))
                current = []
        else:
            current.append(ch)
    if current:
        segments.append(''.join(current))
    return segments


def _strip_segment_quotes(segment: str) -> str:
    """Strip surrounding quotes from a segment (old parser semantics).

    - Whole segment quoted (``"value"`` / ``'value'``): strip the pair.
    - ``--flag="value with spaces"`` (``=`` before any whitespace): strip
      quotes around the value portion only.
    """
    if len(segment) >= 2:
        if (segment.startswith("'") and segment.endswith("'")) or \
           (segment.startswith('"') and segment.endswith('"')):
            return segment[1:-1]
    eq_idx = segment.find('=')
    ws_idx = next((i for i, ch in enumerate(segment) if ch.isspace()), len(segment))
    if eq_idx != -1 and segment.startswith('-') and eq_idx < ws_idx:
        value_part = segment[eq_idx + 1:]
        if len(value_part) >= 2:
            if (value_part.startswith("'") and value_part.endswith("'")) or \
               (value_part.startswith('"') and value_part.endswith('"')):
                return segment[:eq_idx + 1] + value_part[1:-1]
    return segment


def _parse_custom_commands_text(text):
    """Parses custom command text field content into a list of command-line arguments.

    Quote-aware split per line: a line may carry MULTIPLE flags
    (``--port 8080 --kv int8`` -> 4 argv items, the old parser capped each
    line at key+rest and swallowed everything after the first flag into one
    value). Quoted values with spaces stay ONE argv element, ``--flag=value``
    stays a single token. Lines starting with '#' are comments.

    Args:
        text: String content from custom_cmd_edit QTextEdit

    Returns:
        list: List of command-line argument strings
    """
    if not text or not text.strip():
        return []

    args = []
    for line in text.strip().split('\n'):
        line = line.strip()
        if not line or line.startswith('#'):  # Skip empty lines and comments
            continue
        for segment in _split_quoted_segments(line):
            args.append(_strip_segment_quotes(segment))

    return args


# Flags, die der Basalt-Base-Command aus Slidern/Combos liefert und die
# daher im Custom-Commands-Feld dedupliziert werden (Widget-Wert gewinnt).
# --kv stammt aus dem KV-Combo, --max-running aus dem Slider (beide nur
# bei Abweichung vom Default gesendet — liegt das Widget auf Default,
# laeuft ein Custom-Eintrag durch).
BASELT_MANAGED_FLAGS = {"--max-context", "--kv", "--max-running"} | {
    flag for flag, _is_float in BASELT_SAMPLING_MAP.values()
}


def _dedupe_custom_managed(base_args: list, custom_args: list, managed_flags) -> list:
    """Einträge fuer `managed_flags` entfernen, wenn base_args sie bereits liefert.

    Slider-gelieferte Flags (Basalt: --max-context + Sampling-Flags) duerfen
    im Custom-Commands-Feld nicht doppelt auftauchen — der Slider-Wert
    gewinnt. Dedupliziert wird nur, wenn base_args das Flag tatsaechlich
    liefert (bei Abweichung vom Default), damit benutzerdefinierte Einträge
    fuer ungelieferte Flags unangetastet bleiben. Beide Formen werden
    behandelt: `--flag value` (Wert-Element geht mit weg) und `--flag=value`.
    """
    provided = {tok for tok in base_args if tok in managed_flags}
    if not provided or not custom_args:
        return custom_args
    result = []
    skip_value = False
    for tok in custom_args:
        if skip_value:
            skip_value = False
            continue
        if tok in provided:
            skip_value = True  # Wert-Element gleich mit ueberspringen
            continue
        if any(tok.startswith(f + "=") for f in provided):
            continue  # Ein-Token-Form ohne separates Wert-Element
        result.append(tok)
    return result


def get_full_args(window) -> list:
    """Baut die vollständige argv-Liste aus UI-Werten + Custom Commands.

    Liefert die Argumente als Liste — ohne String-Roundtrip. Damit bleiben
    Werte mit Leerzeichen (z.B. --chat-template-kwargs '{"think": false}')
    als EIN argv-Element erhalten. build_full_command() ist nur für die
    Anzeige gedacht; für die Ausführung immer diese Funktion verwenden.

    Args:
        window: llauncher main window instance

    Returns:
        list: Kommandozeilen-Argumente als String-Liste (argv)
    """
    args = get_current_args(window)

    # Custom Commands Feld auslesen (benutzerdefinierte Kommandozeilen-Argumente)
    if hasattr(window, 'custom_cmd_edit') and window.custom_cmd_edit:
        custom_text = window.custom_cmd_edit.toPlainText()
        custom_args = _parse_custom_commands_text(custom_text)
        # Slider-gelieferte Flags deduplizieren (Basalt: --max-context +
        # Sampling-Flags; Slider-Wert gewinnt). Bewusst NUR im Basalt-Modus:
        # --top-p/--top-k/--min-p haben in beiden Engines denselben Namen,
        # und im llama.cpp-Modus sollen benutzerdefinierte Einträge
        # unangetastet durchlaufen (BASALT-PLAN.md, Item 8c).
        if is_basalt_model(window):
            custom_args = _dedupe_custom_managed(args, custom_args, BASELT_MANAGED_FLAGS)
        args.extend(custom_args)

    return args


def build_full_command(window, external_args: dict = None) -> str:
    """Vollständige Kommandozeile als String bauen.
    
    Priorität:
    1. Echte Kommandozeile vom externen Runner (falls vorhanden)
    2. Echte Kommandozeile vom ProcessRunner (falls vorhanden)
    3. UI-Werte zusammengesetzt (Fallback)
    
    Args:
        window: llauncher main window instance
        external_args: Dict von externen Parametern (nicht in APP verwaltbar)
        
    Returns:
        str: Vollständige Kommandozeile als String (ohne shlex.quote für UI-Display)
    """
    # 1. Versuche externe Runner args (für externe Prozesse)
    if hasattr(window, 'external_runner_args') and window.external_runner_args:
        return " ".join(window.external_runner_args)
    
    # 2. Versuche ProcessRunner (für interne Prozesse)
    if hasattr(window, 'process_runner') and window.process_runner:
        try:
            real_args = window.process_runner.get_args_from_proc()
            if real_args:
                return " ".join(real_args)
        except Exception:
            pass
    
    # 3. Fallback: UI-Werte zusammengesetzt + externe Args (aus Custom Commands Feld)
    return " ".join(get_full_args(window))


# ---------------------------------------------------------------------------
# Versions-Fingerprint fuer den Debug-Output: beantwortet "for all times"
# welche Code-Version die GUI ausfuehrt (Git-Branch/Commit + dirty), ob die
# Quelldatei NEUER ist als der GUI-Start (dann haelt sie alten Code im
# Speicher -> Neustart noetig), und welches Engine-Binary inklusive
# Modifikationszeit gestartet wird.
# ---------------------------------------------------------------------------
_GUI_START = datetime.now()
_GIT_FINGERPRINT: "str | None" = None


def _code_fingerprint() -> str:
    """Git-Branch@Commit + dirty-Flag des Repos, in dem diese Datei liegt."""
    global _GIT_FINGERPRINT
    if _GIT_FINGERPRINT is not None:
        return _GIT_FINGERPRINT
    repo = Path(__file__).resolve().parent.parent  # Repo-Wurzel (Modul liegt in engines/)

    def git(*args):
        try:
            r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=3)
            return r.stdout.strip() if r.returncode == 0 else ""
        except Exception:
            return ""

    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    head = git("rev-parse", "--short", "HEAD")
    dirty = "dirty" if git("status", "--porcelain") else "clean"
    _GIT_FINGERPRINT = f"{branch or 'kein Git'}@{head or '?'} ({dirty})"
    return _GIT_FINGERPRINT


def _version_line() -> str:
    """Eine Zeile: Git-Fingerprint + Source-mtime vs. GUI-Start + Warnung."""
    src = Path(__file__)
    try:
        mod = datetime.fromtimestamp(src.stat().st_mtime)
        mod_str = f"{mod:%Y-%m-%d %H:%M:%S}"
    except OSError:
        mod, mod_str = None, "?"
    line = f"Code: {_code_fingerprint()} | {src.name} mod {mod_str} | GUI-Start {_GUI_START:%Y-%m-%d %H:%M:%S}"
    if mod and mod > _GUI_START:
        line += "  << ACHTUNG: Datei neuer als GUI-Start — alter Code im Speicher, GUI neu starten!"
    return line


def _binary_suffix(window) -> str:
    """Geloestes Engine-Binary + dessen Modifikationszeit an die Engine-Zeile."""
    try:
        if is_basalt_model(window):
            p = resolve_basalt(window).get("binary") or ""
        else:
            p = get_binary_path(window) or ""
        if not p:
            return " | Binary: (kein Pfad geloest)"
        try:
            mt = datetime.fromtimestamp(Path(p).stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            return f" | Binary: {p} [mod {mt}]"
        except OSError:
            return f" | Binary: {p} (nicht gefunden)"
    except Exception:
        return ""


def on_param_changed(window) -> None:
    """Debug-Output live aktualisieren wenn sich ein Parameter ändert.
    
    KV-Cache-Werte und Kommandozeile werden als einzige Zeilen ausgegeben
    (keine Historie, alte Inhalte werden überschrieben).
    
    Args:
        window: llauncher main window instance
    """
    # Guard: Überspringen wenn cache-type Optionen gerade aktualisiert werden
    if getattr(window, '_updating_cache_type', False):
        return
    
    # Prüfen ob param_sliders initialisiert ist (kann None sein während init_ui)
    if not hasattr(window, 'param_sliders') or window.param_sliders is None:
        return
    
    # Alle Sliders müssen existieren und initialisiert sein
    for param_key in window.PARAM_DEFINITIONS.keys():
        if param_key not in window.param_sliders:
            continue
        slider = window.param_sliders[param_key]
        config = window.PARAM_DEFINITIONS[param_key]
        
        try:
            if config.get("type") == "float_slider":
                if "edit" not in slider or not slider["edit"]:
                    return
            elif config.get("type") in ("text_input", "path_input"):
                if "edit" not in slider or not slider["edit"]:
                    return
            elif config.get("type") == "slider":
                if isinstance(slider, dict) and "slider" not in slider:
                    return
            # combo, text_input (path_input handled above), file_input: keine extra Prüfung
        except (KeyError, AttributeError):
            return
    
    # KV-Cache-Werte lesen
    cache_type_k = ""
    cache_type_v = ""
    for combo_key in ("--cache-type-k", "--cache-type-v"):
        if combo_key in window.param_sliders and "combo" in window.param_sliders[combo_key]:
            val = window.param_sliders[combo_key]["combo"].currentText()
            if combo_key == "--cache-type-k":
                cache_type_k = val
            else:
                cache_type_v = val

    # Debug-Feld leeren und Versions-Fingerprint + KV/Engine-Zeile + Kommando schreiben
    try:
        window.debug_text.clear()
        window.debug_text.append(_version_line())
        if is_basalt_model(window):
            # Engine-Marker: macht sofort sichtbar, welcher Zweig aktiv ist
            # (und ob die laufenade GUI-Instanz ueberhaupt diesen Code hat).
            window.debug_text.append("Engine: basalt serve" + _binary_suffix(window))
        else:
            window.debug_text.append(f"KV-K: {cache_type_k} | KV-V: {cache_type_v}" + _binary_suffix(window))
    except Exception:
        pass

    # Command direkt aus UI-Werten bauen — ohne laufenden Prozess zu berücksichtigen.
    # get_full_args() liefert dieselbe argv-Liste wie der echte Start (inkl.
    # Dedupe von --max-context gegen das Custom-Commands-Feld).
    args = get_full_args(window)

    window.debug_text.append(" ".join(args))


# The following _append_vram_estimate function was replaced by live GPU stats in
# window.update_gpu_display(). Kept for reference but no longer called.


def _append_vram_estimate(window) -> None:
    """Append a compact VRAM estimation line to debug output.

    Uses the cached _model_info dict set by llauncher.on_model_selected().
    """
    info = getattr(window, '_model_info', None)
    if not info or not info.get('file_size'):
        return

    try:
        from engines.gguf_utils import read_gpu_vram, estimate_vram
    except ImportError:
        return

    # Read current params
    param_sliders = getattr(window, 'param_sliders', {})
    if not param_sliders:
        return

    ctx_size = 4096
    c_slider = param_sliders.get("-c", {})
    if c_slider:
        s = c_slider.get("slider")
        if s:
            ctx_size = s.value()

    ngl = 0
    ngl_slider = param_sliders.get("-ngl", {})
    if ngl_slider:
        s = ngl_slider.get("slider")
        if s:
            ngl = s.value()
        if hasattr(window, "ngl_all_checkbox") and window.ngl_all_checkbox.isChecked():
            ngl = -1

    np_slots = 1
    np_slider = param_sliders.get("-np", {})
    if np_slider:
        s = np_slider.get("slider")
        if s:
            np_slots = s.value()

    k_combo = param_sliders.get("--cache-type-k", {}).get("combo")
    cache_type_k = k_combo.currentText() if k_combo else "f16"
    v_combo = param_sliders.get("--cache-type-v", {}).get("combo")
    cache_type_v = v_combo.currentText() if v_combo else "f16"

    if ngl == 0:
        return  # CPU mode — no VRAM needed

    try:
        vbr_cal = getattr(window, '_calibrated_v_bytes', None)
        vram = estimate_vram(
            model_info=info,
            ngl=ngl,
            ctx_size=ctx_size,
            np_slots=np_slots,
            cache_type_k=cache_type_k,
            cache_type_v=cache_type_v,
            vbr_calibrated_v_bytes=vbr_cal,
        )
        total_mb = vram["total_vram_mb"]
        model_mb = vram["model_vram_mb"]
        cache_mb = vram["cache_vram_mb"]
        total_gb = total_mb / 1024

        gpu = read_gpu_vram()
        if gpu:
            free_mb = gpu["free_mb"]
            if total_mb <= free_mb:
                status = "✓"  # fits
            elif total_mb <= gpu["total_mb"]:
                status = "⚠"  # partial
            else:
                status = "✗"  # no fit
            vram_line = f"VRAM: {total_gb:.2f} GB (model {model_mb:.0f} MB + cache {cache_mb:.1f} MB) | GPU free: {free_mb} MB {status}"
        else:
            vram_line = f"VRAM: {total_gb:.2f} GB (model {model_mb:.0f} MB + cache {cache_mb:.1f} MB) | GPU query unavailable"

        ngl_display = "all" if ngl < 0 else str(ngl)
        vram_line += f" [ngl={ngl_display}, ctx={ctx_size}, slots={np_slots}]"
        window.debug_text.append(vram_line)
    except Exception:
        pass  # Silent fail — don't break debug output
