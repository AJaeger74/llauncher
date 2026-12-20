#!/usr/bin/env python3
"""
llauncher – Storage Utilities
JSON I/O für Config, Presets und Benchmarks.
Unabhängig von PyQt6, kann unit-getestet werden.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from PyQt6.QtCore import Qt


# Konstanten für Dateipfade (müssen mit llauncher.py übereinstimmen)
CONFIG_DIR = Path.home() / ".llauncher"
CONFIG_FILE = CONFIG_DIR / "config.json"
PRESETS_FILE = CONFIG_DIR / "presets.json"
BENCHMARKS_FILE = CONFIG_DIR / "benchmarks.json"


def ensure_config_dir():
    """Stellt sicher dass das Konfigurationsverzeichnis existiert."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)


def _default_build_env() -> dict:
    """Standard-Build-Environment-Vars fuer neue Configs."""
    if sys.platform == "darwin":
        return {}
    return {
        "CC": "/usr/bin/gcc-12",
        "CXX": "/usr/bin/g++-12",
        "CUDAHOSTCXX": "/usr/bin/g++-12",
    }


def ensure_default_keys(config: dict) -> dict:
    """Fügt fehlende Default-Keys zur Config hinzu und speichert sie.

    Gibt die Config zurück (identisch oder erweitert).
    """
    if "build_env" not in config:
        config["build_env"] = _default_build_env()
        try:
            ensure_config_dir()
            with open(CONFIG_FILE, "w") as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
        except (OSError, IOError):
            pass  # Kann nicht schreiben - kein Crash
    return config


# ────────────────────────────────────────────────────────────────
# Config (config.json)
# ────────────────────────────────────────────────────────────────

def save_config(config_updates: dict) -> None:
    """Partiell Config aktualisieren (bestehende Werte erhalten)."""
    ensure_config_dir()
    
    # Bestehende Config laden oder leeres Dict verwenden
    existing_config = load_config()
    
    # Updates anwenden
    existing_config.update(config_updates)
    
    # Gespeicherte Config schreiben
    with open(CONFIG_FILE, "w") as f:
        json.dump(existing_config, f, indent=2)


def load_config() -> dict:
    """Config aus config.json laden, leeres Dict wenn nicht vorhanden.
    Fuegt automatisch fehlende Default-Keys hinzu und persistiert sie.
    """
    if not CONFIG_FILE.exists():
        config = {}
    else:
        with open(CONFIG_FILE, "r") as f:
            config = json.load(f)
    return ensure_default_keys(config)


def load_build_env() -> dict:
    """Lade build environment vars aus config.json.
    
    Fuegt automatisch den build_env-Key hinzu falls er fehlt.
    """
    config = load_config()
    build_env = config.get("build_env", {})
    if isinstance(build_env, dict):
        return build_env
    return {}

# ────────────────────────────────────────────────────────────────
# Presets (presets.json)
# ────────────────────────────────────────────────────────────────

def save_presets(presets: dict) -> None:
    """Presets-Dict in presets.json schreiben."""
    ensure_config_dir()
    with open(PRESETS_FILE, "w") as f:
        json.dump(presets, f, indent=2)


def load_presets() -> dict:
    """Presets aus presets.json laden, leeres Dict wenn nicht vorhanden.
    
    Unterstützt zwei Formate:
    1. {"presets": [...]} - Liste in "presets" Key
    2. {"name": {...}, ...} - Dict direkt
    """
    if not PRESETS_FILE.exists():
        return {}
    
    try:
        with open(PRESETS_FILE, "r") as f:
            data = json.load(f)
        
        # Format 1: {"presets": [...]}
        if "presets" in data and isinstance(data["presets"], list):
            # Konvertiere Liste in Dict mit Namen als Key
            return {p["name"]: p for p in data["presets"] if "name" in p}
        
        # Format 2: {"name1": {...}, "name2": {...}}
        if isinstance(data, dict):
            return data
        
        # Fallback
        return {}
    except (json.JSONDecodeError, KeyError):
        return {}


def load_preset_by_name(name: str) -> Optional[dict]:
    """Einzelnes Preset nach Namen laden.
    
    Args:
        name: Name des Presets (case-sensitive, muss exakt matchen)
    
    Returns:
        Preset-Dict wenn gefunden, None sonst
    """
    if not name:
        return None
    
    presets = load_presets()
    return presets.get(name)


# ────────────────────────────────────────────────────────────────
# Benchmarks (benchmarks.json)
# ────────────────────────────────────────────────────────────────

def save_benchmarks(benchmarks: list) -> None:
    """Benchmarks-Liste in benchmarks.json schreiben."""
    ensure_config_dir()
    with open(BENCHMARKS_FILE, "w") as f:
        json.dump(benchmarks, f, indent=2)


def load_benchmarks() -> list:
    """Benchmarks aus benchmarks.json laden, leere Liste wenn nicht vorhanden."""
    if not BENCHMARKS_FILE.exists():
        return []
    with open(BENCHMARKS_FILE, "r") as f:
        return json.load(f)


# ────────────────────────────────────────────────────────────────
# Utility: Preset anwenden (benötigt llauncher-Instanz)
# ────────────────────────────────────────────────────────────────

def apply_preset(window, preset: dict, name: Optional[str] = None):
    """
    Ein Preset auf eine llauncher-Instanz anwenden.
    
    Args:
        window: llauncher Instanz
        preset: Dict mit Preset-Daten (llama_cpp_path, params, etc.)
    """
    from engines.gguf_utils import check_model_architecture, get_model_info as gguf_get_model_info, get_binary_path
    from engines.basalt_utils import read_model_context_length

    # Flag: verhindern dass on_model_selected() den Context-Size Slider überschreibt
    window.loading_preset = True

    # Debug-Meldungen sammeln: on_param_changed leert debug_text bei jeder
    # Widget-Änderung im Params-Loop — angehängt wird erst am Ende, sonst
    # verschluckt der Loop die Meldungen wieder.
    preset_debug_messages = []

    # mmproj-Feld leeren VOR dem Preset-Load, damit kein alter Wert persistiert
    if hasattr(window, 'mmproj_line'):
        window.mmproj_line.setText("")

    # Pfade setzen (volle Pfade!). Basalt-Presets tragen den
    # Installations-Root unter `basalt_path` statt `llama_cpp_path` —
    # dann bleibt llama_cpp_path unangetastet (es gehört zum
    # llama.cpp-Modus). Die Anzeige im Directory-Feld setzt am Ende
    # update_engine_param_ui() (Basalt-Root aus basalt_path/Modellpfad).
    preset_basalt_path = preset.get("basalt_path")
    preset_model = str(preset.get("selected_model", "") or "")
    if preset_basalt_path or preset_model.lower().endswith(".basalt"):
        if preset_basalt_path:
            window.basalt_path = preset_basalt_path
    else:
        llama_path = preset.get("llama_cpp_path", str(Path.home() / "llama.cpp"))

        window.llama_cpp_path = llama_path

        # UI-Textfelder aktualisieren
        if Path(llama_path).exists():
            window.exe_line.setText(llama_path)
    
    model_dir = preset.get("model_directory", str(Path.home() / "models"))
    if Path(model_dir).exists():
        window.model_directory = model_dir  # Internes Attribut aktualisieren
        window.model_line.setText(model_dir)

    # Engine-Zustand aus dem Preset ableiten (Es gibt keine Combo-Auswahl
    # mehr). detect_engine priorisiert Modell-Endung > selected_executable >
    # basalt_path — alle drei muesssen damit konsistent aus dem Preset
    # gesetzt werden, sonst dominiert der Zustand der VORANGEIORGANISCHTEN
    # Session (altes .basalt-Modell, altes basalt-Exe, altes basalt_path)
    # und die Engine des Presets greift nicht.
    preset_model_now = str(preset.get("selected_model", "") or "")
    if preset_model_now:
        window.selected_model = preset_model_now
    preset_exe = preset.get("selected_exe")
    preset_exe_is_basalt = bool(preset_exe) and \
        Path(preset_exe).name.lower() == "basalt"
    preset_is_basalt = bool(preset.get("basalt_path")) \
        or preset_model_now.lower().endswith(".basalt") \
        or preset_exe_is_basalt
    if preset_is_basalt:
        if preset.get("basalt_path"):
            window.basalt_path = preset["basalt_path"]
        if preset_exe_is_basalt:
            window.selected_executable = preset_exe
        else:
            # Preset traegt kein brauchbares basalt-Binary — aus
            # basalt_path/Modellpfad ableiten (resolve_basalt), sonst
            # nackter Name (detect_engine + get_binary_path kommen damit
            # klar; PATH-Suche greift in get_binary_path).
            try:
                from engines.command_builder import resolve_basalt
                window.selected_executable = \
                    resolve_basalt(window).get("binary") or "basalt"
            except Exception:
                window.selected_executable = "basalt"
    else:
        # llama.cpp-Preset: Preset-Exe (falls vorhanden) gewinnt, sonst
        # die klassische Binary unter dem llama_cpp_path des Presets
        # (get_binary_path faellt auf die Verzeichnis-Suche zurueck,
        # wenn der Pfad nicht existiert).
        window.selected_executable = preset_exe or str(
            Path(window.llama_cpp_path) / "build" / "bin" / "llama-server")
    # Engine-Zustand persistieren, damit ein Neustart nicht auf die alte
    # Config-Engine zurueckfaellt (selected_executable ist der
    # Engine-/Exe-CARRIER der Config).
    try:
        cfg_updates = {"selected_executable": window.selected_executable}
        if preset_is_basalt:
            if getattr(window, "basalt_path", None):
                cfg_updates["basalt_path"] = window.basalt_path
        else:
            cfg_updates["llama_cpp_path"] = window.llama_cpp_path
        save_config(cfg_updates)
    except Exception:
        pass
    # Engine-Display + Cache-Typen + Panel auf das Preset nachziehen.
    if hasattr(window, "apply_engine_mode"):
        window.apply_engine_mode()
    window.update_model_dropdown()
    
    # Preset -c Wert auslesen (für Slider-Maximum-Berechnung)
    preset_params = preset.get("params", {})
    preset_c_value = preset_params.get("-c")
    preset_c = int(preset_c_value) if preset_c_value is not None else None

     # KV Cache Type-Dropdowns neu parsen (BEVOR params angewendet werden!)
    # window.llama_cpp_path ist ab Zeile 131 gesetzt
    # model_combo Signale blockieren damit on_model_selected() update_cache_type_options()
    # NICHT dazwischenfunkt und die Comboboxen überschreibt
    model_signals_blocked = False
    if hasattr(window, 'model_combo'):
        window.model_combo.blockSignals(True)
        model_signals_blocked = True

    preset_cache_values = {}
    for cache_key in ("--cache-type-k", "--cache-type-v"):
        if cache_key in preset_params and preset_params[cache_key]:
            # Normalisiere den Key auf "cache-type-k" / "cache-type-v" für update_cache_type_options
            norm_key = cache_key.lstrip("-").replace("-", "-")
            preset_cache_values[norm_key] = preset_params[cache_key]
    # WICHTIG: update_cache_type_options() wird HINTER dem Executable-Select aufgerufen,
    # weil der erste Aufruf mit nur dem llama_cpp_path-Verzeichnis (kein Binary) scheitert.
    # Der zweite Aufruf (nach Zeile ~220) macht das Parsing mit dem echten Executable-Pfad.

    # Nach dem Engine-Mode-Refresh: vollen Binary-Pfad konstruieren und
    # cache-type --help mit den Preset-Werten parsen.
    full_exe = None

    # 1. Versuche selected_exe aus dem Preset (voller Pfad)
    selected_exe = preset.get("selected_exe")
    if selected_exe:
        full_exe = Path(selected_exe)
        if not full_exe.exists():
            exe_name = full_exe.name
            full_exe = Path(window.llama_cpp_path) / exe_name
            if not full_exe.exists():
                full_exe = Path(window.llama_cpp_path) / "build" / exe_name
            if not full_exe.exists():
                full_exe = Path(window.llama_cpp_path) / "build" / "bin" / exe_name

    # 2. Fallback: selected_exe nicht im Preset ODER Pfad-Auflösung
    # fehlgeschlagen → engine-abhaengig auto-gelöstes Binary
    if full_exe is None or not full_exe.exists():
        resolved = get_binary_path(window)
        if resolved:
            full_exe = Path(resolved)

    if full_exe is not None and full_exe.exists() and hasattr(window, 'update_cache_type_options'):
        window.update_cache_type_options(str(full_exe.resolve()), preset_cache_values if preset_cache_values else None)

    # Modell auswählen (voller Pfad)
    selected_model = preset.get("selected_model")
    preset_model_in_combo = False
    sys.stderr.write(f"[preset] selected_model from preset dict: {selected_model}\n")
    if selected_model and Path(selected_model).exists():
        model_name = Path(selected_model).name

        # Find by UserRole (clean filename), not display text (which includes size)
        idx = -1
        for i in range(window.model_combo.count()):
            if window.model_combo.itemData(i, role=Qt.ItemDataRole.UserRole) == model_name:
                idx = i
                break

        if idx >= 0:
            # Kontextlänge lesen (GGUF oder Basalt) und Slider-Maximum VOR dem
            # Parameter-Loop setzen (verhindert dass Qt den Wert clampt wenn
            # setValue() aufgerufen wird)
            ctx_length = read_model_context_length(selected_model)
            # Wenn Preset ein höheres -c definiert als Modell-Maximum, Slider-Max auf Preset-Wert heben
            if ctx_length and ctx_length > 0 and "-c" in window.param_sliders:
                effective_max = max(ctx_length, preset_c) if preset_c else ctx_length
            else:
                effective_max = None
            if effective_max:
                slider_data = window.param_sliders["-c"]
                slider_data["slider"].setMaximum(effective_max)

            window.model_combo.setCurrentIndex(idx)
            preset_model_in_combo = True
        else:
            # Modell nicht im Dropdown gefunden — trotzdem selected_model setzen und warnen
            window.selected_model = str(Path(selected_model).resolve())
            from core.i18n import I18nManager
            _gettext = I18nManager.get_instance().gettext
            preset_debug_messages.append(
                f"  ⚠️ {_gettext('msg_model_not_in_dropdown').format(model_name=model_name)}")

        # Architektur-Prüfung: IMMER durchführen (auch wenn Modell nicht im Dropdown war).
        # Nur statische Liste — ein Treffer bedeutet "nicht bekannt", kein harter Fehler.
        # Autoritativ ist der Binary-Dry-Run im Pre-Start-Check.
        try:
            model_info = gguf_get_model_info(selected_model)
            arch = (model_info.get('arch') or 'unknown').strip('\x00 ')
            sys.stderr.write(f"[preset arch check] path={selected_model} arch='{arch}' info_keys={list(model_info.keys())}\n")
            unsupported_arch = check_model_architecture(arch)
            if unsupported_arch:
                from core.i18n import I18nManager
                gettext = I18nManager.get_instance().gettext
                from PyQt6.QtWidgets import QMessageBox
                arch_msg = gettext("msg_arch_unverified").format(arch=unsupported_arch)
                preset_debug_messages.append(f"  ⚠️ {arch_msg}")
                QMessageBox.warning(
                    window,
                    gettext("msg_arch_unsupported_title"),
                    arch_msg,
                )
        except Exception as e:
            sys.stderr.write(f"[preset arch check] ERROR: {e}\n")
            from core.i18n import I18nManager
            _gettext = I18nManager.get_instance().gettext
            preset_debug_messages.append(
                f"  ⚠️ {_gettext('msg_arch_check_failed').format(error=e)}")

    # mmproj setzen (voller Pfad! - immer setzen, nicht nur wenn existiert!)
    mmproj_path = preset.get("mmproj_path", "")
    if mmproj_path is not None:
        window.mmproj_line.setText(mmproj_path)

    # Wenn ein Modell ausgewählt ist, ctx_size Slider Maximum aktualisieren
    # (MUSS vor dem params-Loop passieren, damit Slider-Wert nicht geclampt wird)
    if preset.get("selected_model") and Path(preset["selected_model"]).exists():
        ctx_length = read_model_context_length(preset["selected_model"])
        sys.stderr.write(f"[preset] loaded model context_length: {ctx_length}\n")
        if ctx_length and ctx_length > 0:
            slider_data = window.param_sliders.get("-c")
            if slider_data:
                slider = slider_data["slider"] if isinstance(slider_data, dict) else slider_data
                edit = slider_data["edit"] if isinstance(slider_data, dict) else None
                
                # Gleiche Logik: Slider-Max auf max(GGUF-Max, Preset-c) heben
                effective_max = max(ctx_length, preset_c) if preset_c else ctx_length
                old_max = slider.maximum()
                sys.stderr.write(f"[preset] ctx_size slider: maximum {old_max} → {effective_max}\n")
                slider.setMaximum(effective_max)

                # Edit-Widget Breite aktualisieren für neue maximale Zahl
                if edit:
                    max_width = len(str(effective_max)) * 9 + 15
                    edit.setMinimumWidth(max_width)
                    edit.setMaximumWidth(max_width)

    # -n (Max Tokens) Maximum an das (soeben erhobene) -c Maximum koppeln,
    # damit Preset-Werte für -n nicht gegen den alten 8192-Cap clamping
    from ui.float_slider_sync import sync_max_tokens_limit
    sync_max_tokens_limit(window)

    # Parameter-Slider setzen (NACH Maximum-Update für -c, damit Werte nicht geclampt werden)
    for param_key, value in preset.get("params", {}).items():
        # benchmark_file_path NICHT überschreiben (rein user-spezifisch)
        if param_key == "benchmark_file_path":
            continue
            
        if param_key not in window.param_sliders:
            continue
            
        config = window.PARAM_DEFINITIONS.get(param_key)
        if config is None:
            # Basalt-eigene Parameter (z.B. das KV-Combo --kv) stehen nicht
            # in PARAM_DEFINITIONS, sondern in BASELT_PARAM_DEFINITIONS.
            from core.params import BASELT_PARAM_DEFINITIONS
            config = BASELT_PARAM_DEFINITIONS.get(param_key)
        if config is None:
            continue
        
        if config.get("type") == "float_slider":
            # Float-Slider: Wert aus Edit-Widget setzen
            slider_data = window.param_sliders[param_key]
            value_edit = slider_data["edit"]
            value_edit.setText(f"{value:.2f}")
        elif config.get("type") == "combo":
            # ComboBox: Wert als String setzen
            slider_data = window.param_sliders[param_key]
            combo = slider_data["combo"]
            idx = combo.findText(str(value))
            if idx >= 0:
                combo.setCurrentIndex(idx)
        elif config.get("type") in ("text_input", "path_input"):
            # Textfeld oder Pfad-Eingabe – Wert als String setzen
            slider_data = window.param_sliders[param_key]
            value_edit = slider_data["edit"]
            value_edit.setText(str(value))
        else:
            # Integer-Slider: Wert direkt setzen (value ist bereits gespeichert)
            slider_data = window.param_sliders[param_key]
            if isinstance(slider_data, dict):
                slider = slider_data["slider"]
                # Sonderfall: -ngl mit String "all" oder "-1" -> Edit auf "all", Slider auf 0
                if param_key == "-ngl" and isinstance(value, str) and value in ("all", "-1"):
                    slider.setValue(0)
                    slider_data["edit"].setText("all")
                else:
                    old_val = slider.value()
                    slider.setValue(int(value))
                    sys.stderr.write(f"[preset] {param_key} slider: setValue {old_val} → {int(value)}\n")
            else:
                old_val = slider_data.value()
                slider_data.setValue(int(value))
                sys.stderr.write(f"[preset] {param_key} slider: setValue {old_val} → {int(value)}\n")

        # Sonderfall: -ngl mit "all" Checkbox -> Edit auf "all", Slider = 0 (unwichtig)
        if param_key == "-ngl":
            ngl_all_value = preset.get("params", {}).get("-ngl") in ("all", "-1") or preset.get("ngl_all", False)
            has_checkbox = hasattr(window, "ngl_all_checkbox")
            checkbox_exists = window.ngl_all_checkbox if has_checkbox else None
            if has_checkbox and checkbox_exists:
                window.ngl_all_checkbox.setChecked(ngl_all_value)
                if ngl_all_value and isinstance(slider_data, dict):
                    value_edit = slider_data["edit"]
                    try:
                        value_edit.setText("all")
                    except Exception:
                        pass
                    slider = slider_data["slider"]
                    slider.setValue(0)

    # Debug: log loaded preset name (Sammeln — on_param_changed leert
    # debug_text bei jeder weiteren Widget-Änderung unten im Load.)
    preset_name = name or preset.get("name", "<unnamed>")
    sys.stderr.write(f"[preset] Loaded: {preset_name}\n")
    from core.i18n import I18nManager
    preset_debug_messages.append(
        I18nManager.get_instance().gettext("msg_preset_loaded").format(name=preset_name))
    
    # Custom Commands aus Preset laden (immer setzen, bei alten Presets leeren)
    if hasattr(window, 'custom_cmd_edit') and window.custom_cmd_edit:
        custom_text = preset.get("custom_commands", "")
        window.custom_cmd_edit.setText(custom_text)

    # Basalt: Widget-Werte aus custom_commands spiegeln (alte Presets
    # tragen --kv/--max-running nur im Custom-Commands-Feld, nicht in
    # params). Preset-params haben Vorrang — die wurden schon im Loop
    # oben applied. Beim Start gewinnt der Widget-Wert (Dedupe
    # BASELT_MANAGED_FLAGS), die Anzeige entspricht damit dem echten
    # Verhalten.
    try:
        if preset_model.lower().endswith(".basalt"):
            from engines.command_builder import _parse_custom_commands_text
            custom_tokens = _parse_custom_commands_text(preset.get("custom_commands", ""))
            preset_params = preset.get("params", {})
            # --kv (Combo)
            if "--kv" not in preset_params and "--kv" in custom_tokens:
                kv_idx = custom_tokens.index("--kv")
                if kv_idx + 1 < len(custom_tokens):
                    combo_data = window.param_sliders.get("--kv")
                    combo = combo_data.get("combo") if isinstance(combo_data, dict) else None
                    if combo is not None:
                        kv_value = custom_tokens[kv_idx + 1]
                        if combo.findText(kv_value) >= 0:
                            combo.blockSignals(True)
                            try:
                                combo.setCurrentText(kv_value)
                            finally:
                                combo.blockSignals(False)
            # --max-running (Slider)
            if "--max-running" not in preset_params and "--max-running" in custom_tokens:
                mr_idx = custom_tokens.index("--max-running")
                if mr_idx + 1 < len(custom_tokens):
                    mr_data = window.param_sliders.get("--max-running")
                    mr_slider = mr_data.get("slider") if isinstance(mr_data, dict) else None
                    if mr_slider is not None:
                        try:
                            mr_slider.setValue(int(custom_tokens[mr_idx + 1]))
                        except (TypeError, ValueError):
                            pass
    except Exception:
        pass
    
    # Splitter-Sizes aus Preset laden (falls vorhanden)
    if 'splitter_sizes' in preset:
        try:
            splitter_sizes = preset['splitter_sizes']
            if isinstance(splitter_sizes, list):
                window.splitter.setSizes(splitter_sizes)
        except Exception as e:
            sys.stderr.write(f"Warnung: Konnte Splitter-Sizes nicht aus Preset laden: {e}\n")
    
    # model_combo Signale wieder freischalten (muss am Ende von apply_preset sein)
    if model_signals_blocked and hasattr(window, 'model_combo'):
        window.model_combo.blockSignals(False)
        if preset_model_in_combo:
            # Aktiviere on_model_selected_from_index explizit, damit
            # window.selected_model den korrekten Pfad aus dem Preset
            # bekommt (blockSignals(False) löst activated nicht immer aus)
            current_idx = window.model_combo.currentIndex()
            if current_idx >= 0:
                window.on_model_selected_from_index(current_idx)
        # Modell nicht im Dropdown: selected_model wurde direkt gesetzt;
        # das Combo-Modell darf selected_model nicht überschreiben.

    # on_model_selected_from_index() setzt das -c Maximum auf die
    # Kontextlaenge des Combo-Modells — dabei kann der Preset-Wert geclampt
    # werden (QSlider begrenzt den Wert beim Absenken des Maximums).
    # Effektivs Maximum und Preset-Wert erneut anwenden.
    if preset_c is not None and "-c" in window.param_sliders:
        try:
            slider_data = window.param_sliders["-c"]
            slider = slider_data["slider"] if isinstance(slider_data, dict) else slider_data
            ctx_length = read_model_context_length(selected_model) if selected_model else None
            effective_max = max(ctx_length, preset_c) if ctx_length else preset_c
            if slider.maximum() < effective_max:
                slider.setMaximum(effective_max)
            if slider.value() < preset_c:
                slider.setValue(preset_c)
            # -n Maximum wieder an das (erneut angehobene) -c Maximum koppeln
            from ui.float_slider_sync import sync_max_tokens_limit
            sync_max_tokens_limit(window)
        except Exception:
            pass

    # Flag zurücksetzen – on_model_selected() darf ab jetzt wieder normal arbeiten
    window.loading_preset = False

    # Safety-Net: Parameter-Panel an die Preset-Engine anpassen. Falls
    # on_model_selected_from_index() schon gefeuert hat (Modell im
    # Dropdown), ist der Call idempotent; ohne Treffer im Dropdown bleibt
    # er sonst ungetriggert (z.B. Basalt-Modell nicht in der GGUF-Liste).
    try:
        from engines.command_builder import update_engine_param_ui, update_basalt_kv_options
        update_engine_param_ui(window)
        update_basalt_kv_options(window)
    except Exception:
        pass

    # Gesammelte Preset-Meldungen JETZT anhängen: on_param_changed leert
    # debug_text bei jeder Widget-Änderung — ein früheres Anhängen würde
    # vom Params-Loop verschluckt.
    if hasattr(window, "debug_text") and window.debug_text:
        for msg in preset_debug_messages:
            window.debug_text.append(msg)
