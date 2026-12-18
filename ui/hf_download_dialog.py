#!/usr/bin/env python3
"""
hf_download_dialog – Qt6 Dialog zum Herunterladen von Modellen von Hugging Face Hub.

Zeigt ein Dialog-Fenster mit:
- Eingabefeld für Model-URL oder owner/repo
- QComboBox zur Dateiauswahl (wird aus HF Tree API geladen)
- QProgressBar für Download-Fortschritt
- Download läuft im Hintergrund (QThread)

Unterstützt:
- Kurze Form: "owner/repo" → listet alle Dateien rekursiv auf (inkl. Unterverzeichnisse), User wählt eine
- URL mit blob/raw/resolve auf ein Unterverzeichnis (…/blob/main/UD-Q4_K_XL) → listet dieses Verzeichnis
- Vollständige Datei-URL (…/resolve/main/sub/file.gguf) → Download sofort, Unterverzeichnis wird lokal angelegt
- "Alle herunterladen" → lädt alle noch fehlenden Dateien des gewählten Verzeichnisses mit ihren Unterverzeichnissen
"""

import json
import math
import os
import re
import shutil
import socket
import sys
import time
import ctypes
from pathlib import Path
from urllib.parse import urlparse, urlunparse
from urllib.request import Request, urlopen
from datetime import datetime

from PyQt6.QtCore import QThread, QTimer, pyqtSignal, Qt
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QComboBox, QProgressBar, QFileDialog, QMessageBox,
)

# Shared Basalt helper: model-directory resolution for .basalt downloads
from ui.basalt_manager import get_basalt_model_directory

# Import i18n gettext function
try:
    from core.i18n import I18nManager
    gettext = I18nManager.get_instance().gettext
except ImportError:
    def gettext(key):
        return key

# ===================================================================
# Constants
# ===================================================================

HUB_BASE = "https://huggingface.co"
REQUEST_TIMEOUT = 30  # seconds for HTTP requests
CHUNK_SIZE = 1024 * 1024  # 1 MB download chunks

# ===================================================================
# Helpers – URL parsing (same logic as hf_download.py)
# ===================================================================

def parse_hf_url(raw: str):
    """
    Normalise a Hugging Face reference into (owner/repo, path | None).

    Returns:
        short_id  – always "owner/repo"
        path      – the file (blob/raw/resolve URL) or directory (tree URL)
                    inside the repo, else None.
    """
    raw = raw.strip()

    # --- Full URL ---------------------------------------------------
    if raw.startswith("http"):
        parsed = urlparse(raw)
        parts = [p for p in parsed.path.split("/") if p]

        # Expected: owner / repo / blob|raw|resolve / main / file…  OR
        #           owner / repo / tree / main / dir…
        idx = None
        for i, p in enumerate(parts):
            if p in ("blob", "raw", "resolve", "tree"):
                idx = i
                break

        if idx is not None and len(parts) > idx + 1:
            short_id = f"{parts[idx - 2]}/{parts[idx - 1]}"
            # …/tree/main (no subpath) yields an empty path
            path = "/".join(parts[idx + 2:])
            return short_id, path

        # Fallback: owner / repo only (no blob/raw/tree in path)
        if len(parts) >= 2:
            return f"{parts[0]}/{parts[1]}", None

        raise ValueError(f"Unrecognised Hugging Face URL: {raw}")

    # --- Short form -------------------------------------------------
    short_id = raw
    if "/" not in short_id:
        raise ValueError(
            f"'{raw}' does not look like a valid owner/repo reference. "
            f"Use 'owner/repo' or a full URL."
        )

    return short_id, None


def _is_dir_url(raw: str) -> bool:
    """True if the URL points to a directory (…/tree/<branch>[/<path>])."""
    if not raw.startswith("http"):
        return False
    parts = [p for p in urlparse(raw).path.split("/") if p]
    return "tree" in parts

# ===================================================================
# Helpers – size formatting
# ===================================================================

def human_size(nbytes: int) -> str:
    """Format bytes as a human-readable string (e.g. 1.5 GiB)."""
    nbytes = abs(nbytes)
    if nbytes <= 0:
        return "0 B"
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    exp = min(int(math.log(nbytes, 1024)), len(units) - 1)
    val = nbytes / (1024 ** exp)
    return f"{val:.2f} {units[exp]}"


def _format_duration(seconds: float) -> str:
    """Dauer kompakt formatieren: '12.3 s', '5 min 7 s', '1 h 5 min'."""
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, secs = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes} min {secs} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min"

# Vision-encoder architectures that mark a GGUF file as a multimodal
# projector (mmproj). HF repos name projector files after the encoder
# (clip-vit-l-336px.gguf, siglip-so400m.gguf, llava-clip-vit.gguf), so
# the filename alone is not a reliable indicator — the GGUF architecture
# is the ground truth.
_MMPROJ_ARCHS = {
    "clip", "siglip", "llava", "llava1_5", "llava1_6", "llava2",
    "llama3_vision", "ernievision", "deepseek-vl", "molmo",
}


def _is_mmproj_file(path: str) -> bool:
    """Detect whether a downloaded GGUF file is a multimodal projector.

    Two-stage check:
    1. Filename contains "mmproj" (covers the common mmproj-F16.gguf naming)
    2. GGUF general.architecture is a known vision-encoder architecture
       (covers encoder-named files like clip-vit-l-336px.gguf)
    """
    name = os.path.basename(path).lower()
    if "mmproj" in name:
        return True
    try:
        from engines.gguf_utils import read_gguf_string_value
        arch = (read_gguf_string_value(path, "general.architecture") or "").strip("\x00 ")
        return arch.lower() in _MMPROJ_ARCHS
    except Exception:
        return False

# ===================================================================
# Repo listing via HF Tree API
# ===================================================================

def _fetch_tree_page(short_id: str, path_in_repo: str) -> list[dict]:
    """Fetch one page of the HF Tree API for a directory (recursive)."""
    url = (
        f"{HUB_BASE}/api/models/{short_id}/tree/main"
        + (f"/{path_in_repo}" if path_in_repo else "")
        + "?recursive=true"
    )
    req = Request(url, headers={"User-Agent": "llauncher"})
    with urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        return json.loads(resp.read().decode())


def _is_hidden_path(path: str) -> bool:
    """True if any path component starts with a dot."""
    return any(p.startswith(".") for p in path.split("/"))


def list_repo_files(short_id: str, path_in_repo: str = "", sort: str = "size") -> list[dict]:
    """
    Return a list of file info dicts for the given repo (or subdirectory)
    using the Tree API. Uses only stdlib urllib.

    The listing is recursive, so files in subdirectories (e.g. quantization
    folders like UD-Q4_K_XL/) are included with their full relative path.
    Only non-hidden files (no leading '.') are returned.

    sort: "size" → largest first, "name" → lexicographic.
    """
    result = []

    def walk(p: str) -> None:
        # recursive=true returns the full tree of this directory in one response
        for item in _fetch_tree_page(short_id, p):
            if item.get("type") != "file" or _is_hidden_path(item["path"]):
                continue
            result.append({
                "filename": item["path"],
                "size_bytes": item.get("size", 0) or 0,
            })

    walk(path_in_repo)

    if sort == "name":
        result.sort(key=lambda f: f["filename"])
    else:
        # Sort by size descending – largest first (most likely what user wants)
        result.sort(key=lambda f: f["size_bytes"], reverse=True)
    return result

# ===================================================================
# Worker thread – handles downloads in the background
# ===================================================================


def _async_raise(tid, exc_type):
    """Raise an exception in a running Python thread via ctypes.
    This is the only reliable way to interrupt a blocking socket read."""
    if not tid:
        return
    try:
        ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_long(tid),
            ctypes.py_object(exc_type)
        )
    except Exception:
        pass


def _socket_of(resp):
    """Extract the underlying socket from an urllib HTTPResponse.

    resp.fp is usually a BufferedReader wrapping a SocketIO whose _sock is
    the (possibly SSL-wrapped) socket. Walk down defensively – any step may
    be missing depending on the Python version.
    """
    obj = getattr(resp, "fp", None)
    for _ in range(3):
        if obj is None:
            return None
        if hasattr(obj, "shutdown"):
            return obj
        obj = getattr(obj, "raw", None) or getattr(obj, "_sock", None)
    return None


class HfDownloadWorker(QThread):
    """Worker thread for downloading a file from Hugging Face."""

    size_changed = pyqtSignal(str, object)  # filename, current_bytes_on_disk (object to avoid 32-bit PyQt int truncation)
    progress_percent = pyqtSignal(int)  # 0-100
    finished_signal = pyqtSignal(bool, str)  # success, result_message
    cdn_changed = pyqtSignal(str)  # hostname of the CDN edge actually serving the file
    speed_changed = pyqtSignal(float)  # recent download speed in MB/s (rolling ~3 s window)

    def __init__(self, short_id: str, file_path: str, target_dir: str):
        super().__init__()
        self.short_id = short_id
        self.file_path = file_path
        self.target_dir = target_dir
        self._cancelled = False
        self._signal_emitted = False
        self.result_ok: bool | None = None  # Set in run(); pollable without signals
        self.result_msg = ""
        # Statistik des letzten erfolgreichen Downloads (Dauer, Session-Bytes,
        # Gesamtgröße, Ø-Tempo in MB/s) — liest der Dialog nach finished_signal.
        self.last_stats: dict | None = None

    def cancel(self) -> None:
        """Signal the worker to stop as soon as possible.
        This method can be called from any thread."""
        # 1. Set the cancellation flag – the download loop checks this each iteration.
        self._cancelled = True

        # 2. Shut the socket down so a blocking resp.read() wakes up with an
        #    error instead of hanging until the 30 s timeout. close() alone
        #    does not reliably unblock a concurrent recv(); shutdown() does.
        resp = getattr(self, "_current_response", None)
        if resp is not None:
            sock = _socket_of(resp)
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except Exception:
                    pass
            try:
                resp.close()
            except Exception:
                pass

        # 3. Raise KeyboardInterrupt in the worker's own thread to break out of
        #    any blocking read. The injected exception is caught by run().
        try:
            tid = self.threadId()
            if tid != -1:
                _async_raise(tid, KeyboardInterrupt)
        except Exception:
            pass

    def _emit_finished(self, ok: bool, message: str):
        """Record the outcome (pollable by BatchDownloadWorker) and emit it.

        Guarded so the signal fires exactly once, even if a KeyboardInterrupt
        injected by cancel() lands after a normal emission.
        """
        if getattr(self, "_signal_emitted", False):
            return
        if self.result_ok is None:
            self.result_ok, self.result_msg = ok, message
        self._signal_emitted = True
        self.finished_signal.emit(ok, message)

    def run(self):
        try:
            self._download()
        except KeyboardInterrupt:
            # Cancellation injected via ctypes – _download should have already
            # emitted the cancel signal before we got here. If it didn't
            # (e.g. exception arrived mid-connect before we checked _cancelled),
            # emit it now to be safe.
            self._emit_finished(False, gettext("msg_download_cancelled"))
            return
        except Exception as exc:
            self._emit_finished(False, str(exc))

    def _download(self):
        """Execute the actual HTTP download with progress reporting."""
        import os
        import sys

        url = f"{HUB_BASE}/{self.short_id}/resolve/main/{self.file_path}"
        target = Path(self.target_dir)
        target.mkdir(parents=True, exist_ok=True)

        # Preserve the file's subdirectory (e.g. UD-Q4_K_XL/) below target_dir
        dst = target / self.file_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        partial_path = Path(str(dst) + ".partial")

        max_retries = 5
        attempt = 0
        # Dauer/Menge über alle (Retry-)Versuche hinweg — Basis für die
        # Statistik im Bestätigungsdialog.
        session_start = time.monotonic()
        session_bytes = 0

        while True:
            # Cancellation wins over everything – never retry a cancelled download.
            if self._cancelled:
                self._emit_finished(False, gettext("msg_download_cancelled"))
                return

            # --- Check for resume candidate -----------------------------
            start_pos = 0
            if partial_path.exists():
                start_pos = partial_path.stat().st_size

            # --- Open stream and download -------------------------------
            headers: dict[str, str] = {}
            if start_pos > 0:
                headers["Range"] = f"bytes={start_pos}-"
            

            current = start_pos  # always defined for progress reporting on retry

            try:
                req = Request(url, headers=headers)
                
                with urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
                    self._current_response = resp  # For cancellation from closeEvent
                    status_code = resp.status
                    content_length = resp.headers.get('Content-Length')

                    # Which CDN edge is actually serving us? HF redirects to
                    # a signed URL (e.g. us.aws.cdn.hf.co). Report the host so
                    # the user can see where the traffic goes – and reconnect
                    # (fresh redirect) if this edge turns out to be slow.
                    try:
                        cdn_host = urlparse(resp.geturl()).hostname or ""
                    except Exception:
                        cdn_host = ""
                    if cdn_host:
                        self.cdn_changed.emit(cdn_host)
                    
                    # Compute total file size for progress bar
                    # For fresh download: total = content_length
                    # For resumed (206): total = start_pos + remaining (content_length)
                    self._total_size = None
                    if content_length is not None:
                        cl = int(content_length)
                        if start_pos > 0 and status_code == 206:
                            self._total_size = start_pos + cl
                        elif start_pos == 0:
                            self._total_size = cl
                    
                    mode = "ab" if start_pos > 0 else "wb"
                    first_chunk = True
                    download_aborted = False

                    # Rolling recent-speed tracking: (monotonic time, cumulative
                    # bytes) samples over a ~3 s window, emitted at most once
                    # per second. Reset for every (retry) attempt.
                    speed_window: list[tuple[float, int]] = []
                    last_speed_emit = time.monotonic()

                    with open(partial_path, mode) as fh:
                        bytes_written_this_session = 0
                        while True:
                            # Check for cancellation before each chunk – a
                            # cancel() during a slow read is noticed here.
                            if self._cancelled:
                                download_aborted = True
                                break

                            chunk = resp.read(CHUNK_SIZE)

                            if not chunk:
                                # Empty chunk = end of stream. Read real size
                                # from disk to handle any last partial writes.
                                current = os.path.getsize(partial_path)

                                if start_pos == 0 and first_chunk:
                                    # Fresh download – empty first read means
                                    # connection dropped before any data arrived.
                                    raise ConnectionError(
                                        gettext("msg_download_empty").format()
                                    )
                                # Resume case: empty first read after a valid
                                # Range header means "no more data to send".
                                # Server considers the file complete.
                                if current < start_pos:
                                    # Data was lost during download – retry
                                    raise ConnectionError(
                                        gettext("msg_download_incomplete").format()
                                    )

                                break  # genuine end of stream

                            first_chunk = False
                            fh.write(chunk)
                            fh.flush()
                            bytes_written_this_session += len(chunk)
                            session_bytes += len(chunk)

                            # Recent speed over the last ~3 s of this stream.
                            # Keep at least the two newest samples: on slow
                            # links a single read() can take seconds (it blocks
                            # until CHUNK_SIZE bytes arrive), and trimming to
                            # an empty/one-entry window would never emit.
                            now = time.monotonic()
                            speed_window.append((now, bytes_written_this_session))
                            while len(speed_window) > 2 and now - speed_window[0][0] > 3.0:
                                speed_window.pop(0)
                            if now - last_speed_emit >= 1.0 and len(speed_window) >= 2:
                                t0, b0 = speed_window[0]
                                dt = now - t0
                                if dt > 0:
                                    self.speed_changed.emit(
                                        (bytes_written_this_session - b0) / dt / 1e6
                                    )
                                last_speed_emit = now

                            # Track the on-disk size in memory instead of a
                            # getsize() syscall per chunk – same value, far
                            # cheaper on fast links.
                            sz = start_pos + bytes_written_this_session
                            self.size_changed.emit(
                                self.file_path,
                                sz,
                            )

                            # Emit progress percentage if total is known
                            if self._total_size is not None and self._total_size > 0:
                                pct = min(100, int(sz * 100 // self._total_size))
                                self.progress_percent.emit(pct)

                # --- Handle completion or abortion --------------------------
                if download_aborted:
                    # User cancelled — keep partial for resume, emit cancel signal
                    self._emit_finished(False, gettext("msg_download_cancelled"))
                    return

                # Atomic rename (success)
                if partial_path.exists():
                    partial_path.replace(dst)

                # Statistik für die Bestätigung sammeln: Dauer über alle
                # Versuche, Session-Menge (ohne resumed Rest), Ø-Tempo.
                duration = max(time.monotonic() - session_start, 0.001)
                total_bytes = self._total_size or start_pos + session_bytes
                self.last_stats = {
                    "duration": duration,
                    "bytes": session_bytes,
                    "total_bytes": total_bytes,
                    "speed_mbs": session_bytes / duration / 1e6,
                }
                self._emit_finished(
                    True, gettext("msg_download_complete").format(path=str(dst))
                )
                return  # done, no more retries needed

            except Exception as exc:
                # Cancellation surfaces here as an exception (the socket was
                # shut down by cancel()). Never retry a cancelled download.
                if self._cancelled:
                    self._emit_finished(False, gettext("msg_download_cancelled"))
                    return

                attempt += 1
                error_msg = str(exc)

                if attempt >= max_retries:
                    # Final failure – keep partial for manual inspection
                    self._emit_finished(
                        False, gettext("msg_download_error").format(error=error_msg)
                    )
                    return

                # Not final – wait with exponential backoff and retry.
                # Sleep in small slices so cancel() takes effect immediately
                # instead of after up to 30 s.
                wait_time = min(2 ** attempt, 30)  # cap at 30s
                # Read on-disk size for accurate progress during retry wait
                current = os.path.getsize(partial_path) if partial_path.exists() else start_pos
                self.size_changed.emit(
                    self.file_path,
                    current,
                )
                # Also emit progress percentage if total is known
                if self._total_size is not None and self._total_size > 0:
                    pct = min(100, int(current * 100 // self._total_size))
                    self.progress_percent.emit(pct)
                deadline = time.monotonic() + wait_time
                while not self._cancelled and time.monotonic() < deadline:
                    time.sleep(min(0.2, deadline - time.monotonic()))

# ===================================================================
# Worker thread – fetches file listings in the background
# ===================================================================

class HfFilesWorker(QThread):
    """Worker thread that fetches repo file listings from HF Tree API."""

    files_ready = pyqtSignal(list)  # list of file dicts
    error_occurred = pyqtSignal(str)

    def __init__(self, short_id: str, request_id: int, path_in_repo: str = ""):
        super().__init__()
        self.short_id = short_id
        self.request_id = request_id
        self.path_in_repo = path_in_repo

    def run(self):
        try:
            files = list_repo_files(self.short_id, self.path_in_repo, sort="name")
            self.files_ready.emit(files)
        except Exception as exc:
            self.error_occurred.emit(gettext("msg_repo_loading_failed").format(error=str(exc)))

# ===================================================================
# Worker thread – batch download (all files of a directory)
# ===================================================================

class BatchDownloadWorker(QThread):
    """Downloads multiple files sequentially, preserving subdirectory structure.

    Each file is delegated to an HfDownloadWorker (resume, retry and
    cancellation logic are reused). Progress is reported as an overall
    percentage across all files.
    """

    file_started = pyqtSignal(int, int, str)  # index (1-based), total, file_path
    size_changed = pyqtSignal(str, object)    # file_path, current_bytes_on_disk
    progress_percent = pyqtSignal(int)        # overall 0-100
    finished_signal = pyqtSignal(bool, str)   # success, result_message

    def __init__(self, short_id: str, file_paths: list[str], target_dir: str):
        super().__init__()
        self.short_id = short_id
        self.file_paths = file_paths
        self.target_dir = target_dir
        self._cancelled = False
        self._current = None  # inner HfDownloadWorker while running
        self._signal_emitted = False
        # Statistik des erfolgreichen Batch (Dauer, Summe Session-Bytes,
        # Ø-Tempo in MB/s, Datei-Anzahl) — liest der Dialog nach finished.
        self.last_stats: dict | None = None

    def cancel(self) -> None:
        """Signal the batch (and the inner worker) to stop."""
        self._cancelled = True
        if self._current and self._current.isRunning():
            self._current.cancel()

    def run(self):
        try:
            total = len(self.file_paths)
            errors = []
            batch_start = time.monotonic()
            total_bytes = 0
            for i, fp in enumerate(self.file_paths):
                if self._cancelled:
                    self._finish(False, gettext("msg_download_cancelled"))
                    return

                # Progress bar shows per-file progress; status label shows
                # which file of the batch is active (emitted by the dialog
                # on file_started).
                self.file_started.emit(i + 1, total, fp)

                inner = HfDownloadWorker(
                    self.short_id, fp, self.target_dir
                )
                self._current = inner
                inner.size_changed.connect(self.size_changed)
                inner.progress_percent.connect(self.progress_percent)
                inner.start()
                while inner.isRunning():
                    inner.wait(100)
                self._current = None

                # Poll the worker's result fields directly — reliable across
                # threads, no signal-slot dispatch window to miss.
                ok = inner.result_ok if inner.result_ok is not None else False
                msg = inner.result_msg or "unknown error"
                if self._cancelled:
                    self._finish(False, gettext("msg_download_cancelled"))
                    return
                if not ok:
                    errors.append(f"{fp}: {msg}")
                else:
                    inner_stats = getattr(inner, "last_stats", None)
                    if inner_stats:
                        total_bytes += inner_stats.get("bytes", 0)

            if errors:
                done = total - len(errors)
                detail = "\n".join(errors)
                self._finish(
                    False,
                    gettext("msg_batch_partial").format(
                        done=done, count=total, errors=detail
                    ),
                )
            else:
                self.progress_percent.emit(100)
                duration = max(time.monotonic() - batch_start, 0.001)
                self.last_stats = {
                    "duration": duration,
                    "bytes": total_bytes,
                    "total_bytes": total_bytes,
                    "speed_mbs": total_bytes / duration / 1e6,
                    "count": total,
                }
                self._finish(
                    True,
                    gettext("msg_batch_complete").format(
                        count=total, path=self.target_dir
                    ),
                )
        except Exception as exc:
            self._finish(False, str(exc))

    def _finish(self, ok: bool, message: str):
        self._signal_emitted = True
        self.finished_signal.emit(ok, message)

def _scan_on_download_enabled() -> bool:
    """GGUF Radar Scan nach Download aktiv?

    Config-Key `scan_on_download` in ~/.llauncher/config.json, Default: an.
    """
    try:
        config_path = Path.home() / ".llauncher" / "config.json"
        if config_path.exists():
            with open(config_path, "r") as f:
                config = json.load(f)
            return bool(config.get("scan_on_download", True))
    except Exception:
        pass
    return True


# ===================================================================
# Dialog
# ===================================================================

_RETIRED_WORKERS = []  # module-level keep-alive: QThreads replaced while
                       # still running must not be garbage-collected, that
                       # would abort the process. Released on finish.


def _retire_worker(worker):
    """Keep a running QThread alive until it finishes on its own."""
    if worker is None:
        return
    _RETIRED_WORKERS.append(worker)
    worker.finished.connect(lambda w=worker: _release_retired(w))


def _release_retired(worker):
    try:
        _RETIRED_WORKERS.remove(worker)
    except ValueError:
        pass


class HfDownloadDialog(QDialog):
    """Dialog for downloading model files from Hugging Face Hub."""

    def __init__(self, parent=None, current_light_theme: bool = False):
        super().__init__(parent)
        self.current_light_theme = current_light_theme
        self.worker = None  # HfDownloadWorker instance
        self.batch_worker = None  # BatchDownloadWorker instance
        self.scan_worker = None  # GgufScanWorker instance
        self._shutting_down = False  # True while a cancel/close is winding down
        self._shutdown_timer = None
        self._current_cdn = ""  # hostname of the CDN edge serving the file
        self._current_speed = None  # recent speed in MB/s, for the label
        self._reconnect_params = None  # pending (short_id, file, dir) spawn
        self._reconnect_old = None  # worker being wound down before respawn
        self._reconnect_timer = None
        self._scan_files: list[str] = []  # Dateien des laufenden Nach-Downloads-Scans
        self._scan_close_after = False  # Dialog nach Scan schliessen (Single-Download)
        self._file_list = []  # Current file list from HF API
        self._current_short_id = None
        self._current_dir_path = ""  # Subdirectory scope of the current listing
        self._request_counter = 0  # Monotonically increasing request ID
        self._last_dst: str | None = None  # Target path of the last download
        self._last_batch_files: list[str] = []  # Target paths of the last batch

        self.setup_ui()
        self.apply_theme(current_light_theme)
        self.setWindowTitle(gettext("hf_dl_dialog_title"))
        self.resize(520, 380)
        self.setWindowIcon(self._window_icon())

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(16, 16, 16, 16)

        # --- URL / owner-repo input row ---
        top_layout = QHBoxLayout()
        url_label = QLabel(gettext("lbl_hf_url_or_repo"))
        self.url_edit = QLineEdit()
        self.url_edit.setPlaceholderText(gettext("placeholder_hf_url_repo"))
        self.url_edit.setMinimumHeight(32)

        # Debounce timer: wait 500ms after user stops typing before firing request
        self._url_debounce_timer = None

        # Connect textChanged — only load files when user finishes typing
        self.url_edit.textChanged.connect(self._on_url_changed)

        top_layout.addWidget(url_label)
        top_layout.addWidget(self.url_edit, stretch=1)
        layout.addLayout(top_layout)

        # --- File selection row ---
        file_label = QLabel(gettext("lbl_hf_files"))
        self.file_combo = QComboBox()
        self.file_combo.setMinimumHeight(32)
        self.file_combo.setEnabled(False)  # Disabled until files are loaded
        self.file_combo.setEditable(False)  # Proper dropdown, not editable
        self.file_combo.setMaxVisibleItems(20)

        layout.addWidget(file_label)
        layout.addWidget(self.file_combo)

        self.file_combo.currentIndexChanged.connect(self._on_file_selected)

        # --- Target directory display ---
        target_dir_label = QLabel(gettext("lbl_target_dir"))
        self.target_dir_label = QLabel("")
        self.target_dir_label.setStyleSheet("color: #4fc3f7; font-size: 9pt;")
        self.target_dir_label.setWordWrap(True)
        layout.addWidget(target_dir_label)
        layout.addWidget(self.target_dir_label)

        # --- Progress row ---
        progress_layout = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.progress_bar.setVisible(False)  # Hidden for now
        
        # File size label - shows real on-disk size
        self.size_label = QLabel("0 B")
        self.size_label.setStyleSheet("color: #4fc3f7; font-size: 10pt; font-weight: bold;")
        self.size_label.setVisible(False)

        # CDN edge + live speed – shown while a download is running
        self.cdn_speed_label = QLabel("")
        self.cdn_speed_label.setStyleSheet("color: #999; font-size: 9pt;")
        self.cdn_speed_label.setVisible(False)

        progress_layout.addWidget(self.progress_bar, stretch=1)
        progress_layout.addWidget(self.size_label)
        progress_layout.addWidget(self.cdn_speed_label)
        layout.addLayout(progress_layout)

        # --- Status label ---
        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: #666; font-size: 9pt;")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        # --- Buttons row ---
        btn_layout = QHBoxLayout()
        self.download_btn = QPushButton(gettext("btn_download_file"))
        self.download_btn.setEnabled(False)  # Disabled until a file is selected
        self.download_btn.setMinimumHeight(36)
        self.download_btn.setStyleSheet("""
            QPushButton {
                font-size: 13px;
                padding: 6px 16px;
            }
            QPushButton:disabled {
                color: #888;
            }
        """)
        self.download_btn.clicked.connect(self._start_download)

        self.batch_btn = QPushButton(gettext("btn_download_all"))
        self.batch_btn.setEnabled(False)  # Disabled until a file list is loaded
        self.batch_btn.setMinimumHeight(36)
        self.batch_btn.setStyleSheet("""
            QPushButton {
                font-size: 13px;
                padding: 6px 16px;
            }
            QPushButton:disabled {
                color: #888;
            }
        """)
        self.batch_btn.setToolTip(gettext("tooltip_download_all"))
        self.batch_btn.clicked.connect(self._start_batch_download)

        # Reconnect: restarts the current download from its .partial file.
        # A fresh connection gets a fresh CDN redirect from HF, which often
        # lands on a different – usually faster – edge. Visible only while a
        # single-file download is running.
        self.reconnect_btn = QPushButton(gettext("btn_reconnect"))
        self.reconnect_btn.setToolTip(gettext("tooltip_reconnect"))
        self.reconnect_btn.setMinimumHeight(36)
        self.reconnect_btn.setVisible(False)
        self.reconnect_btn.clicked.connect(self._reconnect_download)

        close_btn = QPushButton(gettext("btn_cancel"))
        close_btn.setMinimumHeight(36)
        close_btn.clicked.connect(self.reject)

        btn_layout.addStretch()
        btn_layout.addWidget(self.batch_btn)
        btn_layout.addWidget(self.download_btn)
        btn_layout.addWidget(self.reconnect_btn)
        btn_layout.addWidget(close_btn)
        layout.addLayout(btn_layout)

        # --- Loading indicator ---
        self.loading_label = QLabel("")
        self.loading_label.setStyleSheet("color: #999; font-style: italic; font-size: 9pt;")
        self.loading_label.setVisible(False)
        layout.addWidget(self.loading_label)

    def _on_url_changed(self):
        """Called on every keystroke — sets up a debounced timer."""
        text = self.url_edit.text().strip()

        # Clear previous debounce timer
        if hasattr(self, '_url_debounce_timer') and self._url_debounce_timer is not None:
            self._url_debounce_timer.stop()

        if not text:
            # Nothing typed — clear everything
            self.file_combo.clear()
            self.file_combo.setEnabled(False)
            self.download_btn.setEnabled(False)
            self.batch_btn.setEnabled(False)
            self.status_label.setText("")
            self.loading_label.setVisible(False)
            self.target_dir_label.setText("")
            return

        # Check if it's a full file/directory URL (blob, raw, resolve, tree)
        if any(k in text.lower() for k in ("blob", "raw", "resolve", "tree")):
            # Full URL – go straight to download or directory listing
            try:
                short_id, url_path = parse_hf_url(text)
                # Strip query string (e.g. ?download=true) from displayed URL
                parsed_url = urlparse(text)
                clean_url = urlunparse((
                    parsed_url.scheme,
                    parsed_url.netloc,
                    parsed_url.path,
                    "", "", "",
                ))
                self.url_edit.setText(clean_url)
                self._current_short_id = short_id

                if _is_dir_url(text):
                    # Directory URL – list the files inside it
                    self._current_dir_path = url_path or ""
                    self._update_target_dir_label(short_id, self._current_dir_path)
                    self.file_combo.clear()
                    self.file_combo.setEnabled(False)
                    self.download_btn.setEnabled(False)
                    self.batch_btn.setEnabled(False)
                    self.status_label.setText("")
                    self.loading_label.setVisible(True)
                    self._load_files(short_id, self._current_dir_path)
                else:
                    # File URL – skip file list, go straight to download
                    self._current_dir_path = ""
                    self._update_target_dir_label(short_id, url_path)
                    # Pre-populate combo so user can see the resolved filename
                    self.file_combo.clear()
                    self.file_combo.addItem(url_path, url_path)
                    self.file_combo.setEnabled(False)
                    self.download_btn.setEnabled(True)
                    self.batch_btn.setEnabled(False)
                    self.status_label.setText(f"{short_id}/{url_path}")
            except ValueError as exc:
                self.status_label.setText(str(exc))
                self.download_btn.setEnabled(False)
                self.batch_btn.setEnabled(False)
        else:
            # Short form (owner/repo) — debounce before firing the API call
            try:
                short_id, _ = parse_hf_url(text)
                self._current_short_id = short_id
                self._current_dir_path = ""
                self.status_label.setText("")
                self.loading_label.setVisible(True)

                # Show target directory early, so user knows where the file will go
                self._update_target_dir_label(short_id)

                # Start a one-shot timer that fires after 500ms of inactivity
                from PyQt6.QtCore import QTimer
                timer = QTimer(self)
                timer.setSingleShot(True)
                timer.timeout.connect(
                    lambda sid=short_id: self._load_files(sid, "")
                )
                timer.start(500)
                self._url_debounce_timer = timer
            except ValueError as exc:
                self.status_label.setText(str(exc))
                self.file_combo.setEnabled(False)
                self.download_btn.setEnabled(False)
                self.batch_btn.setEnabled(False)

    def _load_files(self, short_id: str, path_in_repo: str = ""):
        """Load file list from HF Tree API using a background worker thread.

        path_in_repo restricts the listing to a subdirectory (recursive).
        """
        # Only cancel the previous request if it's still running (don't kill mid-flight)
        if hasattr(self, '_files_worker') and self._files_worker is not None:
            if self._files_worker.isRunning():
                # Never QThread.terminate() a Python thread – retire it instead
                # (keep-alive until it finishes on its own).
                _retire_worker(self._files_worker)

        self.loading_label.setVisible(True)
        self.status_label.setText("")

        self.file_combo.clear()
        self._file_list = []

        self._request_counter += 1
        current_request_id = self._request_counter

        self._files_worker = HfFilesWorker(short_id, current_request_id, path_in_repo)
        self._files_worker.files_ready.connect(self._on_files_loaded)
        self._files_worker.error_occurred.connect(self._on_files_error)
        self._files_worker.start()

    def _on_files_loaded(self, files: list[dict]):
        """Handle file list received from the worker thread."""
        self.loading_label.setVisible(False)

        # Ignore stale responses from older workers
        if not hasattr(self, '_files_worker') or self._files_worker.request_id != self._request_counter:
            return

        # Filter to model files: .gguf (llama.cpp) and .basalt (Basalt engine)
        model_files = [f for f in files
                       if f["filename"].lower().endswith((".gguf", ".basalt"))]
        if not model_files:
            # Distinguish "repo is empty" from "repo has files but none are
            # model files" (e.g. a PyTorch/safetensors-only release) — the
            # latter is common and the user needs to know the listing worked.
            if files:
                self.status_label.setText(
                    gettext("msg_no_model_files").format(count=len(files))
                )
            else:
                self.status_label.setText(gettext("msg_no_files_found"))
            self.file_combo.setEnabled(False)
            self.download_btn.setEnabled(False)
            self.batch_btn.setEnabled(False)
            return

        # Populate combo box with "filename (size)" entries — name order,
        # so shards like …00001-of-00004… stay in download order
        self._file_list = model_files
        self.file_combo.blockSignals(True)
        self.file_combo.clear()
        for f in model_files:
            size_str = human_size(f["size_bytes"])
            entry = f"{f['filename']} ({size_str})"
            self.file_combo.addItem(entry, f["filename"])
        self.file_combo.blockSignals(False)

        self.file_combo.setEnabled(True)
        self.download_btn.setEnabled(False)
        self.batch_btn.setEnabled(True)

        # Auto-select the first file in the list
        self.file_combo.blockSignals(True)
        self.file_combo.setCurrentIndex(0)
        self.file_combo.blockSignals(False)
        self._on_file_selected()

    def _on_files_error(self, error_msg: str):
        """Handle error from the file fetch worker."""
        self.loading_label.setVisible(False)

        # Ignore stale responses from older workers
        if not hasattr(self, '_files_worker') or self._files_worker.request_id != self._request_counter:
            return

        self.status_label.setText(error_msg)
        self.file_combo.setEnabled(False)
        self.download_btn.setEnabled(False)

    def _on_file_selected(self):
        """Enable download button when a file is selected."""
        self.download_btn.setEnabled(True)
        # .basalt: show the Basalt model directory as the target (ask=False —
        # the directory question happens at download time, not while browsing)
        filename = str(self.file_combo.currentData() or "")
        if filename.lower().endswith(".basalt"):
            basalt_dir = get_basalt_model_directory(None, ask=False)
            self.target_dir_label.setText(
                basalt_dir or gettext("msg_basalt_dir_unknown"))

    def _update_target_dir_label(self, short_id: str, rel_path: str = ""):
        """Compute and display the target directory for a given short_id.

        Called whenever the short_id becomes known (URL entered, repo loaded).
        Shows the absolute path where the file(s) will be downloaded.
        rel_path is a file or directory inside the repo — its subdirectories
        are appended to the target directory.
        """
        try:
            # .basalt files go flat into the Basalt model directory (no repo
            # subdirectory — matches Basalt's `--local-dir models` convention)
            if rel_path.lower().endswith(".basalt"):
                basalt_dir = get_basalt_model_directory(None, ask=False)
                self.target_dir_label.setText(
                    basalt_dir or gettext("msg_basalt_dir_unknown"))
                return
            model_dir = self._get_model_directory()
            repo_subdir = short_id.replace("/", "_")
            target_dir = os.path.join(model_dir, repo_subdir)
            # Preserve subdirectories below the repo folder
            if rel_path:
                target_dir = os.path.join(target_dir, *rel_path.split("/"))
            self.target_dir_label.setText(target_dir)
        except Exception:
            self.target_dir_label.setText("")

    def _get_model_directory(self) -> str:
        """Get the model directory from config or default to ~/.models."""
        try:
            config_path = Path.home() / ".llauncher" / "config.json"
            if config_path.exists():
                with open(config_path, 'r') as f:
                    import json
                    config = json.load(f)
                return config.get("model_directory", str(Path.home() / "models"))
        except Exception:
            pass

        # Fallback to default
        return str(Path.home() / "models")

    def _get_file_size(self, short_id: str, file_path: str) -> int | None:
        """Get the file size in bytes for a given HF file.

        Tries the local file list first (from Tree API), falls back to a HEAD
        request against the resolve endpoint.

        Returns the size in bytes or None if the size could not be determined.
        """
        # Fast path: file list already loaded from Tree API
        for f in self._file_list:
            if f["filename"] == file_path:
                size = f.get("size_bytes", 0)
                if size > 0:
                    return size

        # Slow path: HEAD request against resolve URL
        resolve_url = f"{HUB_BASE}/{short_id}/resolve/main/{file_path}"
        try:
            req = Request(resolve_url, method="HEAD")
            with urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
                cl = resp.headers.get("Content-Length")
                if cl is not None:
                    return int(cl)
        except Exception:
            pass

        return None

    def _check_disk_space(self, target_dir: str, needed_bytes: int) -> bool:
        """Check if there's enough free disk space in the target directory.

        Returns True if OK, False if insufficient space (shows error dialog).
        """
        try:
            usage = shutil.disk_usage(target_dir)
        except Exception:
            # If we can't determine disk usage (e.g. permission issue),
            # let the download proceed – the OS will surface the error.
            return True

        if usage.free < needed_bytes:
            available = human_size(usage.free)
            required = human_size(needed_bytes)
            QMessageBox.critical(
                self,
                gettext("hf_dl_dialog_title"),
                gettext("msg_insufficient_space").format(
                    available=available, required=required
                ),
            )
            return False

        return True

    def _start_download(self):
        """Start the background download of a single file."""

        self.download_btn.setEnabled(False)
        # Reset progress bar at start (will be updated by worker signals)
        self.progress_bar.setValue(0)

        # Show download in progress in UI label
        self.status_label.setText(gettext("msg_downloading"))

        text = self.url_edit.text().strip()
        if not text:
            self.download_btn.setEnabled(True)
            QMessageBox.warning(self, gettext("hf_dl_dialog_title"),
                                gettext("msg_no_url_entered"))
            return

        try:
            short_id, file_path = parse_hf_url(text)
        except ValueError as exc:
            self.download_btn.setEnabled(True)
            QMessageBox.warning(self, gettext("hf_dl_dialog_title"), str(exc))
            return

        # If no specific file was in URL (short form), get from combo box
        if not file_path and self.file_combo.count() > 0:
            file_path = str(self.file_combo.currentData()) or ""
            if not file_path:
                self.download_btn.setEnabled(True)
                QMessageBox.warning(self, gettext("hf_dl_dialog_title"),
                                    gettext("msg_no_files_found"))
                return

        if not file_path:
            self.download_btn.setEnabled(True)
            QMessageBox.warning(self, gettext("hf_dl_dialog_title"),
                                gettext("msg_no_files_found"))
            return

        if file_path.lower().endswith(".basalt"):
            # .basalt: flat into the Basalt model directory; ask (and save)
            # the directory if it is not configured yet
            target_dir = get_basalt_model_directory(self)
            if not target_dir:
                # User cancelled the directory question — abort silently
                self.download_btn.setEnabled(True)
                self.status_label.setText("")
                return
        else:
            model_dir = self._get_model_directory()
            repo_subdir = short_id.replace("/", "_")

            # Avoid double-adding subdir if model_dir already ends with it
            model_dir_stripped = model_dir.rstrip(os.sep)
            if model_dir_stripped.endswith(os.sep + repo_subdir) or model_dir_stripped == repo_subdir:
                target_dir = model_dir_stripped
            else:
                target_dir = os.path.join(model_dir, repo_subdir)

        # Subdirectories inside the repo are preserved below target_dir
        dst_path = Path(target_dir) / file_path
        self._last_dst = str(dst_path)

        # Show target directory in the dialog before download starts
        self.target_dir_label.setText(str(dst_path.parent))

        # --- Disk space check -----------------------------------------
        file_size = self._get_file_size(short_id, file_path)
        if file_size is not None:
            if not self._check_disk_space(target_dir, file_size):
                self.download_btn.setEnabled(True)
                return

        # Check if file already exists — ask for overwrite
        if dst_path.exists():
            msg_box = QMessageBox(self)
            msg_box.setWindowTitle(gettext("hf_dl_dialog_title"))
            msg_box.setText(gettext("msg_file_exists").format(path=str(dst_path)))
            yes_btn = msg_box.addButton(
                gettext("msg_yes"), QMessageBox.ButtonRole.YesRole
            )
            no_btn = msg_box.addButton(
                gettext("msg_no"), QMessageBox.ButtonRole.NoRole
            )
            msg_box.setDefaultButton(no_btn)
            msg_box.exec()
            if msg_box.clickedButton() != yes_btn:
                # User declined overwrite — close dialog
                self.reject()
                return

        # Compute partial path the same way the worker does, so we can show
        # the size of an existing partial file *before* the download starts.
        partial_path_str = str(dst_path) + ".partial"
        if os.path.exists(partial_path_str):
            real_size = os.path.getsize(partial_path_str)
            self._on_size_changed(file_path, real_size)

        self.status_label.setText(gettext("msg_downloading"))
        self._spawn_download_worker(short_id, file_path, target_dir)

    def _spawn_download_worker(self, short_id: str, file_path: str, target_dir: str):
        """Create, wire up and start a download worker.

        The worker resumes from an existing .partial file, so this is also
        the re-entry point for _reconnect_download().
        """
        if self.worker is not None and self.worker.isRunning():
            # Never QThread.terminate() – cancel cooperatively and keep the
            # old worker alive until it has finished on its own.
            self.worker.cancel()
            _retire_worker(self.worker)

        self.worker = HfDownloadWorker(short_id, file_path, target_dir)
        self.worker.size_changed.connect(self._on_size_changed)
        self.worker.progress_percent.connect(self.progress_bar.setValue)
        self.worker.cdn_changed.connect(self._on_cdn_changed)
        self.worker.speed_changed.connect(self._on_speed_changed)
        self.worker.finished_signal.connect(self._on_download_finished)

        # Fresh display state for the new connection
        self._current_cdn = ""
        self._current_speed = None
        self.cdn_speed_label.setVisible(False)

        # Show progress bar during download
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 100)
        self.reconnect_btn.setVisible(True)
        self.worker.start()

    def _reconnect_download(self):
        """Restart the running download from its .partial file.

        A fresh connection gets a fresh CDN redirect from Hugging Face,
        which often lands on a different – usually faster – edge than the
        current one. This is a plain Range-resume against the official
        endpoint (the same thing browsers and standard download managers
        do), so it stays within HF's ToS: no signed-URL scraping, no
        third-party mirrors, no parallel chunk abuse.

        The replacement worker is spawned only after the old one has truly
        stopped: spawning earlier would race the old worker's final
        in-flight write against the new worker's resume offset and could
        corrupt the .partial file. A polling timer waits for the stop –
        connecting to QThread.finished would race the other way (the worker
        can finish before the connection exists, and the emission is lost).
        """
        if self.worker is None or not self.worker.isRunning():
            return
        short_id = self.worker.short_id
        file_path = self.worker.file_path
        target_dir = self.worker.target_dir

        old = self.worker
        self.worker = None
        self._reconnect_params = (short_id, file_path, target_dir)
        self._reconnect_old = old
        self.status_label.setText(gettext("msg_reconnecting"))

        # Cancel quietly: detach disconnects the old worker's signals first,
        # so its "cancelled" outcome cannot pop an error or touch the UI.
        self._detach_worker(old)

        if self._reconnect_timer is None:
            self._reconnect_timer = QTimer(self)
            self._reconnect_timer.setInterval(100)
            self._reconnect_timer.timeout.connect(self._check_reconnect)
        self._reconnect_timer.start()

    def _check_reconnect(self):
        """Spawn the replacement download once the old worker has stopped."""
        if self._reconnect_params is None or self._shutting_down:
            if self._reconnect_timer is not None:
                self._reconnect_timer.stop()
            self._reconnect_old = None
            return
        old = self._reconnect_old
        if old is not None and old.isRunning():
            return  # old worker still winding down
        if self._reconnect_timer is not None:
            self._reconnect_timer.stop()
        self._reconnect_old = None
        params = self._reconnect_params
        self._reconnect_params = None
        self._spawn_download_worker(*params)

    def _on_cdn_changed(self, host: str):
        self._current_cdn = host
        self._update_cdn_speed_label()

    def _on_speed_changed(self, mbs: float):
        self._current_speed = mbs
        self._update_cdn_speed_label()

    def _update_cdn_speed_label(self):
        parts = []
        if self._current_speed is not None:
            parts.append(f"{self._current_speed:.1f} MB/s")
        if self._current_cdn:
            parts.append(f"CDN: {self._current_cdn}")
        self.cdn_speed_label.setText(" · ".join(parts))
        self.cdn_speed_label.setVisible(bool(parts))

    def _start_batch_download(self):
        """Start downloading all model files (.gguf/.basalt) of the listing."""
        text = self.url_edit.text().strip()
        if not text:
            QMessageBox.warning(self, gettext("hf_dl_dialog_title"),
                                gettext("msg_no_url_entered"))
            return

        if not self._file_list:
            QMessageBox.warning(self, gettext("hf_dl_dialog_title"),
                                gettext("msg_no_files_found"))
            return

        try:
            short_id, _ = parse_hf_url(text)
        except ValueError as exc:
            QMessageBox.warning(self, gettext("hf_dl_dialog_title"), str(exc))
            return

        # .basalt files go flat into the Basalt model directory. A mixed
        # .gguf/.basalt listing does not occur in practice — when .basalt
        # files are present, the whole batch goes there.
        if any(f["filename"].lower().endswith(".basalt") for f in self._file_list):
            base_dir = get_basalt_model_directory(self)
            if not base_dir:
                return  # user cancelled the directory question
        else:
            model_dir = self._get_model_directory()
            repo_subdir = short_id.replace("/", "_")
            model_dir_stripped = model_dir.rstrip(os.sep)
            if model_dir_stripped.endswith(os.sep + repo_subdir) or model_dir_stripped == repo_subdir:
                base_dir = model_dir_stripped
            else:
                base_dir = os.path.join(model_dir, repo_subdir)

        # Files are grouped under their subdirectories (e.g. UD-Q4_K_XL/)
        files = sorted(self._file_list, key=lambda f: f["filename"])
        missing = [f for f in files if not (Path(base_dir) / f["filename"]).exists()]
        if not missing:
            QMessageBox.information(self, gettext("hf_dl_dialog_title"),
                                    gettext("msg_batch_all_downloaded"))
            return

        # --- Disk space check for all missing files ----------------------
        total_size = sum(f.get("size_bytes", 0) for f in missing)
        if total_size > 0:
            if not self._check_disk_space(base_dir, total_size):
                return

        # --- Confirm ------------------------------------------------------
        total_human = human_size(total_size) if total_size else "?"
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle(gettext("hf_dl_dialog_title"))
        msg_box.setText(gettext("msg_batch_confirm").format(
            count=len(missing), size=total_human, path=base_dir
        ))
        yes_btn = msg_box.addButton(
            gettext("msg_yes"), QMessageBox.ButtonRole.YesRole
        )
        no_btn = msg_box.addButton(
            gettext("msg_no"), QMessageBox.ButtonRole.NoRole
        )
        msg_box.setDefaultButton(no_btn)
        msg_box.exec()
        if msg_box.clickedButton() != yes_btn:
            return

        # --- Start the batch worker ---------------------------------------
        self.download_btn.setEnabled(False)
        self.batch_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 100)
        self.status_label.setText(gettext("msg_downloading"))
        self._last_dst = None
        self._last_batch_files = [str(Path(base_dir) / f["filename"]) for f in missing]

        if self.batch_worker is not None and self.batch_worker.isRunning():
            self.batch_worker.cancel()
            self.batch_worker.wait(3000)

        self.batch_worker = BatchDownloadWorker(
            short_id, [f["filename"] for f in missing], base_dir
        )
        self.batch_worker.file_started.connect(self._on_batch_file_started)
        self.batch_worker.size_changed.connect(self._on_size_changed)
        self.batch_worker.progress_percent.connect(self.progress_bar.setValue)
        self.batch_worker.finished_signal.connect(self._on_batch_finished)
        self.batch_worker.start()

    def _on_batch_file_started(self, index: int, total: int, file_path: str):
        """Show which file of the batch is being downloaded."""
        self.status_label.setText(
            gettext("msg_downloading_file").format(index=index, total=total, file=file_path)
        )
        self.progress_bar.setValue(0)
        self.progress_bar.setRange(0, 100)

    def _on_batch_finished(self, success: bool, message: str):
        """Handle batch download completion."""
        if self._shutting_down:
            return  # user cancelled – no error popup, dialog is closing
        self.progress_bar.setValue(100 if success else 0)
        self.size_label.setVisible(True)
        self.download_btn.setEnabled(True)
        self.batch_btn.setEnabled(True)
        if success:
            stats_line = self._stats_line(
                getattr(self.batch_worker, "last_stats", None)
                if self.batch_worker else None)
            text = message + (f"\n\n{stats_line}" if stats_line else "")
            QMessageBox.information(self, gettext("hf_dl_dialog_title"), text)
            # Neu heruntergeladene Dateien mit GGUF Radar scannen; ohne Scan
            # schliesst der Dialog direkt nach der Bestätigung (close_after
            # schliesst ihn nach dem Scan-Ergebnis).
            if not self._start_post_download_scan(
                self._last_batch_files, close_after=True
            ):
                self.reject()
        else:
            QMessageBox.critical(self, gettext("hf_dl_dialog_title"), message)
        self.status_label.setText(message)

    def _stats_line(self, stats: dict | None) -> str:
        """Statistik-Zeile für die Download-Bestätigung (Dauer/Ø-Tempo/Größe).

        Leerer String, wenn keine Statistik vorliegt (z. B. Reconnect-Pfad).
        """
        if not stats:
            return ""
        size = stats.get("total_bytes") or stats.get("bytes") or 0
        return gettext("msg_download_stats").format(
            duration=_format_duration(stats.get("duration", 0.0)),
            speed=f"{stats.get('speed_mbs', 0.0):.1f}",
            size=human_size(size),
        )

    # ===================================================================
    # GGUF Radar Nach-Download-Scan
    # ===================================================================

    def _start_post_download_scan(self, files: list[str], close_after: bool = False) -> bool:
        """Scannt neu heruntergeladene Modell-Dateien (.gguf/.basalt).

        Nur die neu heruntergeladenen Dateien, nicht den ganzen Model-Ordner.
        Liefert True, wenn ein Scan gestartet wurde (Dialog bleibt bis zum
        Ergebnis offen), sonst False (Dialog darf schliessen).
        """
        files = [f for f in files if f and os.path.exists(f)
                 and f.lower().endswith((".gguf", ".basalt"))]
        if not files or not _scan_on_download_enabled():
            return False

        # Lokaler Import: Download-Dialog funktioniert auch ohne numpy/jinja2,
        # dann wird der Scan mit Hinweis übersprungen.
        try:
            from ui.gguf_scan_dialog import GgufScanWorker
        except Exception as exc:
            self.status_label.setText(gettext("msg_scan_unavailable").format(error=str(exc)))
            return False

        if self.scan_worker is not None and self.scan_worker.isRunning():
            self.scan_worker.cancel()
            self.scan_worker.wait(3000)

        self._scan_files = files
        self._scan_close_after = close_after
        self.scan_worker = GgufScanWorker(files, parent=self)
        self.scan_worker.progress.connect(self._on_scan_progress)
        self.scan_worker.finished_signal.connect(self._on_scan_finished)

        # UI-Zustand: scannen (neue Downloads verhindern, bis fertig)
        self.url_edit.setEnabled(False)
        self.file_combo.setEnabled(False)
        self.download_btn.setEnabled(False)
        self.batch_btn.setEnabled(False)
        self.size_label.setVisible(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self._update_scan_status(0)
        self.scan_worker.start()
        return True

    def _update_scan_status(self, index: int):
        total = len(self._scan_files)
        name = Path(self._scan_files[index]).name if 0 <= index < total else ""
        self.status_label.setText(
            gettext("msg_scanning_model").format(index=index + 1, total=total, file=name)
        )

    def _on_scan_progress(self, progress):
        index, done, total = progress
        # Queued-Signale nach Dialog-Zerstörung abfangen: wenn der
        # Download-Dialog schon geschlossen ist, sind die Widgets
        # gelöschte C++-Zweige — ein RuntimeError in diesem Slot würde
        # in PyQt6 mit qFatal aborten.
        try:
            if total > 0:
                self.progress_bar.setValue(int(done * 100 // total))
            self._update_scan_status(index)
        except RuntimeError:
            pass

    def _on_scan_finished(self, results: list):
        self.download_btn.setEnabled(True)
        self.batch_btn.setEnabled(True)
        self.url_edit.setEnabled(True)
        self.file_combo.setEnabled(True)
        self.progress_bar.setVisible(False)

        if results:
            from ui.gguf_scan_dialog import GgufScanResultDialog

            dialog = GgufScanResultDialog(
                self, results, light_theme=self.current_light_theme
            )
            dialog.exec()
            order = {"CLEAN": 0, "INCOMPLETE": 1, "ERROR": 2, "SUSPICIOUS": 3, "MALICIOUS": 4}
            worst = max((r.verdict for r in results), key=lambda v: order.get(v, 0))
            self.status_label.setText(
                gettext("msg_scan_done").format(count=len(results), verdict=worst)
            )
        if self._scan_close_after:
            self.reject()

    def _on_size_changed(self, filename: str, current_bytes: int):
        """Update file size label from filesystem."""
        self.size_label.setVisible(True)

        # Ignore zero — means worker hasn't written anything yet.
        if current_bytes <= 0:
            return

        # Debug: log raw value before processing

        # Simple approach: display the raw on-disk size directly.
        # The worker already calls os.path.getsize() which is the source of truth.
        new_display = human_size(current_bytes)
        self.size_label.setText(new_display)

    def _on_download_finished(self, success: bool, message: str):
        """Handle download completion."""
        if self._shutting_down:
            return  # user cancelled – no error popup, dialog is closing
        # Download (or its reconnect chain) ended – hide the live indicators
        self.reconnect_btn.setVisible(False)
        self.cdn_speed_label.setVisible(False)
        # Set final progress bar state
        self.progress_bar.setValue(100 if success else 0)
        # Ensure size label is visible
        self.size_label.setVisible(True)
        self.download_btn.setEnabled(True)
        if success:
            stats_line = self._stats_line(
                getattr(self.worker, "last_stats", None) if self.worker else None)
            text = message + (f"\n\n{stats_line}" if stats_line else "")
            QMessageBox.information(self, gettext("hf_dl_dialog_title"), text)
            # Ask whether to adopt a downloaded mmproj as the current setting
            self._ask_mmproj_adoption()
            # GGUF Radar Scan: bei gestartetem Scan bleibt der Dialog bis zum
            # Ergebnis offen (s. _on_scan_finished), sonst schliessen.
            if not self._start_post_download_scan(
                [self._last_dst] if self._last_dst else [], close_after=True
            ):
                self.reject()
        else:
            QMessageBox.critical(self, gettext("hf_dl_dialog_title"), message)
            # Leave dialog open on error so user can try again
        self.status_label.setText(message)

    def _ask_mmproj_adoption(self):
        """After a successful mmproj download, ask whether to adopt the file
        as the current mmproj setting in the main window."""
        dst = getattr(self, "_last_dst", None)
        if not dst or not _is_mmproj_file(dst):
            return
        window = self.parent()
        if window is None or not hasattr(window, "mmproj_line"):
            return
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle(gettext("msg_mmproj_adopt_title"))
        msg_box.setText(gettext("msg_mmproj_adopt").format(path=dst))
        yes_btn = msg_box.addButton(
            gettext("msg_yes"), QMessageBox.ButtonRole.YesRole
        )
        no_btn = msg_box.addButton(
            gettext("msg_no"), QMessageBox.ButtonRole.NoRole
        )
        msg_box.setDefaultButton(no_btn)
        msg_box.exec()
        if msg_box.clickedButton() == yes_btn:
            # setText triggers textChanged -> validation turns the path green
            window.mmproj_line.setText(dst)

    def apply_theme(self, use_light: bool):
        """Apply light or dark theme to the dialog."""
        if use_light:
            self.setStyleSheet("""
                QDialog {
                    background-color: #f5f5f5;
                }
                QLabel {
                    color: #333;
                }
                QLineEdit, QComboBox, QProgressBar {
                    background-color: #fff;
                    border: 1px solid #ccc;
                    border-radius: 3px;
                    padding: 4px;
                }
                QProgressBar::chunk {
                    background-color: #0078d7;
                    border-radius: 2px;
                }
                QPushButton {
                    background-color: #e0e0e0;
                    border: 1px solid #bbb;
                    border-radius: 3px;
                    padding: 6px 12px;
                }
                QPushButton:hover {
                    background-color: #d0d0d0;
                }
                QPushButton:disabled {
                    color: #999;
                }
            """)
        else:
            self.setStyleSheet("""
                QDialog {
                    background-color: #1e1e1e;
                }
                QLabel {
                    color: #ddd;
                }
                QLineEdit, QComboBox, QProgressBar {
                    background-color: #2a2a2a;
                    border: 1px solid #444;
                    border-radius: 3px;
                    padding: 4px;
                    color: #ddd;
                }
                QProgressBar::chunk {
                    background-color: #0078d7;
                    border-radius: 2px;
                }
                QComboBox::drop-down {
                    border: none;
                }
                QPushButton {
                    background-color: #3a3a3a;
                    border: 1px solid #555;
                    border-radius: 3px;
                    padding: 6px 12px;
                    color: #ddd;
                }
                QPushButton:hover {
                    background-color: #4a4a4a;
                }
                QPushButton:disabled {
                    color: #777;
                }
            """
)

    def _window_icon(self):
        """Return a small icon with the 🤗 character rendered on it."""
        from PyQt6.QtGui import QPixmap, QPainter, QFont, QIcon
        from PyQt6.QtCore import Qt, QRect

        size = 48
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setFont(QFont("Apple Color Emoji", 28))
        painter.setPen(Qt.GlobalColor.white)
        painter.drawText(QRect(0, 0, size, size), Qt.AlignmentFlag.AlignCenter, "\U0001F917")
        painter.end()
        return QIcon(pixmap)

    def _begin_shutdown(self):
        """Cancel all running workers without blocking the GUI thread.

        Returns True if everything already stopped (dialog may close now),
        False if a deferred close was scheduled instead. Closing a dialog
        while one of its QThreads is still running aborts the process, so
        the actual close is deferred until every worker has finished.
        """
        running = [
            w for w in (self.worker, self.batch_worker, self.scan_worker)
            if w is not None and w.isRunning()
        ]
        for w in running:
            try:
                w.cancel()
            except Exception:
                pass

        if not running:
            return True

        # Give workers a moment to stop; meanwhile the GUI stays responsive
        # and shows a status instead of freezing on worker.wait().
        self._shutting_down = True
        self._shutdown_started = time.monotonic()
        self._reconnect_params = None  # abort a pending reconnect spawn
        if self._reconnect_timer is not None:
            self._reconnect_timer.stop()
        self._reconnect_old = None
        self.status_label.setText(gettext("msg_download_cancel_requested"))
        self.download_btn.setEnabled(False)
        self.batch_btn.setEnabled(False)
        self.reconnect_btn.setEnabled(False)

        if self._shutdown_timer is None:
            self._shutdown_timer = QTimer(self)
            self._shutdown_timer.setInterval(200)
            self._shutdown_timer.timeout.connect(self._check_shutdown)
        self._shutdown_timer.start()
        return False

    @staticmethod
    def _detach_worker(worker):
        """Last resort: a worker that refuses to die must not block the
        dialog forever, and must not be garbage-collected while running.
        Cancel it, cut every signal so nothing touches the dialog after it
        is gone, and keep the QThread object alive until it ends."""
        try:
            worker.cancel()
        except Exception:
            pass
        for sig_name in ("size_changed", "progress_percent", "finished_signal",
                         "cdn_changed", "speed_changed",
                         "file_started", "progress", "file_done",
                         "files_ready", "error_occurred"):
            sig = getattr(worker, sig_name, None)
            if sig is not None:
                try:
                    sig.disconnect()
                except Exception:
                    pass
        _retire_worker(worker)

    def _check_shutdown(self):
        """Poll from the event loop: close the dialog once all workers stopped."""
        still_running = [
            w for w in (self.worker, self.batch_worker, self.scan_worker)
            if w is not None and w.isRunning()
        ]
        if still_running:
            # Safety valve: after 20 s a cancelled worker should be long gone
            # (socket shutdown + cooperative flag). Detach stragglers so the
            # dialog can close without risking a crash.
            if time.monotonic() - getattr(self, "_shutdown_started", 0) < 20:
                return
            for w in still_running:
                self._detach_worker(w)
        if self._shutdown_timer is not None:
            self._shutdown_timer.stop()
        # Re-enter the normal close path; now that no worker runs, it closes.
        self.close()

    def reject(self):
        """Called when user clicks Cancel or the dialog is rejected.

        Cancels running downloads first. If a worker needs a moment to
        stop, the dialog stays open briefly (with a status message) and
        closes itself as soon as the worker has finished – closing while
        a QThread is still running would crash the app.
        """
        if self._begin_shutdown():
            super().reject()

    def closeEvent(self, event):
        """Cancel any running download when dialog is closed (e.g. via X button).

        Same deferred-close logic as reject(): the event is ignored while
        workers are still winding down, and the close is retried once they
        have stopped.
        """
        if self._begin_shutdown():
            event.accept()
        else:
            event.ignore()
