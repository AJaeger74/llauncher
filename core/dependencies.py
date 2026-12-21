"""Runtime dependency bootstrap.

requirements.txt declares llauncher's dependencies, but nothing installs
them automatically. This module closes that gap: ``ensure_package`` checks
whether a package is importable and, if not - missing *or* present but
broken (e.g. a shared-library mismatch in a system install) - installs it
with pip using the current interpreter and retries the import.

Current consumer: ``ensure_pymupdf`` (PDF benchmark text extraction).
"""

import importlib
import subprocess
import sys

_PIP_TIMEOUT_SECONDS = 300


def ensure_package(pip_name: str, import_names: list, message_cb=None):
    """Make sure ``pip_name`` is importable, installing it via pip if needed.

    Tries each name in ``import_names`` (in order) and returns the first
    module that imports. If none import, runs ``pip install`` with the
    current interpreter - user site first, then a plain install as fallback
    - and retries the import. ``message_cb`` (optional, callable taking a
    str) receives progress and error text.

    Returns the imported module, or None if it could not be made
    importable.
    """
    # Fast path: already importable -> no side effects.
    for name in import_names:
        try:
            return importlib.import_module(name)
        except ImportError:
            continue

    if message_cb:
        message_cb(f"{pip_name} is not importable - installing it now "
                   f"(this can take a minute)...\n")

    # Fallback chain: least-invasive install first.
    #   --user                         -> user site (standard)
    #   --user --break-system-packages  -> user site, overrides PEP 668 marker
    #   --break-system-packages        -> system-wide (last resort)
    pip_variants = (
        ["--user"],
        ["--user", "--break-system-packages"],
        ["--break-system-packages"],
    )
    installed = False
    for args in pip_variants:
        cmd = [sys.executable, "-m", "pip", "install", *args, pip_name]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True,
                                 timeout=_PIP_TIMEOUT_SECONDS)
        except (subprocess.TimeoutExpired, OSError) as exc:
            if message_cb:
                message_cb(f"pip run failed: {exc}\n")
            continue
        if res.returncode == 0:
            installed = True
            break
        if message_cb:
            scope = " ".join(args) if args else "default"
            tail = "\n".join((res.stderr or res.stdout).strip().splitlines()[-6:])
            message_cb(f"pip install [{scope}] failed:\n{tail}\n")

    if not installed:
        if message_cb:
            message_cb(f"Could not install {pip_name} automatically. "
                       f"Try manually: {sys.executable} -m pip install {pip_name}\n")
        return None

    # Pick up newly installed files and drop modules from the failed attempt.
    importlib.invalidate_caches()
    for name in import_names:
        sys.modules.pop(name, None)

    for name in import_names:
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        if message_cb:
            message_cb(f"{pip_name} installed - '{name}' is importable now.\n")
        return module

    if message_cb:
        message_cb(f"{pip_name} installed but still not importable - "
                   f"check the pip output above.\n")
    return None


def ensure_pymupdf(message_cb=None):
    """Ensure PyMuPDF (PDF text extraction for benchmarks) is importable.

    Returns the module (``pymupdf`` preferred, ``fitz`` accepted) or None.
    """
    return ensure_package("PyMuPDF", ["pymupdf", "fitz"], message_cb=message_cb)