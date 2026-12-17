"""Extracts the chat templates of a GGUF file as plain text, without running them.

Only the metadata of the file is read. For a local file, the tensors are not inspected. For a file on
Hugging Face, only the header is fetched with Range requests. Each template is written with the same
bytes that the file stores, so that it can be read, compared or diffed with other tools.
"""

from __future__ import annotations

import hashlib
import re
import struct
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .parser import GGUFValueType, parse_gguf_file, parse_gguf_partial_bytes
from .verdict import (
    CHAT_TEMPLATE_KEY,
    MAX_NAMED_TEMPLATES,
    PRIORITY_KEYS,
    gguf_template_texts,
)

# --- Hugging Face helpers (compact, vendored from upstream hf_scanner.py) ----
# llauncher vendors only local scanning; these three helpers keep `extract()`
# working for Hugging Face targets as well. Stdlib only, no token required for
# public repositories.

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass as _dataclass

HF_HOST = "huggingface.co"
HF_API_BASE = f"https://{HF_HOST}/api/models"
USER_AGENT = "gguf-radar/0.2.0"


@_dataclass
class ParsedHFTarget:
    raw: str
    repo_id: str
    revision: str = "main"
    filename: str | None = None


def _build_headers(token: str | None, extra: dict[str, str] | None = None) -> dict[str, str]:
    hdrs = {"User-Agent": USER_AGENT}
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    if extra:
        hdrs.update(extra)
    return hdrs


def _http_get_json(url: str, token: str | None = None, timeout: int = 25) -> Any:
    req = urllib.request.Request(url, headers=_build_headers(token, {"Accept": "application/json"}))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _http_fetch_range(
    url: str,
    start: int,
    end_inclusive: int,
    token: str | None = None,
    timeout: int = 30,
) -> tuple[bytes, int | None]:
    req = urllib.request.Request(
        url,
        headers=_build_headers(token, {"Range": f"bytes={start}-{end_inclusive}"}),
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        if status not in (200, 206):
            raise RuntimeError(f"Unexpected HTTP {status}")
        total_size: int | None = None
        cr = resp.headers.get("Content-Range", "")
        if "/" in cr:
            tail = cr.split("/")[-1].strip()
            if tail.isdigit():
                total_size = int(tail)
        elif status == 200:
            cl = resp.headers.get("Content-Length", "")
            if cl.isdigit():
                total_size = int(cl)
        data = resp.read()
        return data, total_size


def parse_hf_target(raw: str) -> ParsedHFTarget | None:
    """Parses a Hugging Face URL or `owner/repo` string into a structured target.

    Returns None if `raw` looks like a local filesystem path.
    """
    s = raw.strip()
    if not s:
        return None

    # Existing local file or directory always takes priority
    p = Path(s)
    if p.exists() or s.startswith(("./", "../", "/", "~")) or (
        s.lower().endswith(".gguf") and "://" not in s and ":" not in s
    ):
        if not s.startswith(("http://", "https://")):
            return None

    if s.startswith(("http://", "https://")):
        u = urllib.parse.urlparse(s)
        host = (u.hostname or "").lower()
        if host not in (HF_HOST, f"www.{HF_HOST}", "hf.co", "www.hf.co"):
            return None
        parts = [urllib.parse.unquote(seg) for seg in u.path.split("/") if seg]
        if len(parts) < 2:
            raise ValueError(f"Invalid Hugging Face model URL: {raw}")
        repo_id = f"{parts[0]}/{parts[1]}"
        revision = "main"
        filename = None
        if len(parts) >= 4 and parts[2] in ("blob", "resolve", "raw"):
            revision = parts[3]
            if len(parts) >= 5:
                filename = "/".join(parts[4:])
        elif len(parts) >= 4 and parts[2] == "tree":
            revision = parts[3]
        qs = urllib.parse.parse_qs(u.query)
        if not filename and "show_file_info" in qs and qs["show_file_info"]:
            filename = qs["show_file_info"][0]
        return ParsedHFTarget(raw=s, repo_id=repo_id, revision=revision, filename=filename)

    # Support `owner/repo:path/to/file.gguf` or bare `owner/repo`
    if ":" in s and not Path(s).drive:
        repo_part, file_part = s.split(":", 1)
        segs = [seg for seg in repo_part.split("/") if seg]
        if len(segs) == 2 and file_part:
            return ParsedHFTarget(raw=s, repo_id=f"{segs[0]}/{segs[1]}", filename=file_part)

    segs = [seg for seg in s.split("/") if seg]
    if len(segs) == 2 and all(seg not in (".", "..") for seg in segs):
        return ParsedHFTarget(raw=s, repo_id=f"{segs[0]}/{segs[1]}")

    return None


def resolve_hf_token(explicit_token: str | None = None) -> str | None:
    """Returns explicit token if supplied, else falls back to HF_TOKEN env var, else None."""
    if explicit_token and explicit_token.strip():
        return explicit_token.strip()
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    return None


def list_repo_files(
    repo_id: str,
    revision: str = "main",
    token: str | None = None,
    timeout: int = 25,
) -> list[str]:
    """Lists the file names of a Hugging Face repository through the Hub API."""
    api_url = f"{HF_API_BASE}/{repo_id}"
    if revision != "main":
        api_url += f"/revision/{urllib.parse.quote(revision, safe='')}"
    meta = _http_get_json(api_url, token=token, timeout=timeout)
    return [s["rfilename"] for s in meta.get("siblings") or [] if s.get("rfilename")]


def _remote_gguf_url(repo_id: str, filename: str, revision: str) -> str:
    encoded_file = urllib.parse.quote(filename, safe="/")
    return (
        f"https://{HF_HOST}/{repo_id}/resolve/"
        f"{urllib.parse.quote(revision, safe='')}/{encoded_file}"
    )


def read_remote_gguf_header(
    repo_id: str,
    filename: str,
    revision: str = "main",
    token: str | None = None,
    timeout: int = 30,
) -> tuple[Any, bytes]:
    """Returns the parsed header of a remote GGUF file and the bytes it was parsed from,
    read with Range requests. Adaptive budget up to 32 MB for very large vocabularies."""
    url = _remote_gguf_url(repo_id, filename, revision)
    chunk_targets = [512 * 1024, 2 * 1024 * 1024, 6 * 1024 * 1024, 16 * 1024 * 1024, 32 * 1024 * 1024]
    buf = b""
    total_sz = None
    rep = None
    for target_end in chunk_targets:
        start_off = len(buf)
        if total_sz is not None and start_off >= total_sz:
            break
        req_end = target_end - 1 if total_sz is None else min(target_end - 1, total_sz - 1)
        chunk, t_sz = _http_fetch_range(url, start_off, req_end, token=token, timeout=timeout)
        buf += chunk
        if t_sz is not None:
            total_sz = t_sz
        try:
            parsed = parse_gguf_partial_bytes(buf, source_name=filename, total_file_size=total_sz)
            if parsed.tensor_dir_complete or (total_sz is not None and len(buf) >= total_sz):
                rep = parsed
                break
        except EOFError:
            if total_sz is not None and len(buf) >= total_sz:
                break
            continue
    if rep is None:
        raise ValueError("GGUF header exceeded 32 MB adaptive Range budget")
    return rep, buf

# A crafted file can hold a very long template name. The part of a file name that is taken from it
# is cut to this length.
MAX_NAME_IN_FILE = 64
_FIRST_SHARD = re.compile(r"-0*1-of-\d+\.gguf$", re.I)
_SHARD_SUFFIX = re.compile(r"-\d+-of-\d+$", re.I)
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9_-]+")
# Windows keeps these names for devices, with any extension. The list is fixed by the system.
_WINDOWS_DEVICE_NAME = re.compile(r"^(con|prn|aux|nul|com[0-9]|lpt[0-9])$", re.I)


@dataclass
class ExtractedTemplates:
    """The chat templates of one GGUF file, by metadata key, default template first."""

    source: str
    templates: dict[str, str] = field(default_factory=dict)
    # The bytes of each template as the file stores them. `templates` holds the same text decoded as
    # UTF-8, where a byte sequence that is not valid UTF-8 becomes U+FFFD.
    raw: dict[str, bytes] = field(default_factory=dict)
    # Keys of named templates that were left out because the file holds more than the limit.
    skipped: list[str] = field(default_factory=list)
    # Other GGUF files of the same repository that were not read. Their templates can differ.
    other_files: list[str] = field(default_factory=list)
    is_remote: bool = False

    def data(self, key: str) -> bytes:
        """The bytes to write for the template under `key`."""
        if key in self.raw:
            return self.raw[key]
        return self.templates[key].encode("utf-8", errors="replace")

    def is_valid_utf8(self, key: str) -> bool:
        try:
            self.data(key).decode("utf-8")
        except UnicodeDecodeError:
            return False
        return True


def _pick_gguf(names: list[str]) -> tuple[str, list[str]]:
    """Picks the GGUF file of a repository to read. The metadata of a split model is in its first shard,
    so a first shard comes before other files. Returns the file and the other GGUF files."""
    ggufs = sorted(n for n in names if n.lower().endswith(".gguf"))
    if not ggufs:
        raise ValueError("the repository holds no .gguf file")
    # A later shard of a split model holds no metadata of its own and is not a candidate.
    candidates = [n for n in ggufs if _FIRST_SHARD.search(n) or not re.search(r"-\d+-of-\d+\.gguf$", n, re.I)]
    chosen = (candidates or ggufs)[0]
    others = [n for n in candidates if n != chosen]
    return chosen, others


def _raw_string_value(read_at: Callable[[int, int], bytes], entry: Any) -> bytes | None:
    """The bytes of a string value as the file stores them, or None when they cannot be read.

    A metadata entry is the key (a length of 8 bytes and the key bytes), the value type (4 bytes) and,
    for a string, a length of 8 bytes and the string bytes."""
    if entry.value_type != int(GGUFValueType.STRING):
        return None
    head = read_at(entry.start_offset, 8)
    if len(head) != 8:
        return None
    pos = entry.start_offset + 8 + struct.unpack("<Q", head)[0] + 4
    head = read_at(pos, 8)
    if len(head) != 8:
        return None
    length = struct.unpack("<Q", head)[0]
    if pos + 8 + length != entry.end_offset:
        return None
    data = read_at(pos + 8, length)
    return data if len(data) == length else None


def _collect(
    source: str,
    rep: Any,
    read_at: Callable[[int, int], bytes],
    max_named: int | None,
) -> ExtractedTemplates:
    """Takes the templates out of a parsed header. When a key appears twice, the last value wins."""
    texts = gguf_template_texts(rep.get_kv_dict_last_wins())
    last = {kv.key: kv for kv in rep.kv_entries}
    out = ExtractedTemplates(source=source)
    named = 0
    for key, text in texts.items():
        if key not in PRIORITY_KEYS:
            named += 1
            if max_named is not None and named > max_named:
                out.skipped.append(key)
                continue
        out.templates[key] = text
        raw = _raw_string_value(read_at, last[key])
        if raw is not None:
            out.raw[key] = raw
    return out


def extract(
    target: str,
    token: str | None = None,
    timeout: int = 30,
    max_named: int | None = MAX_NAMED_TEMPLATES,
) -> ExtractedTemplates:
    """Reads the chat templates of a local `.gguf` file or of a GGUF file on Hugging Face.

    `target` is a path, a Hugging Face URL of a file, or a repository (`owner/name` or its URL). For a
    repository, the first GGUF file in name order is read, a first shard before other files, and the
    other GGUF files are listed in `other_files`. When a metadata key appears twice, the last value wins,
    as in the rest of GGUF Radar.

    A crafted file can hold thousands of named templates. Besides the default template and `tool_use`,
    at most `max_named` named templates are returned, and the keys of the others are listed in
    `skipped`. Pass None to get all of them.
    """
    hf = parse_hf_target(target)
    if hf is None:
        rep = parse_gguf_file(target, inspect_slack=False, inspect_dead_blocks=False)
        with open(target, "rb") as fh:

            def read_at(offset: int, size: int) -> bytes:
                fh.seek(offset)
                return fh.read(size)

            return _collect(str(target), rep, read_at, max_named)

    filename = hf.filename
    others: list[str] = []
    if filename is None:
        filename, others = _pick_gguf(list_repo_files(hf.repo_id, hf.revision, token=token, timeout=timeout))
    elif not filename.lower().endswith(".gguf"):
        raise ValueError(f"{filename} is not a .gguf file")
    rep, buf = read_remote_gguf_header(hf.repo_id, filename, hf.revision, token=token, timeout=timeout)
    out = _collect(
        f"{hf.repo_id}/{filename}@{hf.revision}",
        rep,
        lambda offset, size: buf[offset : offset + size],
        max_named,
    )
    out.other_files = others
    out.is_remote = True
    return out


def _not_a_device_name(name: str) -> str:
    """Windows opens a device, not a file, for names such as `CON.txt`. Such a name gets `_` in front."""
    return "_" + name if _WINDOWS_DEVICE_NAME.match(name.split(".", 1)[0]) else name


def default_output_path(extracted: ExtractedTemplates, folder: str | Path = ".") -> Path:
    """The file for the default template when no output is given: `<model>.chat_template.txt` in `folder`.

    The model name is the GGUF file name without `.gguf` and without a shard suffix such as
    `-00001-of-00008`. A name from Hugging Face is not trusted, so only letters, digits, `.`, `_` and `-`
    are kept, and the file stays in `folder`."""
    name = extracted.source.rsplit("@", 1)[0] if extracted.is_remote else extracted.source
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    if name.lower().endswith(".gguf"):
        name = name[:-5]
    name = _SHARD_SUFFIX.sub("", name)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")[: MAX_NAME_IN_FILE * 2] or "model"
    return Path(folder) / f"{_not_a_device_name(safe)}.chat_template.txt"


def template_output_path(base: Path, key: str) -> Path:
    """The file for the template under `key`. The default template goes to `base`. A named template goes
    next to it, as `chat_template.tool_use.txt` for `chat_template.txt`. The name comes from the model
    file, so only letters, digits, `_` and `-` are kept, and the file stays in the folder of `base`."""
    if key == CHAT_TEMPLATE_KEY:
        return base
    name = key[len(CHAT_TEMPLATE_KEY) + 1 :] if key.startswith(CHAT_TEMPLATE_KEY + ".") else key
    safe = _UNSAFE_NAME_CHARS.sub("_", name).strip("_")[:MAX_NAME_IN_FILE] or "unnamed"
    # Two names can map to the same safe name, so a short hash of the real key keeps them apart.
    if safe != name:
        safe += "-" + hashlib.sha256(key.encode("utf-8", errors="replace")).hexdigest()[:8]
    suffix = base.suffix or ".txt"
    stem = base.name[: -len(base.suffix)] if base.suffix else base.name
    return base.with_name(f"{stem}.{safe}{suffix}")


def write_templates(
    extracted: ExtractedTemplates,
    base: str | Path,
    overwrite: bool = False,
) -> list[tuple[str, Path, str]]:
    """Writes every template with the bytes that the file stores. Returns (key, path, sha256) for each
    file written.

    A file that exists is not replaced unless `overwrite` is true. The check is made for all files before
    the first one is written, so a FileExistsError means that nothing was written."""
    base_p = Path(base)
    plan = [(key, template_output_path(base_p, key)) for key in extracted.templates]
    if not overwrite:
        for _, out in plan:
            if out.exists() or out.is_symlink():
                raise FileExistsError(str(out))
    base_p.parent.mkdir(parents=True, exist_ok=True)
    written: list[tuple[str, Path, str]] = []
    for key, out in plan:
        data = extracted.data(key)
        # Mode "x" fails when the file appeared after the check above.
        with open(out, "wb" if overwrite else "xb") as fh:
            fh.write(data)
        written.append((key, out, hashlib.sha256(data).hexdigest()))
    return written
