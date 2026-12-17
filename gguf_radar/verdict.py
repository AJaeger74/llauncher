"""Verdict logic for local GGUF scans.

Vendored from: gguf-radar v0.2.0 d304306 (MIT, © 2026 @Root0ne).
Upstream keeps FileScanResult, compute_verdict and scan_local_gguf in
hf_scanner.py (next to the remote Hugging Face scanner). llauncher vendors
only local scanning, so this module is the self-contained home for that
logic, plus the template-audit helpers (gguf_template_texts, audit_templates)
that upstream also keeps in hf_scanner.py.

llauncher addition:
- `scan_local_gguf` accepts an optional `progress_cb(done, total)` callback
  that upstream does not have; it is called while the tensor data of the
  quantized blocks is being read (the only part of a scan that takes
  noticeable time on large files).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from .parser import parse_gguf_file
from .template_ast import TemplateFinding, TemplateForensicReport, analyze_chat_template
from .unused_tokens import tokenizer_anomalies

MAX_ZERO_SCALE_TENSORS_REPORTED = 20

CHAT_TEMPLATE_KEY = "tokenizer.chat_template"
# llama.cpp reads only the default template and the template named `tool_use`, and it uses
# `tool_use` as the default when the default is empty. These two templates are always analyzed,
# whatever the limits below say.
TOOL_USE_KEY = CHAT_TEMPLATE_KEY + ".tool_use"
PRIORITY_KEYS = frozenset({CHAT_TEMPLATE_KEY, TOOL_USE_KEY})

# A crafted file can hold thousands of named templates, and each one costs analysis time.
# Besides the two templates in PRIORITY_KEYS, at most this many named templates are analyzed.
MAX_NAMED_TEMPLATES = 16
# The other templates are analyzed only while they add up to at most this many characters.
MAX_TEMPLATE_CHARS_TOTAL = 1024 * 1024
# Of one template, at most this many characters are analyzed, and that includes the two templates
# in PRIORITY_KEYS. The rest is not read.
MAX_TEMPLATE_CHARS = 1024 * 1024


def gguf_template_texts(kv: dict[str, Any]) -> dict[str, str]:
    """The chat templates in GGUF metadata, by metadata key.

    `tokenizer.chat_template` is the default template and `tokenizer.chat_template.<name>` is a
    named one. llama.cpp uses a named template when the default is empty, so a payload can live
    in a key that a scan of the default alone would never read. The default template comes
    first, then `tool_use`, then the other named templates in order of their keys. Templates that
    are empty or only white space are left out, because they hold nothing to read.
    """
    found = {
        key: value
        for key, value in kv.items()
        if isinstance(value, str)
        and value.strip()
        and (key == CHAT_TEMPLATE_KEY or key.startswith(CHAT_TEMPLATE_KEY + "."))
    }
    rank = {CHAT_TEMPLATE_KEY: 0, TOOL_USE_KEY: 1}
    return dict(sorted(found.items(), key=lambda item: (rank.get(item[0], 2), item[0])))


@dataclass
class FileScanResult:
    target: str
    source_type: str  # "local" | "basalt-local" (llauncher's basalt_scan.py)
    verdict: str = "CLEAN"  # "CLEAN" | "INCOMPLETE" | "SUSPICIOUS" | "MALICIOUS" | "ERROR"
    file_size: int | None = None
    bytes_inspected: int = 0
    gguf_version: int | None = None
    architecture: str = ""
    alignment: int | None = None
    expected_eof: int | None = None
    overlay_bytes: int = 0
    overlay_magic: list[str] = field(default_factory=list)
    overlay_entropy: float = 0.0
    slack_nonzero_bytes: int = 0
    # The parts of the file that the scan did not check completely. Each entry has the keys `part`
    # ("padding", "end_of_file" or "weights"), `status` ("not_checked" or "partly_checked") and `reason`.
    # The list is empty when every part was checked. A file with an entry here is never CLEAN.
    not_checked: list[dict[str, str]] = field(default_factory=list)
    zero_scale_data_blocks: int = 0
    # Zero-scale blocks with data in IQ tensors that have too few ordinary blocks to compare them with.
    zero_scale_uncompared_blocks: int = 0
    # Blocks with a scale that is not zero whose other unused bits hold data, for example under a zero sub-scale.
    partly_unused_data_blocks: int = 0
    dead_block_payloads: int = 0
    zero_scale_content: list[str] = field(default_factory=list)
    zero_scale_tensors: list[dict[str, Any]] = field(default_factory=list)
    neg_zero_scales: int = 0
    duplicate_keys: list[str] = field(default_factory=list)
    anomalies: list[str] = field(default_factory=list)
    template_risk_score: int = 0
    template_sha256: str = ""
    # The key of the template with the highest risk score. It is empty when the file has no template.
    template_key: str = ""
    template_findings: list[TemplateFinding] = field(default_factory=list)
    error: str | None = None


# The verdict when no check found anything, but a part of the file or of the target was not checked.
# CLEAN means that every check ran on the whole file and found nothing.
INCOMPLETE = "INCOMPLETE"


def _not_checked(res: FileScanResult, part: str, status: str, reason: str) -> None:
    res.not_checked.append({"part": part, "status": status, "reason": reason})


def audit_templates(
    res: FileScanResult,
    templates: dict[str, str],
    priority: frozenset[str] | set[str] = PRIORITY_KEYS,
    not_kept: int = 0,
) -> None:
    """Analyzes the templates and stores the result in `res`.

    The findings of all analyzed templates are kept, and each one names the key of its template.
    The risk score, the fingerprint and `template_key` are those of the template with the highest
    risk score. The verdict follows from all findings, so it is the one of the worst template.

    The work is bounded, and a limit never hides a template silently:

    - The templates in `priority` come first and are always analyzed.
    - Of the other templates, at most `MAX_NAMED_TEMPLATES` with at most
      `MAX_TEMPLATE_CHARS_TOTAL` characters in total are analyzed. For the rest, a medium
      finding `too_many_chat_templates` says how many were not analyzed.
    - Of one template, at most `MAX_TEMPLATE_CHARS` characters are analyzed. For a longer one,
      a medium finding `chat_template_too_large` says that the rest was not read.

    Both findings give the verdict `SUSPICIOUS` at least.
    """
    ordered = [k for k in templates if k in priority] + [k for k in templates if k not in priority]
    findings: list[TemplateFinding] = []
    worst: tuple[str, TemplateForensicReport, str] | None = None
    skipped = not_kept
    chars = 0
    named = 0
    for key in ordered:
        text = templates[key]
        if key not in priority:
            chars += len(text)
            named += 1
            if named > MAX_NAMED_TEMPLATES or chars > MAX_TEMPLATE_CHARS_TOTAL:
                skipped += 1
                continue
        shown = text[:MAX_TEMPLATE_CHARS]
        rep = analyze_chat_template(shown)
        findings.extend(replace(f, template_key=key) for f in rep.findings)
        if len(text) > len(shown):
            findings.append(
                TemplateFinding(
                    severity="MEDIUM",
                    category="chat_template_too_large",
                    description=(
                        f"The template has {len(text):,} characters. Only the first {len(shown):,} were "
                        "analyzed, and the rest was not read"
                    ),
                    template_key=key,
                )
            )
        if worst is None or rep.risk_score > worst[1].risk_score:
            digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
            worst = (key, rep, digest)
    if skipped:
        findings.append(
            TemplateFinding(
                severity="MEDIUM",
                category="too_many_chat_templates",
                description=(
                    f"The file holds {len(templates) + not_kept} chat templates. {skipped} of them were not analyzed, "
                    f"because the limits for templates other than the default and tool_use are "
                    f"{MAX_NAMED_TEMPLATES} templates and {MAX_TEMPLATE_CHARS_TOTAL:,} characters in total"
                ),
            )
        )
    if worst is not None:
        res.template_key = worst[0]
        res.template_risk_score = worst[1].risk_score
        res.template_sha256 = worst[2]
    res.template_findings = findings


def compute_verdict(res: FileScanResult) -> str:
    """Assigns CLEAN, INCOMPLETE, SUSPICIOUS, MALICIOUS, or ERROR.

    A finding gives SUSPICIOUS or MALICIOUS. Without a finding, the verdict is CLEAN only when
    `res.not_checked` is empty, and INCOMPLETE otherwise."""
    if res.error:
        return "ERROR"

    severities = {f.severity for f in res.template_findings}
    if "CRITICAL" in severities:
        return "MALICIOUS"

    # Confirmed structural concealment or payload overlay
    if res.overlay_bytes > 0 and (res.overlay_magic or res.overlay_entropy >= 6.5 or res.overlay_bytes >= 65536):
        return "MALICIOUS"
    if res.slack_nonzero_bytes > 0:
        return "MALICIOUS"
    if res.zero_scale_content:
        return "MALICIOUS"

    # Bytes under a zero scale are normal quantizer output unless something about them says otherwise,
    # so zero_scale_data_blocks alone does not change the verdict.
    if (
        "HIGH" in severities
        or "MEDIUM" in severities
        or res.overlay_bytes > 0
        or res.dead_block_payloads > 0
        or res.neg_zero_scales > 0
        or res.duplicate_keys
        or res.anomalies
    ):
        return "SUSPICIOUS"

    return INCOMPLETE if res.not_checked else "CLEAN"


def _local_coverage(res: FileScanResult, rep: Any, inspect_dead_blocks: bool) -> None:
    """Lists in `res.not_checked` the parts of a local file that the scan did not check completely."""
    no_table = "the tensor table could not be read completely"
    unknown = "the file has tensors of an unknown type, so their size is not known"
    if rep.padding_bytes_not_read is None:
        _not_checked(res, "padding", "not_checked", no_table)
    elif rep.padding_bytes_not_read > 0:
        _not_checked(
            res,
            "padding",
            "partly_checked",
            f"{rep.padding_bytes_not_read:,} padding bytes were not read, because a gap is longer than the limit "
            "or lies next to a tensor without data",
        )
    if rep.eof_bytes_not_read is None:
        _not_checked(res, "end_of_file", "not_checked", unknown if rep.unknown_quant_types else no_table)
    elif rep.eof_bytes_not_read > 0:
        _not_checked(
            res,
            "end_of_file",
            "partly_checked",
            f"{rep.eof_bytes_not_read:,} bytes after the last tensor were not read; "
            "only the first 4 MiB and the last 64 KiB of them are read",
        )
    dead = rep.dead_block_report
    if rep.n_tensors == 0:
        pass
    elif not inspect_dead_blocks:
        _not_checked(res, "weights", "not_checked", "the scan was asked not to read the weights")
    elif dead is None:
        _not_checked(res, "weights", "not_checked", no_table)
    elif dead.tensors_not_scanned > 0:
        _not_checked(
            res,
            "weights",
            "partly_checked",
            f"{dead.tensors_not_scanned:,} tensor(s) were not read, because the number of tensors was limited",
        )
    elif rep.unknown_quant_types:
        _not_checked(res, "weights", "partly_checked", unknown)


def scan_local_gguf(
    path: str | Path,
    max_dead_block_tensors: int | None = None,
    *,
    inspect_dead_blocks: bool = True,
    progress_cb: Callable[[int, int], None] | None = None,
) -> FileScanResult:
    """Scans a single local `.gguf` file without executing any template or payload.

    `inspect_dead_blocks=False` skips the zero-scale weight inspection (a faster scan that still
    checks header, templates, padding and the bytes after the last tensor); the result is then
    INCOMPLETE rather than CLEAN when nothing was found.

    `progress_cb` is called with (bytes_done, total_bytes) while the tensor data is read; the
    last call reports done == total. (llauncher addition.)
    """
    p = Path(path)
    res = FileScanResult(target=str(p), source_type="local")
    try:
        rep = parse_gguf_file(
            p,
            inspect_slack=True,
            inspect_dead_blocks=inspect_dead_blocks,
            max_dead_block_tensors=max_dead_block_tensors,
            progress_cb=progress_cb,
        )
        res.file_size = rep.file_size
        res.gguf_version = rep.version
        res.alignment = rep.alignment
        res.expected_eof = rep.expected_eof_offset
        res.duplicate_keys = list(rep.duplicate_keys.keys())
        res.anomalies = list(rep.parser_anomalies)
        res.anomalies.extend(tokenizer_anomalies(rep))

        kv = rep.get_kv_dict_last_wins()
        res.architecture = str(kv.get("general.architecture", ""))

        for sf in rep.slack_findings:
            if sf.region == "eof_overlay":
                res.overlay_bytes = sf.byte_length
                res.overlay_magic = list(sf.magic_hits)
                res.overlay_entropy = sf.entropy
            else:
                res.slack_nonzero_bytes += sf.nonzero_bytes

        if inspect_dead_blocks or rep.data_section_offset is None:
            res.bytes_inspected = rep.file_size or 0
        else:
            res.bytes_inspected = min(
                rep.file_size or 0,
                rep.data_section_offset + res.overlay_bytes,
            )

        _local_coverage(res, rep, inspect_dead_blocks)

        if rep.dead_block_report is not None:
            res.zero_scale_data_blocks = rep.dead_block_report.zero_scale_data_blocks
            res.zero_scale_uncompared_blocks = rep.dead_block_report.uncompared_zero_scale_blocks
            res.partly_unused_data_blocks = rep.dead_block_report.partly_unused_data_blocks
            res.dead_block_payloads = rep.dead_block_report.nonzero_payload_in_dead_blocks
            res.zero_scale_content = list(rep.dead_block_report.content_evidence)
            res.zero_scale_tensors = list(rep.dead_block_report.suspicious_tensors[:MAX_ZERO_SCALE_TENSORS_REPORTED])
            res.neg_zero_scales = rep.dead_block_report.neg_zero_scale_blocks

        audit_templates(res, gguf_template_texts(kv))
    except Exception as exc:
        res.error = str(exc)
    res.verdict = compute_verdict(res)
    return res