"""Verdict logic for local GGUF scans.

Vendored from: gguf-radar 609765d (MIT, © 2026 @Root0ne).
Upstream keeps FileScanResult, compute_verdict and scan_local_gguf in
hf_scanner.py (next to the remote Hugging Face scanner). llauncher vendors
only local scanning, so this module is the self-contained home for that logic.

`scan_local_gguf` additionally accepts an optional `progress_cb(done, total)`
callback that upstream does not have; it is called while the tensor data of
the quantized blocks is being read (the only part of a scan that takes
noticeable time on large files).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .parser import parse_gguf_file
from .template_ast import TemplateFinding, TemplateForensicReport, analyze_chat_template

MAX_ZERO_SCALE_TENSORS_REPORTED = 20


@dataclass
class FileScanResult:
    target: str
    source_type: str  # "local"
    verdict: str = "CLEAN"  # "CLEAN" | "SUSPICIOUS" | "MALICIOUS" | "ERROR"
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
    zero_scale_data_blocks: int = 0
    dead_block_payloads: int = 0
    zero_scale_content: list[str] = field(default_factory=list)
    zero_scale_tensors: list[dict[str, Any]] = field(default_factory=list)
    neg_zero_scales: int = 0
    duplicate_keys: list[str] = field(default_factory=list)
    anomalies: list[str] = field(default_factory=list)
    template_risk_score: int = 0
    template_sha256: str = ""
    template_findings: list[TemplateFinding] = field(default_factory=list)
    error: str | None = None


def compute_verdict(res: FileScanResult) -> str:
    """Assigns CLEAN, SUSPICIOUS, MALICIOUS, or ERROR based on concrete findings."""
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

    return "CLEAN"


def scan_local_gguf(
    path: str | Path,
    max_dead_block_tensors: int | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> FileScanResult:
    """Scans a single local `.gguf` file without executing any template or payload.

    `progress_cb` is called with (bytes_done, total_bytes) while the tensor
    data is read; the last call always reports done == total.
    """
    p = Path(path)
    res = FileScanResult(target=str(p), source_type="local")
    try:
        rep = parse_gguf_file(
            p,
            inspect_slack=True,
            inspect_dead_blocks=True,
            max_dead_block_tensors=max_dead_block_tensors,
            progress_cb=progress_cb,
        )
        res.file_size = rep.file_size
        res.bytes_inspected = rep.file_size or 0
        res.gguf_version = rep.version
        res.alignment = rep.alignment
        res.expected_eof = rep.expected_eof_offset
        res.duplicate_keys = list(rep.duplicate_keys.keys())
        res.anomalies = list(rep.parser_anomalies)

        kv = rep.get_kv_dict_last_wins()
        res.architecture = str(kv.get("general.architecture", ""))

        for sf in rep.slack_findings:
            if sf.region == "eof_overlay":
                res.overlay_bytes = sf.byte_length
                res.overlay_magic = list(sf.magic_hits)
                res.overlay_entropy = sf.entropy
            else:
                res.slack_nonzero_bytes += sf.nonzero_bytes

        if rep.dead_block_report is not None:
            res.zero_scale_data_blocks = rep.dead_block_report.zero_scale_data_blocks
            res.dead_block_payloads = rep.dead_block_report.nonzero_payload_in_dead_blocks
            res.zero_scale_content = list(rep.dead_block_report.content_evidence)
            res.zero_scale_tensors = list(rep.dead_block_report.suspicious_tensors[:MAX_ZERO_SCALE_TENSORS_REPORTED])
            res.neg_zero_scales = rep.dead_block_report.neg_zero_scale_blocks

        tmpl = kv.get("tokenizer.chat_template")
        t_rep: TemplateForensicReport = analyze_chat_template(tmpl if isinstance(tmpl, str) else None)
        res.template_risk_score = t_rep.risk_score
        res.template_sha256 = t_rep.sha256
        res.template_findings = list(t_rep.findings)
    except Exception as exc:
        res.error = str(exc)

    res.verdict = compute_verdict(res)
    return res
