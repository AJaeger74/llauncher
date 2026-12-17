"""GGUF Radar – checks LLM model files for hidden malware and poisoned chat
templates without executing them.

Vendored from: gguf-radar v0.2.0 d304306 (MIT, © 2026 @Root0ne)
Upstream repository: https://github.com/Root0ne/gguf-radar
Upstream version: 0.2.0 (commit d3043062b1385ec7bc8ea78a8de8a4d23416a931)

Vendoring notes (llauncher):
- Included: parser.py (GGUF parsing + anomaly detection), template_ast.py
  (chat-template forensics), known_templates.py (hash-matched community
  templates), safe_text.py, cdr.py (lossless CDR rebuild), unused_tokens.py
  (UNUSED-token extraction + tokenizer conflict check), extract_template.py
  (template dump as plain text), rules/gguf_supply_chain_threats.yar
  (reference only, not loaded by code).
- Ported: the verdict logic that upstream keeps in hf_scanner.py
  (FileScanResult, compute_verdict, scan_local_gguf, gguf_template_texts,
  audit_templates) lives in verdict.py, plus an optional progress_cb on the
  parser for GUI progress bars.
- Adapted: extract_template.py carries compact Hugging Face helpers
  (parse_hf_target, list_repo_files, read_remote_gguf_header) that upstream
  keeps in hf_scanner.py, so extract() also works for HF targets.
- Not included: cli.py / __main__.py (CLI), hf_scanner.py (remote Hugging
  Face scan), compare_template.py (depends on hf_scanner.py).
"""

from .cdr import CDRSanitizationResult, sanitize_gguf_file
from .extract_template import ExtractedTemplates, extract, write_templates
from .parser import GGUFForensicReport, parse_gguf_file, parse_gguf_partial_bytes
from .template_ast import TemplateFinding, TemplateForensicReport, analyze_chat_template
from .verdict import (
    INCOMPLETE,
    FileScanResult,
    audit_templates,
    compute_verdict,
    gguf_template_texts,
    scan_local_gguf,
)

__version__ = "0.2.0"  # upstream version (commit d304306)

__all__ = [
    "__version__",
    "CDRSanitizationResult",
    "ExtractedTemplates",
    "FileScanResult",
    "GGUFForensicReport",
    "INCOMPLETE",
    "TemplateFinding",
    "TemplateForensicReport",
    "analyze_chat_template",
    "audit_templates",
    "compute_verdict",
    "extract",
    "gguf_template_texts",
    "parse_gguf_file",
    "parse_gguf_partial_bytes",
    "sanitize_gguf_file",
    "scan_local_gguf",
    "write_templates",
]