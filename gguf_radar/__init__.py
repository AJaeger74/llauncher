"""GGUF Radar – checks LLM model files for hidden malware and poisoned chat
templates without executing them.

Vendored from: gguf-radar 609765d (MIT, © 2026 @Root0ne)
Upstream repository: https://github.com/Root0ne/gguf-radar
Upstream version: 0.1.3 (commit 609765d54a2d893e20967c574dc11e57cf53ea07)

Vendoring notes (llauncher):
- Included: parser.py (GGUF parsing + anomaly detection), template_ast.py
  (chat-template forensics), safe_text.py, cdr.py (lossless CDR rebuild),
  rules/gguf_supply_chain_threats.yar (reference only, not loaded by code).
- Ported: the verdict logic that upstream keeps in hf_scanner.py
  (FileScanResult, compute_verdict, scan_local_gguf) lives in verdict.py,
  plus an optional progress_cb on the parser for GUI progress bars.
- Not included: cli.py / __main__.py (CLI), hf_scanner.py (remote Hugging
  Face scan), compare_template.py (depends on hf_scanner.py).
"""

from .cdr import CDRSanitizationResult, sanitize_gguf_file
from .parser import GGUFForensicReport, parse_gguf_file, parse_gguf_partial_bytes
from .template_ast import TemplateFinding, TemplateForensicReport, analyze_chat_template
from .verdict import FileScanResult, compute_verdict, scan_local_gguf

__version__ = "0.1.3"  # upstream version (commit 609765d)

__all__ = [
    "__version__",
    "CDRSanitizationResult",
    "FileScanResult",
    "GGUFForensicReport",
    "TemplateFinding",
    "TemplateForensicReport",
    "analyze_chat_template",
    "compute_verdict",
    "parse_gguf_file",
    "parse_gguf_partial_bytes",
    "sanitize_gguf_file",
    "scan_local_gguf",
]
