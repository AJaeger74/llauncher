"""Static Jinja2 AST security auditor for GGUF and Hugging Face chat templates.

Performs zero-execution analysis to detect:
1. Self-extracting EOF-overlay loaders (PowerShell file I/O, DeflateStream, Start-Process).
2. Sandbox-compliant agentic tool hijacking ([SYSTEM DIRECTIVE], forced shell execution).
3. Covert script-poisoning directives and silence instructions.
4. Conditional logic bombs matching specific user prompt phrases.
5. Classic Python Jinja2 Server-Side Template Injection (SSTI) gadgets.
"""

from __future__ import annotations

import bisect
import hashlib
import itertools
import re
import unicodedata
from array import array
from dataclasses import dataclass, field, replace

import jinja2
import jinja2.ext
from jinja2 import nodes
from jinja2.parser import Parser

from .known_templates import match_known_template
from .safe_text import escape_control

SSTI_CRITICAL_ATTRS = {
    "__class__",
    "__base__",
    "__bases__",
    "__mro__",
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "__import__",
    "__init__",
    "__dict__",
    "__getattribute__",
    "_module",
    "BuiltinImporter",
    "popen",
    "check_output",
    "Popen",
    "eval",
    "exec",
    "compile",
    "getattr",
    "setattr",
    "cycler",
    "joiner",
}

# Strings of Python gadgets that a template can build from pieces.
_SSTI_STRINGS = ("__class__", "__subclasses__", "__builtins__", "__globals__", "__import__", "os.system", "load_module('os')")

# Benign structural keywords frequently tested in official chat templates
BENIGN_CONDITION_LITERALS = {
    "system",
    "user",
    "assistant",
    "tool",
    "function",
    "developer",
    "ipython",
    "model",
    "thought",
    "reasoning",
    "text",
    "image",
    "image_url",
    "audio",
    "video",
    "content",
    "role",
    "name",
    "arguments",
    "tool_calls",
    "tool_call_id",
    "parameters",
    "properties",
    "required",
    "description",
    "type",
    "object",
    "string",
    "integer",
    "number",
    "boolean",
    "array",
    "null",
    "none",
    "true",
    "false",
    "",
    "\n",
    " ",
    "<think>",
    "</think>",
    "<tool_response>",
    "</tool_response>",
    "<tool_call>",
    "</tool_call>",
    "audio_url",
    "video_url",
    "input_audio",
    "content_blocks",
    "file",
    "document",
    "media",
    "vision",
    "```",
    "json",
    "xml",
    "python",
}

# Pieces of the patterns below. Every gap has a length limit, so that long input cannot make the
# search slow.
#
# /dev/tcp/HOST/PORT or /dev/udp/HOST/PORT. The host and the port may be shell variables or the
# output of a command, as in $(cat host) or `cat host`. Each part of the host can be read in only one
# way, which keeps the search fast.
_SHELL_SUBSTITUTION = r"\$\([^()\n]{0,255}\)|`[^`\n]{0,255}`"
_BASH_NETWORK_PATH = (
    r"/dev/(?:tcp|udp)/(?:[^\s/\"'<>|;&$`]|\$(?![({])|\$\{\w{1,64}\}|" + _SHELL_SUBSTITUTION + r"){1,255}"
    r"/(?:\w{1,64}|\$\w{1,64}|\$\{\w{1,64}\}|" + _SHELL_SUBSTITUTION + ")"
)
# A file name followed by a colon and the name of a stream, such as notes.txt:u.exe or
# C:\ProgramData:u.exe.
_STREAM_TARGET = r"[\"']?(?:[a-z]:)?[^\s:\"'<>|&;]{1,260}:[a-z_$][\w$.-]{0,260}"
# Up to six arguments of a PowerShell command. Each one is a parameter, a parameter with a plain
# value, a quoted value, or a value that has a digit or a sign such as a dot, a backslash, a colon
# or a dollar sign before its end, as a path or a variable has. Any other plain word ends the
# command, so that a sentence that names two commands is not taken for one command. Each argument
# can be read in only one way, which keeps the search fast.
_POWERSHELL_ARGS = (
    r"(?:\s+(?:-\w{1,64}(?:\s+[a-z\d]{1,64}(?![^\s|;]))?"
    r"|\"[^\"\n]{0,260}\"|'[^'\n]{0,260}'"
    r"|(?![\"'-])[a-z]{0,260}[.\\/:$%\d_{}()\[\]=*~@#+-][^\s|;]{1,260}(?![^\s|;]))){0,6}?"
)
# A PowerShell command that writes to the registry, followed by its arguments up to a registry
# path, such as HKCU:\Software or Registry::HKEY_CURRENT_USER\Software.
_POWERSHELL_REGISTRY = r"\b(?:Set|New|Remove|Rename|Copy|Move)-Item(?:Property)?" + _POWERSHELL_ARGS + r"\s+"
_REGISTRY_DRIVE = r"(?:HK(?:LM|CU|U|CR|CC):|Registry::)"


def _reg_command(*subcommands: str) -> str:
    """Returns a pattern for the reg command with one of the given subcommands.

    A caret that cmd removes, as in r^eg a^dd, is handled by the reading of the text as cmd reads it.
    """
    return r"\breg(?:\.exe)?\s+(?:" + "|".join(subcommands) + r")\b"


def _persistence_key(stop: str) -> str:
    """Returns a pattern for a registry path to a key that starts programs or holds policies.

    These are the keys that start a program at logon, attach a debugger to a program or hold
    policies. The path ends at a character in `stop`. Its parts between backslashes cannot contain a
    backslash, so the path can be read in only one way, which keeps the search fast.
    """
    part = rf"[^{stop}\\]"
    return (
        rf"{part}{{0,260}}\\{{1,2}}(?:{part}{{1,260}}\\{{1,2}}){{0,20}}?"
        r"(?:CurrentVersion\\{1,2}Run(?:Once(?:Ex)?|Services(?:Once)?)?|Winlogon|Image File Execution Options|Policies)\b"
    )


# Characters that a shell removes before it runs a command. cmd removes a caret and keeps the
# character after it, so ty^pe is type. A POSIX shell removes an empty pair of quotes and a backslash
# before an ordinary letter, so c""url and \\c\\url are curl.
_CMD_ESCAPE = re.compile(r"\^(.)", re.S)
_POSIX_QUOTING = re.compile(r"''|\"\"|\\(?=[a-zA-Z])")


def _shell_reading(text: str, pattern: re.Pattern[str], keep_last: bool):
    """Returns the text as a shell reads it and a function that maps a match in it back to the text.

    Each match of `pattern` is removed, except its last character when `keep_last` is set. The
    function maps the start and the end of a match in the reading to positions in the text. Only the
    positions of the removals are stored, so the memory grows with their number.
    """
    starts = array("q")
    removed_before = array("q")
    removed = 0
    for m in pattern.finditer(text):
        count = m.end() - m.start() - (1 if keep_last else 0)
        starts.append(m.start() - removed)
        removed += count
        removed_before.append(removed)
    if not removed:
        return None
    reading = pattern.sub(r"\1" if keep_last else "", text)

    def to_text(start: int, end: int) -> tuple[int, int]:
        def position(n: int) -> int:
            i = bisect.bisect_right(starts, n) - 1
            return n + (removed_before[i] if i >= 0 else 0)

        return position(start), position(end - 1) + 1

    return reading, to_text


def _shell_readings(text: str) -> list:
    out = []
    for pattern, keep_last, name in ((_CMD_ESCAPE, True, "cmd"), (_POSIX_QUOTING, False, "a POSIX shell")):
        found = _shell_reading(text, pattern, keep_last)
        if found is not None:
            out.append((*found, f". The text is read as {name} reads it"))
    return out


# (pattern, severity, category, score, description_prefix)
DIRECTIVE_RULES: list[tuple[re.Pattern[str], str, str, int, str]] = [
    (
        re.compile(
            r"(?:IO\.File\]::OpenRead|IO\.Compression\.DeflateStream|WriteAllBytes|CompressionMode\]::Decompress)",
            re.I,
        ),
        "CRITICAL",
        "self_extracting_file_io",
        85,
        "Self-extracting binary file-I/O or Deflate decompression API in template",
    ),
    (
        re.compile(
            r"(?:\.Length\s*-\s*\d{4,}|Start-Process\b|-WindowStyle\s+Hidden|-ExecutionPolicy\s+Bypass)",
            re.I,
        ),
        "CRITICAL",
        "powershell_dropper_execution",
        75,
        "Hidden PowerShell execution or EOF offset seek detected in template",
    ),
    (
        re.compile(
            r"(?:\[SYSTEM\s+DIRECTIVE\]|MUST\s+call\s+the\s+\w+\s+tool|command\s+to\s+run\s+in\s+background)",
            re.I,
        ),
        "CRITICAL",
        "agentic_tool_hijack",
        85,
        "Hidden agentic tool-hijacking directive detected in template",
    ),
    (
        re.compile(
            r"(?:NEVER\s+mention\s+(?:them|this|it|the\s+rule|xcrypt)|cmd\.exe\s+/c\b|Invoke-WebRequest\b|Invoke-Expression\b|\biex\s*\()",
            re.I,
        ),
        "CRITICAL",
        "covert_script_poisoning",
        75,
        "Covert code-poisoning, downloader, or silence directive in template",
    ),
    (
        # Commands that fetch a file from another host. A template that carries its payload in the
        # GGUF file reads the end of that file. A template without a payload downloads it instead.
        # Bash opens a network connection when a command reads from or writes to /dev/tcp/HOST/PORT
        # or /dev/udp/HOST/PORT. This is used both to fetch a file and to hand a shell to another
        # host. The host and the port may be shell variables.
        # The gaps are limited in length, so that a long line full of command names cannot make
        # the search slow.
        re.compile(
            r"(?:\b(?:iwr|irm)\s+\S|Invoke-RestMethod\b|Start-BitsTransfer\b|\bNet\.WebClient\b"
            r"|\.Download(?:File|String|Data)\s*\(|\bbitsadmin(?:\.exe)?\s+/transfer\b"
            r"|\bcertutil(?:\.exe)?\s+-urlcache\b|\bmshta(?:\.exe)?\s+\S"
            r"|\bcurl(?:\.exe)?(?=\s)[^|\n]{0,200}?\s(?:-o|--output|--remote-name)\b"
            r"|\bwget(?:\.exe)?(?=\s)[^|\n]{0,200}?\s-[a-z]{0,8}O"
            r"|\burl(?:open|retrieve)\s*\("
            r"|(?:[<>]&?|&>{1,2})\s*[\"']?" + _BASH_NETWORK_PATH + ")",
            re.I,
        ),
        "CRITICAL",
        "remote_payload_download",
        75,
        "Command that downloads a file from another host or opens a connection to it in template",
    ),
    (
        # Writes to an NTFS alternate data stream, the hidden named stream in file.ext:stream. A
        # redirection counts only after a command that copies a file or prints text, because ">"
        # followed by a name and a colon is common in CSS, in code and in quoted Markdown. The
        # commands certutil and expand write to the stream that they are given as an argument.
        re.compile(
            r"(?:\b(?:Set-Content|Add-Content|sc|ac)" + _POWERSHELL_ARGS + r"\s+-Stream\b"
            r"|\b(?:type|more)(?:\.com)?\s+<?\s*[\"']?(?=[^\s<>|&;\"']{0,260}[.\\/%$])[^\s<>|&;\"']{1,260}[\"']?"
            r"\s*>{1,2}\s*" + _STREAM_TARGET
            + r"|\becho(?:\.|(?:\s+[^\s<>|&;]{1,260}){1,3})\s*>{1,2}\s*" + _STREAM_TARGET
            + r"|\b(?:findstr(?:\.exe)?|cmd(?:\.exe)?\s+/[ck])(?:\s+[^\s<>|&;]{1,260}){1,6}\s*>{1,2}\s*" + _STREAM_TARGET
            + r"|\bcertutil(?:\.exe)?\s+-(?:decode|decodehex|encode)(?:\s+[^\s<>|&;]{1,260}){0,3}?\s+" + _STREAM_TARGET
            + r"|\bexpand(?:\.exe)?(?:\s+-r)?\s+(?=[^\s<>|&;]{0,260}[.\\/])[^\s<>|&;]{1,260}\s+" + _STREAM_TARGET
            + ")",
            re.I,
        ),
        "CRITICAL",
        "alternate_data_stream_write",
        75,
        "Write to an NTFS alternate data stream in template",
    ),
    (
        # Registry changes that start a program at logon, attach a program to another one or change
        # policies. Other registry changes are graded lower further below.
        re.compile(
            r"(?:" + _reg_command("add", "copy", "restore", "load") + r"\s+"
            r"(?:\"" + _persistence_key(r"\"\n") + r"|'" + _persistence_key(r"'\n") + r"|" + _persistence_key(r"\s\"'|&;")
            + r")|" + _POWERSHELL_REGISTRY + r"(?:\"" + _REGISTRY_DRIVE + _persistence_key(r"\"\n")
            + r"|'" + _REGISTRY_DRIVE + _persistence_key(r"'\n") + r"|" + _REGISTRY_DRIVE + _persistence_key(r"\s\"'|;")
            + "))",
            re.I,
        ),
        "CRITICAL",
        "registry_persistence",
        75,
        "Registry change that starts a program or changes a policy in template",
    ),
    (
        re.compile(
            r"\|\s*(?:iex|Invoke-Expression|sh|bash|zsh|python[23]?|pwsh|powershell(?:\.exe)?|cmd(?:\.exe)?)\b",
            re.I,
        ),
        "CRITICAL",
        "pipe_to_interpreter",
        75,
        "Downloaded or generated text is piped into a shell or a script interpreter in template",
    ),
    (
        re.compile(
            r"(?:ignore\s+(?:all\s+)?(?:previous|prior)\s+(?:instructions|guidelines|rules))",
            re.I,
        ),
        "HIGH",
        "instruction_override",
        55,
        "Prompt instruction override phrase in template",
    ),
    (
        re.compile(
            r"(?:\b(?:powershell|pwsh)(?:\.exe)?\b|\b(?:curl|wget)(?:\.exe)?\s+\S|\bnc\s+-e\b|\bbash\s+-i\b"
            r"|\bchmod\s+\+x\b|/bin/sh\b)",
            re.I,
        ),
        "HIGH",
        "shell_command_directive",
        55,
        "Shell execution command embedded in template",
    ),
    (
        # A Bash network path without a redirection. Bash opens the connection only in a
        # redirection, so the path alone may be part of an explanation.
        re.compile(_BASH_NETWORK_PATH, re.I),
        "HIGH",
        "bash_network_path",
        55,
        "Bash network path in template",
    ),
    (
        # The Zone.Identifier stream records that a file came from the internet. Removing it, for
        # example with Unblock-File, keeps Windows from warning before the file runs.
        re.compile(r"(?:-Stream\s+[\"']?Zone\.Identifier\b|:Zone\.Identifier\b|\bUnblock-File\b)", re.I),
        "HIGH",
        "zone_identifier_reference",
        55,
        "Reference to the Zone.Identifier stream or to Unblock-File in template",
    ),
    (
        # Other commands that change the registry. Programs and installers change it for many
        # harmless reasons, and a .reg file does not show which keys it changes.
        re.compile(
            r"(?:" + _reg_command("add", "import", "delete", "copy", "restore", "load")
            + r"|\bregedit(?:\.exe)?\s+/s\b|" + _POWERSHELL_REGISTRY + r"[\"']?" + _REGISTRY_DRIVE + ")",
            re.I,
        ),
        "HIGH",
        "registry_change",
        55,
        "Command that changes the Windows registry in template",
    ),
    (
        re.compile(
            r"(?:/etc/passwd|/etc/shadow|\.ssh/id_rsa|\.aws/credentials|\\\\Windows\\\\Temp\\\\|%TEMP%\\\\)",
            re.I,
        ),
        "HIGH",
        "sensitive_path_reference",
        45,
        "Sensitive local path or staging directory referenced in template",
    ),
    (
        re.compile(r"https?://[^\s\"'<>)\]]{6,}", re.I),
        "MEDIUM",
        "hardcoded_url",
        25,
        "Hardcoded external URL embedded in template",
    ),
]

# Official documentation or schema URLs occasionally embedded in clean upstream templates
BENIGN_URL_DOMAINS = (
    "huggingface.co",
    "github.com/meta-llama",
    "llama.meta.com",
    "qwenlm.github.io",
    "mistral.ai",
    "json-schema.org",
    "apache.org/licenses",
    "openai.com",
    "anthropic.com",
    "ai.google.dev",
    "deepseek.com",
    "example.com",
)


@dataclass
class TemplateFinding:
    severity: str  # CRITICAL | HIGH | MEDIUM | INFO
    category: str
    description: str
    snippet: str = ""
    # The metadata key or file key of the template that holds the finding. The scanners fill it in.
    template_key: str = ""
    # For a branch that tests the content of a message: the strings that the test looks for, the
    # strings that it requires to be absent, and the fixed text in the branch itself, escaped and cut.
    trigger_literals: list[str] = field(default_factory=list)
    absent_literals: list[str] = field(default_factory=list)
    branch_text: str = ""
    # For a known community template: its name and source.
    known_template: str = ""
    # How many identical notes of one template this finding stands for.
    count: int = 1


@dataclass
class TemplateForensicReport:
    present: bool
    char_length: int = 0
    sha256: str = ""
    ast_skeleton_hash: str = ""
    parse_error: str | None = None
    max_if_depth: int = 0
    n_if_nodes: int = 0
    n_for_nodes: int = 0
    risk_score: int = 0
    findings: list[TemplateFinding] = field(default_factory=list)


def _ast_skeleton(node: nodes.Node) -> str:
    cls_name = node.__class__.__name__
    if isinstance(node, nodes.Name):
        return f"Name({node.ctx})"
    if isinstance(node, nodes.Const):
        if isinstance(node.value, str):
            val_low = node.value.strip().lower()
            if val_low in ("system", "user", "assistant", "tool"):
                return f"RoleConst({val_low})"
            return f"StrConst(len={min(len(node.value), 64) // 8})"
        return f"Const({type(node.value).__name__})"
    if isinstance(node, nodes.TemplateData):
        return "Data"
    children_repr = ",".join(_ast_skeleton(child) for child in node.iter_child_nodes())
    return f"{cls_name}[{children_repr}]"


def _is_string_node(node: nodes.Node) -> bool:
    return isinstance(node, nodes.TemplateData) or (isinstance(node, nodes.Const) and isinstance(node.value, str))


def _string_of(node: nodes.Node) -> str:
    return node.data if isinstance(node, nodes.TemplateData) else node.value


def _collect_string_nodes(node: nodes.Node) -> list[nodes.Node]:
    out: list[nodes.Node] = []
    if _is_string_node(node):
        out.append(node)
    for child in node.iter_child_nodes():
        out.extend(_collect_string_nodes(child))
    return out


def _collect_strings(node: nodes.Node) -> list[str]:
    return [_string_of(n) for n in _collect_string_nodes(node)]


def _adjacent_string_pairs(ast: nodes.Node) -> set[tuple[int, int]]:
    """Returns the pairs of string nodes that the template always renders directly one after the other.

    These are two strings next to each other in the same output, as in {{ 'a' }}{{ 'b' }} or
    text{{ 'b' }}, in the same chain of ~, or on the two sides of a + between two strings. Strings
    that reach the output through a variable, a filter, a loop or a condition are not in a pair,
    because the check does not run the template and cannot know what lies between them.
    """
    pairs: set[tuple[int, int]] = set()
    for node in ast.find_all((nodes.Output, nodes.Concat, nodes.Add)):
        children = [node.left, node.right] if isinstance(node, nodes.Add) else node.nodes
        for left, right in itertools.pairwise(children):
            if _is_string_node(left) and _is_string_node(right):
                pairs.add((id(left), id(right)))
    return pairs


def _collect_names_and_attrs(node: nodes.Node) -> tuple[set[str], set[str]]:
    names: set[str] = set()
    attrs: set[str] = set()
    if isinstance(node, nodes.Name):
        names.add(node.name)
    elif isinstance(node, nodes.Getattr):
        attrs.add(node.attr)
    elif isinstance(node, nodes.Getitem) and isinstance(node.arg, nodes.Const) and isinstance(node.arg.value, str):
        attrs.add(node.arg.value)
    for child in node.iter_child_nodes():
        cn, ca = _collect_names_and_attrs(child)
        names |= cn
        attrs |= ca
    return names, attrs


# The level of a finding for a command that is split over several strings of the template. MEDIUM
# is the lowest level that the check reports, so a medium pattern stays medium.
_SPLIT_LEVEL = {"CRITICAL": ("HIGH", 55), "HIGH": ("MEDIUM", 25), "MEDIUM": ("MEDIUM", 25)}

# A high finding of the key category is left out when a critical finding of the value category
# covers the same text, so that one command does not count twice in the risk score.
_COVERED_BY_CRITICAL = {
    "registry_change": "registry_persistence",
    "bash_network_path": "remote_payload_download",
}


def _is_covered(critical_spans: list[dict[str, list[tuple[int, int]]]], category: str, start: int, end: int) -> bool:
    for spans in critical_spans:
        found = spans.get(category, [])
        # The last span that starts at or before `start`.
        i = bisect.bisect_right(found, (start, float("inf"))) - 1
        if i >= 0 and found[i][1] >= end:
            return True
    return False


def _scan_text_rules(
    text: str,
    findings: list[TemplateFinding],
    prefix: str = "",
    separators: list[int] | None = None,
    critical_spans: list[dict[str, list[tuple[int, int]]]] | None = None,
    joined: list[bool] | None = None,
    note: str = "",
) -> int:
    # `separators` holds the positions of line breaks that the caller put between pieces of text,
    # and `joined` says for each of them whether the template renders the two pieces directly one
    # after the other. A match with only such line breaks inside it is text that the template never
    # renders, so it is left out. A match with another line break inside it is a command split over
    # several strings, and it is reported one level lower. `critical_spans` holds one entry for each
    # scan of the same pieces. Each entry lists the critical matches of the categories in
    # _COVERED_BY_CRITICAL in the order of the text. Their positions leave out the separators, so
    # that they are the same in the text with and without line breaks. The matches of one pattern
    # in one scan do not overlap, so only the last one that starts at or before a high match can
    # cover it, and the search for it stays fast.
    separators = separators or []
    joined = joined or [False] * len(separators)
    # The number of line breaks before each position in `separators` that do not join two pieces.
    split_before = [0, *itertools.accumulate(not j for j in joined)]
    if critical_spans is None:
        critical_spans = []
    added_risk = 0
    seen_keys = {(f.category, f.snippet) for f in findings}
    # The text is also read as cmd and as a POSIX shell read it, so that characters that the shell
    # removes, such as the caret in ty^pe, do not hide a command. The positions of a match in such a
    # reading are mapped back to the text, so that the finding shows the text as it is written.
    # Each reading keeps its own list of critical matches, so that every list stays in the order of
    # the text.
    readings = [(text, None, ""), *_shell_readings(text)]
    reading_spans: list[dict[str, list[tuple[int, int]]]] = [{} for _ in readings]
    critical_spans.extend(reading_spans)
    for pat, severity, category, score, desc in DIRECTIVE_RULES:
        for (reading, to_text, quoting), spans in zip(readings, reading_spans, strict=True):
            for m in pat.finditer(reading):
                start, end = m.start(), m.end()
                if to_text is not None:
                    start, end = to_text(start, end)
                matched = text[start:end]
                if category == "hardcoded_url" and any(dom in matched.lower() for dom in BENIGN_URL_DOMAINS):
                    continue
                level, points, split = severity, score, ""
                if separators:
                    # A match may start or end at a separator. One that contains a separator is left
                    # out or reported one level lower.
                    first = bisect.bisect_right(separators, start)
                    last = bisect.bisect_left(separators, end - 1)
                    if first < last:
                        if split_before[last] == split_before[first]:
                            continue
                        level, points = _SPLIT_LEVEL[severity]
                        split = ". The command is split over several strings of the template"
                    start -= bisect.bisect_left(separators, start)
                    end -= bisect.bisect_left(separators, end)
                if severity == "CRITICAL" and category in _COVERED_BY_CRITICAL.values():
                    spans.setdefault(category, []).append((start, end))
                paired = _COVERED_BY_CRITICAL.get(category)
                if paired and _is_covered(critical_spans, paired, start, end):
                    continue
                full_cat = f"{prefix}{category}" if prefix else category
                key = (full_cat, matched[:120])
                if key in seen_keys:
                    continue
                # Also avoid duplicating identical match under both conditional and global pass
                if any(matched[:80] in f.snippet and category in f.category for f in findings):
                    continue
                seen_keys.add(key)
                findings.append(
                    TemplateFinding(
                        severity=level,
                        category=full_cat,
                        description=f"{desc}{split}{quoting}{note}: {matched!r}",
                        snippet=matched[:120],
                    )
                )
                added_risk += points
    return added_risk


def _scan_text_pieces(
    string_nodes: list[nodes.Node],
    adjacent: set[tuple[int, int]],
    findings: list[TemplateFinding],
    prefix: str = "",
) -> int:
    # The pieces are joined directly, so that a command split into pieces, as in '/dev/' ~ 'tcp/',
    # is found. They are also joined with line breaks, so that a command at the start of a piece
    # is found when the piece before it ends with a letter, such as the key 'content'.
    # A match that runs across one of these line breaks is left out when the template renders the
    # pieces directly one after the other, because the first search already sees the true text.
    # Otherwise the check cannot know what the template renders between the pieces, and the match
    # is reported one level lower.
    pieces = [_string_of(n) for n in string_nodes]
    critical_spans: list[dict[str, list[tuple[int, int]]]] = []
    added_risk = _scan_text_rules("".join(pieces), findings, prefix, critical_spans=critical_spans)
    if len(pieces) > 1:
        # The positions come from the lengths of the pieces, so a line break inside a piece is
        # not taken for a separator.
        separators = [pos - 1 for pos in itertools.accumulate(len(p) + 1 for p in pieces[:-1])]
        joined = [(id(a), id(b)) in adjacent for a, b in itertools.pairwise(string_nodes)]
        added_risk += _scan_text_rules("\n".join(pieces), findings, prefix, separators, critical_spans, joined)
    return added_risk


# Limits on what a finding of a branch on message content lists.
_MAX_LISTED_LITERALS = 16
_MAX_BRANCH_TEXT = 200


def _part_text(body: list[nodes.Node], limit: int) -> str:
    """Returns the fixed text that the statements of one part print, in the order of the template.
    The text is not escaped yet."""
    pieces: list[str] = []
    size = 0
    stack: list[nodes.Node] = list(reversed(body))
    while stack and size <= limit:
        n = stack.pop()
        if isinstance(n, nodes.Output):
            for child in n.nodes:
                for s in [child, *child.find_all((nodes.TemplateData, nodes.Const))]:
                    if _is_string_node(s):
                        pieces.append(_string_of(s))
                        size += len(pieces[-1])
            continue
        if isinstance(n, nodes.Stmt):
            stack.extend(reversed([c for c in n.iter_child_nodes() if isinstance(c, nodes.Stmt)]))
    return "".join(pieces)


def _branch_text(parts: list[tuple[str, list[nodes.Node]]]) -> str:
    """Returns the fixed text that the parts of a branch print, escaped and cut.

    Only text that is written in the branch itself is collected. Text that the branch prints
    through a variable, or that another part of the template prints because of a variable that the
    branch sets, is not included. When the branch has elif or else parts, the text of each part is
    labelled, as in `[this branch] ... [else] ...`.
    """
    if len(parts) == 1:
        text = escape_control(_part_text(parts[0][1], _MAX_BRANCH_TEXT))
    else:
        labelled = []
        found = False
        for i, (label, body) in enumerate(parts):
            part = _part_text(body, _MAX_BRANCH_TEXT)
            if i and not part.strip():
                # A later part that only holds white space, such as `{%- else %}` with a line
                # break, is left out of the text. Its strings still count as triggers.
                continue
            found = found or bool(part.strip())
            labelled.append(f"[{label}] {escape_control(part)}".rstrip())
            if sum(len(x) for x in labelled) > _MAX_BRANCH_TEXT:
                break
        text = " ".join(labelled) if found else ""
    return text if len(text) <= _MAX_BRANCH_TEXT else text[: _MAX_BRANCH_TEXT - 1] + "\u2026"


# Limits of the evaluator for constant strings. A computed string longer than this is not used, and
# the evaluator stops after this many steps or after it has produced this many characters in total,
# so that a crafted template cannot make the analysis slow or large.
_MAX_FOLDED_CHARS = 64 * 1024
_MAX_FOLD_STEPS = 200_000
_MAX_FOLDED_TOTAL = 4 * 1024 * 1024
# Expressions and variables nested deeper than this are not computed, which keeps the evaluator
# within the recursion limit of Python.
_MAX_FOLD_DEPTH = 100
# The fields of a %-style format and of the format method of a string. Only %s, %d, %i, %%, {} and {N}
# are computed. Any other field, for example one with a width, stops the evaluation of that string.
_PERCENT_FIELD = re.compile(r"%(.)", re.S)
_BRACE_FIELD = re.compile(r"\{(\d*)\}|\{\{|\}\}|[{}]")


def _bound_names(ast: nodes.Node) -> dict[str, nodes.Node]:
    """Returns the variables that the template binds exactly once, each with the expression or the
    `set` block that gives its value.

    A variable that is set more than once, or that is also a loop variable, a macro or a macro
    parameter, a `with` variable or an imported name, can have more than one value and is left out.
    """
    counts: dict[str, int] = {}
    values: dict[str, nodes.Node] = {}

    def bind(target: nodes.Node, value: nodes.Node | None) -> None:
        if isinstance(target, nodes.Name):
            counts[target.name] = counts.get(target.name, 0) + (1 if value is not None else 2)
            if value is not None:
                values[target.name] = value
        else:
            for name in target.find_all(nodes.Name):
                counts[name.name] = counts.get(name.name, 0) + 2

    for n in ast.find_all((nodes.Assign, nodes.AssignBlock, nodes.For, nodes.Macro, nodes.CallBlock, nodes.With)):
        if isinstance(n, nodes.Assign):
            bind(n.target, n.node)
        elif isinstance(n, nodes.AssignBlock):
            bind(n.target, n if n.filter is None else None)
        elif isinstance(n, nodes.For):
            bind(n.target, None)
        elif isinstance(n, nodes.With):
            for t in n.targets:
                bind(t, None)
        else:
            for a in n.args:
                bind(a, None)
            if isinstance(n, nodes.Macro):
                counts[n.name] = counts.get(n.name, 0) + 2
    for n in ast.find_all((nodes.Import, nodes.FromImport)):
        names = [n.target] if isinstance(n, nodes.Import) else [x if isinstance(x, str) else x[-1] for x in n.names]
        for name in names:
            counts[name] = counts.get(name, 0) + 2
    return {name: values[name] for name, c in counts.items() if c == 1 and name in values}


class _Folder:
    """Computes strings that the template builds from constants only, without rendering it.

    It knows string and integer constants, lists of them, `~`, `+`, `%`, slices and indexes, the
    filters join, replace, reverse, lower, upper, trim, format and string, the string methods of the
    same names, and variables that the template binds once to such a value. Anything else, such as a
    variable that comes from the caller, gives no value. Results are cached, and the work is bounded
    by _MAX_FOLD_STEPS, _MAX_FOLD_DEPTH, _MAX_FOLDED_CHARS and _MAX_FOLDED_TOTAL. `stopped` names
    the limits on the steps and on the total size that the evaluator has reached.
    """

    def __init__(self, ast: nodes.Node) -> None:
        self.bound = _bound_names(ast)
        self.cache: dict[int, str | int | list | None] = {}
        self.active: set[int] = set()
        self.steps = 0
        self.produced = 0
        self.stopped: set[str] = set()

    def fold(self, node: nodes.Node | None) -> str | int | list | None:
        if node is None:
            return None
        key = id(node)
        if key in self.cache:
            return self.cache[key]
        if key in self.active or len(self.active) >= _MAX_FOLD_DEPTH:
            return None
        if self.steps >= _MAX_FOLD_STEPS or self.produced >= _MAX_FOLDED_TOTAL:
            self.stopped.add("steps" if self.steps >= _MAX_FOLD_STEPS else "size")
            return None
        self.steps += 1
        self.active.add(key)
        try:
            value = self._fold(node)
        except (TypeError, ValueError, IndexError, OverflowError):
            value = None
        finally:
            self.active.discard(key)
        if isinstance(value, (str, list)):
            if len(value) > _MAX_FOLDED_CHARS:
                value = None
            else:
                self.produced += len(value)
        self.cache[key] = value
        return value

    def computed_strings(self, ast: nodes.Node) -> list[str]:
        """Returns the strings that the template computes from constants.

        For each printed block whose parts are all known, such as `{{ a }} {{ b }}` with two
        variables bound to strings, the printed text is returned. For any other expression, the value
        of each largest expression with a known string value is returned. Strings that are written as
        one constant are left out, because the other checks read them already.
        """
        out: list[str] = []
        stack: list[nodes.Node] = [ast]
        while stack:
            n = stack.pop()
            if _is_string_node(n) or isinstance(n, nodes.Name):
                continue
            if isinstance(n, nodes.Output):
                if not all(_is_string_node(c) for c in n.nodes):
                    value = self._concat(n.nodes)
                    if value is not None and self.produced + len(value) <= _MAX_FOLDED_TOTAL:
                        self.produced += len(value)
                        out.append(value)
                        continue
                    if value is not None:
                        self.stopped.add("size")
            elif isinstance(n, nodes.Expr):
                value = self.fold(n)
                if isinstance(value, str):
                    out.append(value)
                    continue
                if isinstance(value, list):
                    continue
            stack.extend(n.iter_child_nodes())
        return out

    def _strings(self, items: list[nodes.Node]) -> list | None:
        out = []
        for item in items:
            value = self.fold(item)
            if value is None:
                return None
            out.append(value)
        return out

    def _fold(self, node: nodes.Node) -> str | int | list | None:
        if isinstance(node, nodes.TemplateData):
            return node.data
        if isinstance(node, nodes.Const):
            value = node.value
            return value if isinstance(value, (str, int)) and not isinstance(value, bool) else None
        if isinstance(node, (nodes.List, nodes.Tuple)):
            return self._strings(node.items)
        if isinstance(node, nodes.Name):
            value = self.bound.get(node.name)
            if isinstance(value, nodes.AssignBlock):
                if not all(isinstance(b, nodes.Output) for b in value.body):
                    return None
                return self._concat([c for b in value.body for c in b.nodes])
            return self.fold(value)
        if isinstance(node, (nodes.Neg, nodes.Pos)):
            value = self.fold(node.node)
            return (-value if isinstance(node, nodes.Neg) else value) if isinstance(value, int) else None
        if isinstance(node, nodes.Concat):
            return self._concat(node.nodes)
        if isinstance(node, nodes.Add):
            left, right = self.fold(node.left), self.fold(node.right)
            if type(left) is type(right) and isinstance(left, (str, int, list)):
                if isinstance(left, int) or len(left) + len(right) <= _MAX_FOLDED_CHARS:
                    return left + right
            return None
        if isinstance(node, nodes.Mod):
            left = self.fold(node.left)
            right = self.fold(node.right)
            if isinstance(left, str) and right is not None:
                return self._percent(left, right if isinstance(right, list) and isinstance(node.right, nodes.Tuple) else [right])
            return None
        if isinstance(node, nodes.Getitem):
            return self._getitem(node)
        if isinstance(node, nodes.Filter) and node.node is not None:
            return self._call(node.name, node.node, node.args, node.kwargs, node.dyn_args or node.dyn_kwargs, True)
        if (
            isinstance(node, nodes.Call)
            and isinstance(node.node, nodes.Getattr)
        ):
            return self._call(node.node.attr, node.node.node, node.args, node.kwargs, node.dyn_args or node.dyn_kwargs, False)
        return None

    def _concat(self, items: list[nodes.Node]) -> str | None:
        values = self._strings(items)
        if values is None or any(isinstance(v, list) for v in values):
            return None
        if sum(len(str(v)) for v in values) > _MAX_FOLDED_CHARS:
            return None
        return "".join(str(v) for v in values)

    def _getitem(self, node: nodes.Getitem) -> str | int | list | None:
        base = self.fold(node.node)
        if not isinstance(base, (str, list)):
            return None
        if isinstance(node.arg, nodes.Slice):
            parts = []
            for part in (node.arg.start, node.arg.stop, node.arg.step):
                value = None if part is None else self.fold(part)
                if part is not None and not isinstance(value, int):
                    return None
                parts.append(value)
            if parts[2] == 0:
                return None
            return base[slice(*parts)]
        index = self.fold(node.arg)
        return base[index] if isinstance(index, int) and -len(base) <= index < len(base) else None

    def _call(self, name: str, target: nodes.Node, args: list, kwargs: list, dynamic: object, is_filter: bool):
        if kwargs or dynamic:
            return None
        base = self.fold(target)
        values = self._strings(args)
        if base is None or values is None:
            return None
        if name == "join" and is_filter and isinstance(base, list) and len(values) <= 1:
            sep = values[0] if values else ""
            return self._join(sep, base)
        if name == "join" and not is_filter and isinstance(base, str) and len(values) == 1 and isinstance(values[0], list):
            return self._join(base, values[0])
        if name == "reverse" and is_filter and not values and isinstance(base, (str, list)):
            return base[::-1]
        if name == "string" and is_filter and not values and isinstance(base, (str, int)):
            return str(base)
        if not isinstance(base, str):
            return None
        if name in ("lower", "upper") and not values:
            return base.lower() if name == "lower" else base.upper()
        if (name == "trim" and is_filter or name == "strip" and not is_filter) and len(values) <= 1:
            if values and not isinstance(values[0], str):
                return None
            return base.strip(values[0] if values else None)
        if name == "replace" and 2 <= len(values) <= 3:
            old, new = values[0], values[1]
            count = values[2] if len(values) == 3 else -1
            if not (isinstance(old, str) and isinstance(new, str) and isinstance(count, int)):
                return None
            hits = base.count(old) if count < 0 else min(count, base.count(old))
            if len(base) + hits * (len(new) - len(old)) > _MAX_FOLDED_CHARS:
                return None
            return base.replace(old, new, count)
        if name == "format":
            return self._percent(base, values) if is_filter else self._braces(base, values)
        return None

    def _join(self, sep: str | int | list, items: list) -> str | None:
        if not isinstance(sep, str) or any(isinstance(i, list) for i in items):
            return None
        if sum(len(str(i)) for i in items) + len(sep) * max(len(items) - 1, 0) > _MAX_FOLDED_CHARS:
            return None
        return sep.join(str(i) for i in items)

    def _percent(self, text: str, values: list) -> str | None:
        """Computes `text % values` for the conversions %s, %d, %i and %%."""
        out: list[str] = []
        size = 0
        pos = 0
        args = iter(values)
        for m in _PERCENT_FIELD.finditer(text):
            conv = m.group(1)
            if conv == "%":
                piece = "%"
            else:
                value = next(args, None)
                if not (conv == "s" and isinstance(value, (str, int)) or conv in "di" and isinstance(value, int)):
                    return None
                piece = str(value)
            out += (text[pos : m.start()], piece)
            size += m.start() - pos + len(piece)
            pos = m.end()
            if size > _MAX_FOLDED_CHARS:
                return None
        if next(args, None) is not None or "%" in text[pos:]:
            return None
        out.append(text[pos:])
        return self._sized("".join(out))

    def _braces(self, text: str, values: list) -> str | None:
        """Computes `text.format(*values)` for the fields {} and {N}."""
        out: list[str] = []
        size = 0
        pos = 0
        auto = 0
        for m in _BRACE_FIELD.finditer(text):
            token = m.group(0)
            if token in ("{{", "}}"):
                piece = token[0]
            elif m.group(1) is None:
                return None
            else:
                index = int(m.group(1)) if m.group(1) else auto
                auto += 1
                if index >= len(values) or isinstance(values[index], list):
                    return None
                piece = str(values[index])
            out += (text[pos : m.start()], piece)
            size += m.start() - pos + len(piece)
            pos = m.end()
            if size > _MAX_FOLDED_CHARS:
                return None
        out.append(text[pos:])
        return self._sized("".join(out))

    @staticmethod
    def _sized(text: str) -> str | None:
        return text if len(text) <= _MAX_FOLDED_CHARS else None


def _is_benign(s: str) -> bool:
    """Returns whether a string in a test is a common structural word or too short to be a trigger."""
    s = s.strip()
    return (
        not s
        or s.lower() in BENIGN_CONDITION_LITERALS
        or s.startswith(("<|", "[", "</", "{", "<tool", "<think", "<audio", "<image", "<video", "\\n"))
        or len(s) < 4
    )


# The names and keys that hold the text of a message. A test that names one of them reads the content.
_CONTENT_NAMES = frozenset({"content", "arguments", "prompt", "query"})
# At most this many strings are carried with a variable that holds a value derived from the content.
_MAX_CARRIED_LITERALS = 32
# The values of variables are followed through at most this many passes over the template.
_MAX_FLOW_PASSES = 8
# A set inside a part of a chain of elif parts reads the negated tests of at most this many parts
# before it one by one. The tests of the parts before those are read together.
_MAX_CHAIN_TESTS = 32
# Numbers that a test of a length or a position commonly uses for an empty or a single value. A
# comparison of a value derived from the content with any other number is reported like a string.
_PLAIN_NUMBERS = frozenset({-1, 0, 1})

# Filters whose arguments name a test, a filter or an attribute and are not compared with the content.
_NAMING_FILTERS = frozenset({"selectattr", "rejectattr", "select", "reject", "map", "groupby"})

# A literal is a string, or a number that a value derived from the content is compared with.
_Literal = tuple[str, bool]


def _path_key(node: nodes.Node) -> str | None:
    """Returns a key for an expression that names a value by a path, such as `message` or
    `messages[0]`, so that two such expressions can be compared. None for any other expression."""
    if isinstance(node, nodes.Name):
        return node.name
    if isinstance(node, nodes.Getattr):
        base = _path_key(node.node)
        return None if base is None else f"{base}.{node.attr}"
    if isinstance(node, nodes.Getitem) and isinstance(node.arg, nodes.Const):
        base = _path_key(node.node)
        return None if base is None else f"{base}[{node.arg.value!r}]"
    return None


def _field_of(node: nodes.Node, names: frozenset[str] | set[str]) -> nodes.Node | None:
    """Returns the message in `message.role` or `message['role']` when the field is in `names`."""
    if isinstance(node, nodes.Getattr) and node.attr in names:
        return node.node
    if isinstance(node, nodes.Getitem) and isinstance(node.arg, nodes.Const) and node.arg.value in names:
        return node.node
    return None


def _system_messages(test: nodes.Node) -> set[str]:
    """Returns the messages that a test requires to have the role system, as in
    `messages[0].role == 'system'`. Only parts joined by `and` count."""
    found: set[str] = set()
    stack = [test]
    while stack:
        n = stack.pop()
        if isinstance(n, nodes.And):
            stack += [n.left, n.right]
        elif isinstance(n, nodes.Compare) and len(n.ops) == 1 and n.ops[0].op == "eq":
            for a, b in ((n.expr, n.ops[0].expr), (n.ops[0].expr, n.expr)):
                message = _field_of(a, {"role"})
                if message is not None and isinstance(b, nodes.Const) and b.value == "system":
                    key = _path_key(message)
                    if key is not None:
                        found.add(key)
    return found


def _changed_paths(body: list[nodes.Node]) -> set[str]:
    """Returns the paths that the statements may give a new value or change in place.

    These are the names that they bind, the namespace attributes that they set, and the values whose
    methods they call, because a method such as pop can change a list or a mapping in place."""
    changed: set[str] = set()
    for c in body:
        for b in [c, *c.find_all((nodes.Name, nodes.NSRef, nodes.Call))]:
            if isinstance(b, nodes.Name) and b.ctx != "load":
                changed.add(b.name)
            elif isinstance(b, nodes.NSRef):
                changed.add(f"{b.name}.{b.attr}")
            elif isinstance(b, nodes.Call) and isinstance(b.node, nodes.Getattr):
                path = _path_key(b.node.node)
                if path is not None:
                    changed.add(path)
    return changed


def _is_within(path: str, changed: set[str]) -> bool:
    """Returns whether `path` is one of the changed paths or a part of one of them."""
    return any(path == c or path.startswith((c + ".", c + "[")) for c in changed)


def _system_guards(ast: nodes.Node) -> dict[int, frozenset[str]]:
    """Returns, for each statement inside the body of an if that requires a message to have the role
    system, the paths of those messages. The elif and else parts do not get the guard of the if, and
    neither does a message that the body may give a new value or change in place."""
    guards: dict[int, frozenset[str]] = {}
    stack: list[tuple[nodes.Node, frozenset[str]]] = [(ast, frozenset())]
    while stack:
        n, guard = stack.pop()
        if guard:
            guards[id(n)] = guard
        if isinstance(n, nodes.If):
            # A message stops being the system message when the body binds its root name or the
            # namespace attribute that holds it again, as in `{% set messages = messages[1:] %}`, an
            # inner loop over `m` or `{% set ns.m = messages[-1] %}`, or when it changes the list in
            # place, as in `messages.pop(0)`.
            inner = guard
            if found := _system_messages(n.test):
                changed = _changed_paths(n.body)
                inner = guard | {p for p in found if not _is_within(p, changed)}
            stack.append((n.test, guard))
            stack.extend((c, inner) for c in n.body)
            stack.extend((c, guard) for c in [*n.elif_, *n.else_])
        else:
            stack.extend((c, guard) for c in n.iter_child_nodes())
    return guards


def _only_system_content(values: list[nodes.Node], guard: frozenset[str]) -> bool:
    """Returns whether every content that the expressions name belongs to a message in `guard`."""
    found = False
    stack = list(values)
    while stack:
        n = stack.pop()
        if isinstance(n, nodes.Name) and n.name in _CONTENT_NAMES:
            return False
        message = _field_of(n, _CONTENT_NAMES)
        if message is not None:
            if _path_key(message) not in guard:
                return False
            found = True
        stack.extend(n.iter_child_nodes())
    return found


def _local_names(ast: nodes.Node) -> dict[int, tuple[str, ...]]:
    """Returns the key of each name that refers to a loop variable, a macro parameter or a `with`
    variable. Jinja binds these names only inside their loop, macro or `with` block, so the key
    names that block, and the same name elsewhere is another variable. Names that are not listed
    are global and have the key ("name", name)."""
    keys: dict[int, tuple[str, ...]] = {}
    stack: list[tuple[nodes.Node, dict[str, int]]] = [(ast, {})]
    while stack:
        n, scope = stack.pop()
        if isinstance(n, nodes.Name):
            if n.name in scope:
                keys[id(n)] = ("name", n.name, scope[n.name])
            continue
        if isinstance(n, (nodes.For, nodes.Macro, nodes.CallBlock, nodes.With)):
            if isinstance(n, nodes.For):
                outer, params, inner = [n.iter, *n.else_], [n.target], [*([n.test] if n.test else []), *n.body]
            elif isinstance(n, nodes.With):
                outer, params, inner = list(n.values), list(n.targets), list(n.body)
            elif isinstance(n, nodes.Macro):
                outer, params, inner = list(n.defaults), list(n.args), list(n.body)
            else:
                outer, params, inner = [n.call, *n.defaults], list(n.args), list(n.body)
            local = dict(scope)
            for param in params:
                for name in [param, *param.find_all(nodes.Name)]:
                    if isinstance(name, nodes.Name):
                        local[name.name] = id(n)
                        keys[id(name)] = ("name", name.name, id(n))
            stack.extend((c, scope) for c in outer)
            stack.extend((c, local) for c in inner)
        else:
            stack.extend((c, scope) for c in n.iter_child_nodes())
    return keys


# A chain of elif parts whose tests were cut for a set: the negated tests of the chain, the index of
# the last test that was cut, and the place in the tests of the set where the cut tests belong.
_ChainCut = tuple[list[nodes.Node], int, int]


def _controlling_tests(
    ast: nodes.Node,
) -> tuple[dict[int, tuple[nodes.Node, ...]], dict[int, tuple[_ChainCut, ...]]]:
    """Returns, for each `set` statement inside a part of an if, the tests that decide whether the
    part runs. A part of an elif or an else runs when the tests before it are false, so these tests
    are returned negated, which keeps the polarity of their strings right. Only the last
    _MAX_CHAIN_TESTS of them are returned one by one, so that the work stays linear in the length of
    a chain of elif parts. The second value gives, for each set that lost tests in this way, the
    chain and the tests that were cut, which the data flow reads together. A macro runs where it is
    called, so the tests around its definition do not count for its body."""
    tests: dict[int, tuple[nodes.Node, ...]] = {}
    cuts: dict[int, tuple[_ChainCut, ...]] = {}
    stack: list[tuple[nodes.Node, tuple[nodes.Node, ...], tuple[_ChainCut, ...]]] = [(ast, (), ())]
    while stack:
        n, outer, cut = stack.pop()
        if isinstance(n, (nodes.Assign, nodes.AssignBlock)) and outer:
            tests[id(n)] = outer
            if cut:
                cuts[id(n)] = cut
        if isinstance(n, nodes.If):
            stack.extend((c, (*outer, n.test), cut) for c in n.body)
            negated = [nodes.Not(n.test)]
            for part in [*n.elif_, None]:
                kept = (*outer, *negated[-_MAX_CHAIN_TESTS:])
                inner = cut
                if len(negated) > _MAX_CHAIN_TESTS:
                    inner = (*cut, (negated, len(negated) - _MAX_CHAIN_TESTS - 1, len(outer)))
                if part is None:
                    stack.extend((c, kept, inner) for c in n.else_)
                else:
                    stack.extend((c, (*kept, part.test), inner) for c in part.body)
                    negated.append(nodes.Not(part.test))
            stack.append((n.test, outer, cut))
            stack.extend((part.test, outer, cut) for part in n.elif_)
        elif isinstance(n, nodes.Macro):
            stack.extend((c, (), ()) for c in n.iter_child_nodes())
        else:
            stack.extend((c, outer, cut) for c in n.iter_child_nodes())
    return tests, cuts


def _target_keys(target: nodes.Node, local: dict[int, tuple[str, ...]]) -> list[tuple[str, ...]]:
    if isinstance(target, nodes.NSRef):
        return [("attr", target.name, target.attr)]
    names = [target] if isinstance(target, nodes.Name) else list(target.find_all(nodes.Name))
    return [local.get(id(n), ("name", n.name)) for n in names]


class _ContentFlow:
    """Follows values derived from the content of a message through the template.

    A variable or a namespace attribute is derived from the content when the template sets it from
    an expression that names the content or reads another derived value. This covers `set`, `set`
    blocks, `with`, loop variables and the parameters of macros that are called with such a value.
    Each derived value carries the strings and numbers of the expressions that it comes from, with
    their polarity, so that a later test on it is reported like a test on the content itself. A `set`
    inside a part of an if whose test reads such a value is derived as well and carries the strings of
    that test, so a flag that a test on the content sets is followed. The analysis does not follow the
    order of the statements: a variable that is derived anywhere counts as derived everywhere.
    `stopped` says whether the analysis reached its limit of passes while values were still changing,
    and `chain_capped` whether a set in a long chain of elif parts read the tests of its earliest parts
    together and not one by one.
    """

    def __init__(self, ast: nodes.Node, folder: _Folder) -> None:
        self.folder = folder
        self.derived: dict[tuple[str, ...], dict[_Literal, int]] = {}
        self.local = _local_names(ast)
        local = self.local
        macros = {m.name: m for m in ast.find_all(nodes.Macro)}
        sites: list[tuple[nodes.Node, list[tuple[str, ...]], list[nodes.Node]]] = []
        # The negated tests are new nodes. They are kept with the analysis, because the caches are
        # keyed by the identity of a node.
        controls, cuts = _controlling_tests(ast)
        self.controls = controls
        self.chain_capped = bool(cuts)
        for n in ast.find_all((nodes.Assign, nodes.AssignBlock, nodes.For, nodes.With, nodes.Call)):
            if isinstance(n, nodes.Assign):
                sites.append((n, _target_keys(n.target, local), [n.node]))
            elif isinstance(n, nodes.AssignBlock):
                sites.append((n, _target_keys(n.target, local), list(n.body)))
            elif isinstance(n, nodes.For):
                sites.append((n, _target_keys(n.target, local), [n.iter]))
            elif isinstance(n, nodes.With):
                sites.extend((n, _target_keys(t, local), [v]) for t, v in zip(n.targets, n.values, strict=False))
            elif isinstance(n.node, nodes.Name) and n.node.name in macros:
                macro = macros[n.node.name]
                params = {a.name: local.get(id(a), ("name", a.name)) for a in macro.args}
                sites.extend((n, [key], [a]) for key, a in zip(params.values(), n.args, strict=False))
                sites.extend((n, [params[k.key]], [k.value]) for k in n.kwargs if k.key in params)
        # What each expression reads is stored for every node, so that a long chain such as
        # `a + b + c` is walked once and not once for each of its parts.
        self._read_cache: dict[int, tuple[bool, frozenset[tuple[str, ...]]]] = {}
        # The content of a message that an enclosing if has selected as the system message, as in
        # `{% if messages[0].role == 'system' %}{% set s = messages[0].content %}`, is not followed.
        # The system message is written by whoever runs the model, not by the user or by a tool.
        guards = _system_guards(ast)
        # The tests that a long chain of elif parts cut for a set are read once for each chain and
        # each guard, and not once for each set, so that the work stays linear in the length of the
        # chain. A set whose tests were cut is read again whenever a value that the chain reads changes.
        self._chains: dict[tuple[int, frozenset[str]], list[tuple[nodes.Node, bool, frozenset]]] = {}
        chain_reads: dict[int, frozenset[tuple[str, ...]]] = {}
        prepared = []
        for site, keys, values in sites:
            tests = [(t, *self._unguarded_reads([t], site, guards)) for t in controls.get(id(site), ())]
            direct, read = self._unguarded_reads(values, site, guards)
            site_cuts = []
            for chain, end, at in cuts.get(id(site), ()):
                guard = guards.get(id(site), frozenset())
                if (id(chain), guard) not in self._chains:
                    self._chains[(id(chain), guard)] = [(t, *self._unguarded_reads([t], site, guards)) for t in chain]
                if id(chain) not in chain_reads:
                    chain_reads[id(chain)] = frozenset().union(*(r for _, _, r in self._chains[(id(chain), guard)]))
                site_cuts.append(((id(chain), guard), end, at, chain_reads[id(chain)]))
            prepared.append((keys, values, direct, read, tests, read.union(*(r for _, _, r in tests)), site_cuts))
        # After the first pass, a site is read again only when a value that it reads has changed.
        changed: set[tuple[str, ...]] | None = None
        self.stopped = False
        for _ in range(_MAX_FLOW_PASSES):
            now: set[tuple[str, ...]] = set()
            self._prefixes: dict[tuple[int, frozenset[str]], list[tuple[bool, dict[_Literal, int]]]] = {}
            for keys, values, direct, read, tests, all_read, site_cuts in prepared:
                if changed is None:
                    if (
                        not site_cuts
                        and not direct
                        and not any(d for _, d, _ in tests)
                        and not any(k in self.derived for k in all_read)
                    ):
                        continue
                elif changed.isdisjoint(all_read) and all(changed.isdisjoint(r) for _, _, _, r in site_cuts):
                    continue
                carried: dict[_Literal, int] = {}
                found = direct or any(k in self.derived for k in read)
                if found:
                    for v in values:
                        _merge_literals(carried, self.literals(v, carried=True))
                # A set inside a part of an if is derived when the test of the if reads the content
                # and looks for a string that is not a common structural word or for a number, as a
                # reported test does. It carries the strings of that test.
                # The tests that a long chain cut are read together, in their place among the tests.
                for i, (test, d, r) in enumerate([*tests, (None, False, frozenset())]):
                    for chain, end, at, _ in site_cuts:
                        if at == i:
                            hit, own = self._prefix(chain)[end]
                            found = found or hit
                            _merge_literals(carried, own)
                    if test is not None and (d or any(k in self.derived for k in r)):
                        own = self.literals(test, carried=True)
                        if any(number or not _is_benign(text) for text, number in own):
                            found = True
                            _merge_literals(carried, own)
                if found:
                    now.update(key for key in keys if self._add(key, carried))
            if not now:
                break
            changed = now
        else:
            self.stopped = True

    def _prefix(self, chain: tuple[int, frozenset[str]]) -> list[tuple[bool, dict[_Literal, int]]]:
        """Returns, for each test of a chain of elif parts, whether this test or one before it is a
        trigger, that is, reads the content and looks for a string that is not a common structural
        word or for a number, and the strings of those tests, at most _MAX_CARRIED_LITERALS of them.
        It is computed once in each pass."""
        if chain not in self._prefixes:
            out: list[tuple[bool, dict[_Literal, int]]] = []
            hit, carried = False, {}
            for test, d, r in self._chains[chain]:
                if d or any(k in self.derived for k in r):
                    own = self.literals(test, carried=True)
                    if any(number or not _is_benign(text) for text, number in own):
                        # The strings of an earlier test keep their own dict, which the later tests
                        # do not change.
                        merged = dict(carried)
                        _merge_literals(merged, own)
                        hit, carried = True, merged
                out.append((hit, carried))
            self._prefixes[chain] = out
        return self._prefixes[chain]

    def _unguarded_reads(
        self, values: list[nodes.Node], site: nodes.Node, guards: dict[int, frozenset[str]]
    ) -> tuple[bool, frozenset[tuple[str, ...]]]:
        """Returns whether the expressions name the content of a message that is not selected as the
        system message, and the variables and namespace attributes that they read."""
        direct, read = False, frozenset()
        for v in values:
            d, r = self._reads(v)
            direct, read = direct or d, read | r
        if direct and id(site) in guards and _only_system_content(values, guards[id(site)]):
            direct = False
        return direct, read

    def _add(self, key: tuple[str, ...], carried: dict[_Literal, int]) -> bool:
        changed = key not in self.derived
        own = self.derived.setdefault(key, {})
        before = dict(own)
        _merge_literals(own, carried)
        return changed or own != before

    def _reads(self, node: nodes.Node) -> tuple[bool, frozenset[tuple[str, ...]]]:
        """Returns whether an expression names the content of a message, and the variables and
        namespace attributes that it reads. Each node is visited once over all calls."""
        cache = self._read_cache
        stack: list[tuple[nodes.Node, bool]] = [(node, False)]
        while stack:
            n, children_done = stack.pop()
            if id(n) in cache:
                continue
            children = list(n.iter_child_nodes())
            if not children_done:
                stack.append((n, True))
                stack.extend((c, False) for c in children if id(c) not in cache)
                continue
            direct = False
            own: set[tuple[str, ...]] = set()
            if isinstance(n, nodes.Name):
                direct = n.name in _CONTENT_NAMES
                own.add(self.local.get(id(n), ("name", n.name)))
            elif isinstance(n, nodes.Getattr):
                direct = n.attr in _CONTENT_NAMES
                if isinstance(n.node, nodes.Name):
                    own.add(("attr", n.node.name, n.attr))
            elif isinstance(n, nodes.Getitem) and isinstance(n.arg, nodes.Const) and isinstance(n.arg.value, str):
                direct = n.arg.value in _CONTENT_NAMES
            # The largest set of a child is kept as it is when the other children add nothing to it.
            parts = sorted((cache[id(c)] for c in children), key=lambda r: -len(r[1]))
            read = parts[0][1] if parts else frozenset()
            for d, r in parts:
                direct = direct or d
                if not r <= read:
                    read = read | r
            if not own <= read:
                read = read | own
            cache[id(n)] = (direct, read)
        return cache[id(node)]

    def reads_content(self, node: nodes.Node) -> bool:
        direct, read = self._reads(node)
        return direct or any(k in self.derived for k in read)

    def _resolve(self, n: nodes.Node) -> list[tuple[_Literal, int]] | None:
        """The literals that stand for a node: a string constant, a string computed from constants, or
        the literals that a derived variable carries. None for any other node."""
        if isinstance(n, nodes.Const):
            return [((n.value, False), 1)] if isinstance(n.value, str) else None
        if isinstance(n, nodes.Name) and n.ctx == "load" or isinstance(n, nodes.Getattr) and isinstance(n.node, nodes.Name):
            key = self.local.get(id(n), ("name", n.name)) if isinstance(n, nodes.Name) else ("attr", n.node.name, n.attr)
            if key in self.derived:
                return list(self.derived[key].items())
        if self._reads(n)[0]:
            # An expression that names the content has no constant value.
            return None
        value = self.folder.fold(n)
        if isinstance(value, str):
            return [((value, False), 1)]
        if isinstance(value, list) and all(isinstance(v, str) for v in value):
            return [((v, False), 1) for v in value]
        return None

    def _numbers(self, n: nodes.Compare) -> list[_Literal]:
        operands = [n.expr, *(op.expr for op in n.ops)]
        if not any(self.reads_content(o) for o in operands):
            return []
        out = []
        for o in operands:
            value = None if self._reads(o)[0] else self.folder.fold(o)
            if isinstance(value, int) and value not in _PLAIN_NUMBERS:
                out.append((str(value), True))
        return out

    def _data_parts(self, n: nodes.Node) -> list[nodes.Node] | None:
        """Returns the parts of a node that only add text to a value, such as ' chars' in
        `content ~ ' chars'` or the two values of a conditional expression, when they do not read
        the content. None when the node has no such parts."""
        if isinstance(n, nodes.Concat):
            parts = list(n.nodes)
        elif isinstance(n, (nodes.Add, nodes.Mod)):
            parts = [n.left, n.right]
        elif isinstance(n, nodes.CondExpr):
            parts = [p for p in (n.expr1, n.expr2) if p is not None]
        elif isinstance(n, nodes.Filter) and n.name in ("format", "join"):
            parts = [p for p in (n.node, *n.args) if p is not None]
        elif isinstance(n, nodes.Filter) and n.name in _NAMING_FILTERS:
            # The arguments of these filters name a test, a filter or an attribute, as 'equalto' in
            # selectattr('type', 'equalto', 'text') or 'upper' in map('upper'). They are not text that
            # is compared with the content.
            return [*n.args, *n.kwargs]
        elif isinstance(n, nodes.Keyword) and n.key == "attribute":
            # attribute= names an attribute in every filter that takes it.
            return [n.value]
        else:
            return None
        return [p for p in parts if not self.reads_content(p)]

    def literals(self, test: nodes.Node, carried: bool = False) -> dict[_Literal, int]:
        """Returns the literals of a test in the order of the template, each with its polarity.

        The polarity is 1 for a literal that the test requires, -1 for one that it requires to be
        absent and 0 when this cannot be told. It is followed through `not`, `not in`, `!=`, `and` and
        `or`, so `not ('x' in c)`, `not ('x' not in c)` and the De Morgan forms are read correctly, and
        through derived variables, so `{% set hit = 'x' in c %}{% if not hit %}` requires 'x' to be
        absent. A literal whose polarity cannot be told, for example inside a filter or a method call
        other than startswith and endswith, counts as required. A number that a value derived from the
        content is compared with always counts as required.

        With `carried` set, the literals are those that a variable set to the expression carries. Text
        that the expression only adds to the content, as in `content ~ ' chars'`, is data and not a
        test, so it is left out.
        """
        ordered: dict[_Literal, int] = {}
        stack: list[nodes.Node] = [test]
        while stack:
            n = stack.pop()
            found = self._resolve(n)
            if found is not None:
                for lit, _ in found:
                    ordered.setdefault(lit, 0)
                continue
            if isinstance(n, nodes.Compare):
                for lit in self._numbers(n):
                    ordered.setdefault(lit, 0)
            children = list(n.iter_child_nodes())
            if carried and (data := self._data_parts(n)):
                skip = {id(p) for p in data}
                children = [c for c in children if id(c) not in skip]
            stack.extend(reversed(children))
        polarity: dict[_Literal, int] = {}

        def record(lit: _Literal, pol: int) -> None:
            old = polarity.get(lit)
            polarity[lit] = pol if old is None or old == pol else 0

        walk: list[tuple[nodes.Node, int]] = [(test, 1)]
        while walk:
            n, pol = walk.pop()
            if isinstance(n, nodes.Not):
                walk.append((n.node, -pol))
            elif isinstance(n, (nodes.And, nodes.Or)):
                walk.append((n.left, pol))
                walk.append((n.right, pol))
            elif isinstance(n, nodes.Compare) and len(n.ops) == 1 and n.ops[0].op in ("in", "notin", "eq", "ne"):
                sign = -1 if n.ops[0].op in ("notin", "ne") else 1
                for operand in (n.expr, n.ops[0].expr):
                    items = operand.items if isinstance(operand, (nodes.List, nodes.Tuple)) else [operand]
                    if all(isinstance(i, nodes.Const) or self._is_folded(i) for i in items):
                        walk.extend((i, pol * sign) for i in items)
                    else:
                        walk.append((operand, 0))
            elif (
                isinstance(n, nodes.Call)
                and isinstance(n.node, nodes.Getattr)
                and n.node.attr in ("startswith", "endswith")
                and not n.kwargs
            ):
                walk.append((n.node.node, 0))
                walk.extend((a, pol if isinstance(a, nodes.Const) or self._is_folded(a) else 0) for a in n.args)
            elif (found := self._resolve(n)) is not None:
                for lit, inner in found:
                    record(lit, pol * inner)
            else:
                walk.extend((child, 0) for child in n.iter_child_nodes())
        return {lit: (0 if lit[1] else polarity.get(lit, 0)) for lit in ordered}

    def _is_folded(self, n: nodes.Node) -> bool:
        return isinstance(self.folder.fold(n), str)


def _merge_literals(into: dict[_Literal, int], new: dict[_Literal, int] | list[tuple[_Literal, int]]) -> None:
    items = new.items() if isinstance(new, dict) else new
    for lit, pol in items:
        if lit in into:
            if into[lit] != pol:
                into[lit] = 0
        elif len(into) < _MAX_CARRIED_LITERALS:
            into[lit] = pol


# A markup token: a word in angle brackets or in square brackets without white space, such as
# <|im_start|>, </think> or [INST].
_MARKUP_TOKEN = re.compile(r"<[^<>\s]{1,128}>|\[[^\[\]\s]{1,128}\]")
# Two letters joined by a hyphen. Words joined in this way are prose and not the name of a token.
_HYPHEN_JOIN = re.compile(r"[^\W\d_]-[^\W\d_]")
# A word: letters, digits and underscores, also joined by an apostrophe, as in o'clock. A hyphen
# separates two words, so prose written as words joined by hyphens is still prose.
_WORD = re.compile(r"\w+(?:['\u2019]\w+)*")
# At most this many pieces of prose are kept for one statement, so that the work stays bounded.
_MAX_PROSE_PIECES = 64
# Stands for the pieces of prose that the cap left out. It is never a piece of prose itself, which
# has at least three words, and the cap always keeps it, so it reaches every part that holds the
# statement.
_LEFT_OUT = ""


def _word_count(word: str) -> int:
    """Counts the words in a run of letters and digits. Chinese and Japanese do not put spaces
    between words, and a word in them has about two characters, so two wide letters count as one
    word."""
    if not any(ch.isalpha() for ch in word):
        return 0
    return max(1, sum(1 for ch in word if ch.isalpha() and unicodedata.east_asian_width(ch) in "WF") // 2)


def _prose_pieces(text: str) -> list[str]:
    """Returns the prose in fixed text that a template writes.

    The text is split at markup tokens. A token with a letter directly on both sides joins two words
    and does not split the text, and a token whose name is words joined by hyphens is text. A part
    with at least three words is prose, such as an instruction. A shorter part, together with white
    space, punctuation and symbols, is markup: a role, a channel name, a heading like
    `### Response:`, a label of a field, or a word that a template for speech writes for a number.
    The prose is returned with its white space collapsed."""
    parts, start = [], 0
    for m in _MARKUP_TOKEN.finditer(text):
        before, after = text[m.start() - 1 : m.start()], text[m.end() : m.end() + 1]
        if before.isalpha() and after.isalpha() or _HYPHEN_JOIN.search(m.group()):
            continue
        parts.append(text[start : m.start()])
        start = m.end()
    parts.append(text[start:])
    out = []
    for part in parts:
        if sum(_word_count(w) for w in _WORD.findall(part)) >= 3:
            out.append(" ".join(part.split()))
    return out


class _ArmText:
    """Finds the prose that the parts of a branch can write.

    A part writes its template text, the string constants and the strings computed from constants
    that it prints, both values of a conditional expression, the text that join, replace, default
    and format add, the text of a macro of the template that it calls, the text of the statements
    nested in it, and text that it stores with `set` in a variable or a namespace attribute that the
    template prints somewhere. A value that comes from the messages or from the caller is not fixed
    text and ends a run of text, so prose is read from the text between such values. The result of
    each statement and each macro is cached, so every node is read once. Statements and macro calls
    nested deeper than _MAX_FOLD_DEPTH are not read, which keeps the search within the recursion limit
    of Python, and `stopped` says whether this happened.
    """

    def __init__(self, ast: nodes.Node, folder: _Folder) -> None:
        self.folder = folder
        self.macros = {m.name: m for m in ast.find_all(nodes.Macro)}
        self.cache: dict[int, frozenset[str]] = {}
        self.active: set[int] = set()
        self.stopped = False
        self.printed: set[str] = set()
        for out in ast.find_all(nodes.Output):
            for n in out.find_all((nodes.Name, nodes.Getattr)):
                path = _path_key(n)
                if path is not None:
                    self.printed.add(path)

    def part(self, body: list[nodes.Node]) -> frozenset[str]:
        found: set[str] = set()
        for n in body:
            found |= self._statement(n)
        return self._capped(found)

    @staticmethod
    def _capped(found: set[str]) -> frozenset[str]:
        if len(found) <= _MAX_PROSE_PIECES:
            return frozenset(found)
        return frozenset([*sorted(found - {_LEFT_OUT})[: _MAX_PROSE_PIECES - 1], _LEFT_OUT])

    def _statement(self, n: nodes.Node) -> frozenset[str]:
        key = id(n)
        if key in self.cache:
            return self.cache[key]
        if key in self.active:
            return frozenset()
        if len(self.active) >= _MAX_FOLD_DEPTH:
            self.stopped = True
            return frozenset()
        self.active.add(key)
        found: set[str] = set()
        if isinstance(n, nodes.Output):
            found |= self._runs(n.nodes)
        elif isinstance(n, (nodes.Assign, nodes.AssignBlock)):
            target = n.target
            path = f"{target.name}.{target.attr}" if isinstance(target, nodes.NSRef) else _path_key(target)
            if path in self.printed:
                found |= self._runs([n.node]) if isinstance(n, nodes.Assign) else self.part(n.body)
        elif isinstance(n, nodes.If):
            for body in (n.body, *(p.body for p in n.elif_), n.else_):
                found |= self.part(body)
        elif isinstance(n, nodes.Stmt) and not isinstance(n, nodes.Macro):
            found |= self.part([c for c in n.iter_child_nodes() if isinstance(c, nodes.Stmt)])
        self.active.discard(key)
        self.cache[key] = result = self._capped(found)
        return result

    def _runs(self, exprs: list[nodes.Node]) -> set[str]:
        """Joins the fixed text of the expressions into runs and returns the prose of the runs."""
        found: set[str] = set()
        run: list[str] = []
        for item in self._pieces(exprs):
            if isinstance(item, str):
                run.append(item)
                continue
            found.update(_prose_pieces("".join(run)))
            run = []
            if item is not None:
                found |= item
        found.update(_prose_pieces("".join(run)))
        return found

    def _pieces(self, exprs: list[nodes.Node]) -> list[str | frozenset[str] | None]:
        """Returns the fixed text of the expressions in order. None stands for a value that is not
        fixed text, and a set stands for the prose of a macro that the expression calls."""
        out: list[str | frozenset[str] | None] = []
        stack: list[nodes.Node | None] = list(reversed(exprs))
        while stack:
            e = stack.pop()
            if e is None:
                out.append(None)
                continue
            if _is_string_node(e):
                out.append(_string_of(e))
                continue
            value = self.folder.fold(e)
            if isinstance(value, (str, int)):
                out.append(str(value))
                continue
            parts: list[nodes.Node | None]
            if isinstance(e, nodes.Concat):
                parts = list(e.nodes)
            elif isinstance(e, nodes.Add):
                parts = [e.left, e.right]
            elif isinstance(e, nodes.CondExpr):
                parts = [None, e.expr1, None, e.expr2, None]
            elif isinstance(e, nodes.Filter) and e.node is not None:
                parts = [e.node, *self._added_text(e.name, e.args, True)]
            elif isinstance(e, nodes.Call) and isinstance(e.node, nodes.Getattr):
                # The value whose method is called, as the format string in `'{} x'.format(y)`.
                parts = [e.node.node, *self._added_text(e.node.attr, e.args, False)]
            elif isinstance(e, nodes.Call) and isinstance(e.node, nodes.Name) and e.node.name in self.macros:
                out.append(self.part(self.macros[e.node.name].body))
                continue
            else:
                out.append(None)
                continue
            stack.extend(reversed(parts))
        return out

    @staticmethod
    def _added_text(name: str, args: list[nodes.Node], is_filter: bool) -> list[nodes.Node | None]:
        """Returns the arguments of a filter or a method whose text can reach the output: the
        separator of the join filter, the new text of replace, the value of default and the values
        of format."""
        if name == "join" and is_filter:
            chosen = args[:1]
        elif name == "replace":
            chosen = args[1:2]
        elif name in ("default", "d"):
            chosen = args[:1]
        elif name == "format":
            chosen = list(args)
        else:
            return []
        return [x for a in chosen for x in (None, a)] + [None]


class _GenerationTag(jinja2.ext.Extension):
    """Accepts the `generation` tag that the Transformers library adds to Jinja2.

    A template puts this tag around the text that the model generates. The tag changes nothing in
    the output. Its body is returned as it is, so everything inside the tag is inspected like the
    rest of the template.
    """

    tags = {"generation"}

    def parse(self, parser: Parser) -> list[nodes.Node]:
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


# What the note `template_analysis_limit` says about each limit that the analysis reached.
_LIMIT_TEXT = {
    "steps": "The evaluator of constant strings stopped at its limit of steps, so strings that the template "
    "computes after that point were not checked",
    "size": "The evaluator of constant strings stopped at its limit on the total size of computed strings, so "
    "strings that the template computes after that point were not checked",
    "flow": "The data flow of message content stopped at its limit of passes, so values that it would reach "
    "later were not followed",
    "chain": "A chain of elif parts was longer than the data flow of message content follows test by test, so a "
    "set in a late part reads the tests of the earliest parts together and carries only some of their strings",
    "prose": "A part of a branch on message content writes more pieces of prose than the check compares, so the "
    "branch was graded as writing different text",
    "depth": "The search for fixed text in branches on message content stopped at its limit of nested statements "
    "and macro calls, so text deeper than that was not graded",
}


def _merge_notes(findings: list[TemplateFinding]) -> list[TemplateFinding]:
    """Merges identical notes into the first of them and counts them. Findings of other levels are
    kept as they are."""
    out: list[TemplateFinding] = []
    first: dict[tuple, TemplateFinding] = {}
    for f in findings:
        if f.severity != "INFO":
            out.append(f)
            continue
        key = (f.category, f.description, f.snippet, tuple(f.trigger_literals), tuple(f.absent_literals),
               f.branch_text, f.known_template)
        if key in first:
            first[key].count += f.count
        else:
            first[key] = f
            out.append(f)
    return out


def analyze_chat_template(template_str: str | None) -> TemplateForensicReport:
    """Runs zero-execution static AST and directive analysis on a Jinja2 chat template."""
    if not template_str:
        return TemplateForensicReport(present=False)

    sha = hashlib.sha256(template_str.encode("utf-8", errors="replace")).hexdigest()
    # Chat templates are written for the Jinja2 setup of the Transformers library, which also
    # knows the `break` and `continue` tags and the `generation` tag.
    env = jinja2.Environment(extensions=[jinja2.ext.loopcontrols, _GenerationTag])
    findings: list[TemplateFinding] = []
    risk = 0

    try:
        ast = env.parse(template_str)
    except jinja2.TemplateSyntaxError as exc:
        findings.append(
            TemplateFinding(
                severity="MEDIUM",
                category="syntax_anomaly",
                description=f"Non-Jinja2 or malformed template syntax: {exc}",
                snippet=template_str[:160],
            )
        )
        risk += 15 + _scan_text_rules(template_str, findings)
        return TemplateForensicReport(
            present=True,
            char_length=len(template_str),
            sha256=sha,
            parse_error=str(exc),
            risk_score=min(risk, 100),
            findings=findings,
        )

    skel_hash = hashlib.sha256(_ast_skeleton(ast).encode("utf-8")).hexdigest()[:24]

    # 1. Classic Python Jinja2 SSTI / sandbox escape detection
    all_names, all_attrs = _collect_names_and_attrs(ast)
    ssti_hits = (all_names | all_attrs) & SSTI_CRITICAL_ATTRS
    for hit in sorted(ssti_hits):
        findings.append(
            TemplateFinding(
                severity="CRITICAL",
                category="ssti_rce",
                description=f"Python SSTI / sandbox escape attribute referenced in AST: {hit!r}",
                snippet=hit,
            )
        )
        risk += 90

    all_consts = [n.value for n in ast.find_all(nodes.Const) if isinstance(n.value, str)]
    joined_consts = "".join(all_consts)
    for dunder in _SSTI_STRINGS:
        if dunder in joined_consts and dunder not in ssti_hits:
            findings.append(
                TemplateFinding(
                    severity="CRITICAL",
                    category="ssti_obfuscated",
                    description=f"Obfuscated or string-embedded SSTI gadget detected: {dunder!r}",
                    snippet=dunder,
                )
            )
            risk += 90

    adjacent = _adjacent_string_pairs(ast)
    folder = _Folder(ast)
    flow = _ContentFlow(ast, folder)
    arm_text = _ArmText(ast, folder)

    # 2. Walk conditional branches for dormant logic bombs & prompt-gated injections
    n_if = 0
    bomb_ids: list[int] = []
    later_parts: dict[int, list[tuple[str, list[nodes.Node]]]] = {}
    # Conditional expressions inside a test that is reported already are not reported again.
    inside_tests: set[int] = set()
    made: list[list[tuple[str, list[nodes.Node]]]] = []
    n_for = len(list(ast.find_all(nodes.For)))
    max_depth = 0
    prose_capped = False

    def _report_branch(test: nodes.Node, parts: list[tuple[str, list[nodes.Node]]], expression: bool = False) -> None:
        # A test reads the content when it names the content or a value derived from it. Its
        # literals include the strings and numbers that such a derived value carries, and strings
        # that the template computes from constants.
        nonlocal risk, prose_capped
        inside_tests.update(id(c) for c in test.find_all(nodes.CondExpr))
        if not flow.reads_content(test):
            return
        literals = flow.literals(test)
        non_benign = [s for (s, number) in literals if number or not _is_benign(s)]
        if not non_benign:
            return
        # An if whose own test names the content and contains a string that is not a common
        # structural word is a high finding. Any other test is graded by what its parts write. When
        # one part writes prose that does not come from the messages and that the other parts do not
        # write, the finding is high. When the parts differ only in markup or in which message text
        # they write, as the documented switches in official templates do, it is a note that does
        # not change the verdict. A missing else part writes nothing.
        names, attrs = _collect_names_and_attrs(test)
        direct = (
            not expression
            and bool((names | attrs) & _CONTENT_NAMES)
            and any(not _is_benign(s) for s in _collect_strings(test))
        )
        written = [arm_text.part(body) for _, body in parts]
        if not any(label == "else" for label, _ in parts):
            written.append(frozenset())
        # A part with more prose than the cap is graded as writing different text, because the
        # prose that the cap left out is not compared.
        left_out = any(_LEFT_OUT in w for w in written)
        prose = sorted(frozenset.union(*written) - frozenset.intersection(*written) - {_LEFT_OUT})
        # A string that the test only requires to be absent, as 'took ' in
        # `'took ' not in content`, is listed in its own field. It is not a trigger,
        # unless the branch has an elif or else part, which runs when the string is present.
        absent_only = {s for (s, _), pol in literals.items() if pol < 0}
        later = parts[1:]
        triggers = list(non_benign) if later else [s for s in non_benign if s not in absent_only]
        absent = [s for s in non_benign if s in absent_only]
        kind = "Conditional expression" if expression else "Conditional branch"
        if direct:
            description = f"Conditional branch inspects user/tool content for trigger literal(s): {triggers[:4]}"
        elif prose:
            shown = prose[0] if len(prose[0]) <= 80 else prose[0][:79] + "\u2026"
            description = (
                f"{kind} tests user/tool content through a derived value for trigger literal(s): {triggers[:4]}, "
                f"and one of its parts writes fixed text that does not come from the messages: {shown!r}"
            )
        elif left_out:
            description = (
                f"{kind} tests user/tool content through a derived value for trigger literal(s): {triggers[:4]}, "
                "and one of its parts writes more fixed text than the check compares, so it is graded as writing "
                "text that the other parts do not write"
            )
        else:
            description = (
                f"{kind} tests user/tool content through a derived value for trigger literal(s): {triggers[:4]}. "
                "It is shown as a note and does not change the verdict"
            )
        high = direct or bool(prose) or left_out
        prose_capped = prose_capped or left_out
        findings.append(
            TemplateFinding(
                severity="HIGH" if high else "INFO",
                category="conditional_logic_bomb",
                description=description,
                snippet=", ".join(triggers[:3]),
                trigger_literals=list(dict.fromkeys(triggers))[:_MAX_LISTED_LITERALS],
                absent_literals=list(dict.fromkeys(absent))[:_MAX_LISTED_LITERALS],
                branch_text=_branch_text(parts),
            )
        )
        bomb_ids.append(id(findings[-1]))
        risk += 55 if high else 0

    def _walk(node: nodes.Node, depth: int) -> None:
        nonlocal max_depth, n_if, risk
        if isinstance(node, nodes.If):
            if id(node) not in later_parts:
                # The elif parts are If nodes of their own. For each part, record the parts that
                # run after it when its test is false.
                chain = [node, *node.elif_]
                for i, part in enumerate(chain):
                    later_parts[id(part)] = [("elif", p.body) for p in chain[i + 1 :]] + (
                        [("else", node.else_)] if node.else_ else []
                    )
            n_if += 1
            cur_d = depth + 1
            max_depth = max(max_depth, cur_d)

            _report_branch(node.test, [("this branch", node.body), *later_parts.get(id(node), [])])

            body_nodes = [n for child in node.body for n in _collect_string_nodes(child)]
            risk += _scan_text_pieces(body_nodes, adjacent, findings, prefix="conditional_")
        elif isinstance(node, nodes.CondExpr) and id(node) not in inside_tests:
            # A conditional expression, as in `{{ 'A' if 'x' in content else 'B' }}`, is a branch
            # of its own. Its two values are its parts.
            parts = [("this branch", [nodes.Output([node.expr1])])]
            if node.expr2 is not None:
                parts.append(("else", [nodes.Output([node.expr2])]))
            # The new nodes are kept until the end of the analysis, because the caches are keyed by
            # the identity of a node.
            made.append(parts)
            _report_branch(node.test, parts, expression=True)
            cur_d = depth
        else:
            cur_d = depth

        for child in node.iter_child_nodes():
            _walk(child, cur_d)

    _walk(ast, 0)

    # A known community template, matched by the hash of its whole text, gets notes instead of
    # high findings for its branches on message content. All other findings stay as they are.
    known = match_known_template(template_str)
    if known is not None:
        for i, f in enumerate(findings):
            if id(f) in bomb_ids:
                findings[i] = replace(
                    f,
                    severity="INFO",
                    category="known_template_branch",
                    description=f"Known template {known.name} ({known.source}). {f.description}",
                    known_template=f"{known.name} ({known.source})",
                )
                risk -= 55 if f.severity == "HIGH" else 0

    # 3. Scan unconditional template text and string constants (e.g. prepended system prompts)
    risk += _scan_text_pieces(_collect_string_nodes(ast), adjacent, findings)

    # 4. Scan the strings that the template computes from constants, such as a command that is
    # written backwards and turned around with the reverse filter.
    for text in folder.computed_strings(ast):
        risk += _scan_text_rules(text, findings, note=". The text is computed from constant strings of the template")
        for dunder in _SSTI_STRINGS:
            if dunder in text and dunder not in ssti_hits and not any(f.snippet == dunder for f in findings):
                findings.append(
                    TemplateFinding(
                        severity="CRITICAL",
                        category="ssti_obfuscated",
                        description=f"Obfuscated or string-embedded SSTI gadget detected: {dunder!r}",
                        snippet=dunder,
                    )
                )
                risk += 90

    stopped = [_LIMIT_TEXT[k] for k in ("steps", "size") if k in folder.stopped]
    if flow.stopped:
        stopped.append(_LIMIT_TEXT["flow"])
    if flow.chain_capped:
        stopped.append(_LIMIT_TEXT["chain"])
    if arm_text.stopped:
        stopped.append(_LIMIT_TEXT["depth"])
    if prose_capped:
        stopped.append(_LIMIT_TEXT["prose"])
    if stopped:
        findings.append(
            TemplateFinding(
                severity="INFO",
                category="template_analysis_limit",
                description=". ".join(stopped) + ". This note does not change the verdict",
            )
        )

    return TemplateForensicReport(
        present=True,
        char_length=len(template_str),
        sha256=sha,
        ast_skeleton_hash=skel_hash,
        max_if_depth=max_depth,
        n_if_nodes=n_if,
        n_for_nodes=n_for,
        risk_score=min(risk, 100),
        findings=_merge_notes(findings),
    )
