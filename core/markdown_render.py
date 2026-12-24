"""Leichtgewichts Markdown->HTML-Renderer fuer Qt-Textansichten.

Rendert die Markdown-Teilmengen, die in NEWS.md und README.md vorkommen:
Headings (#..######), **fett**, *kursiv*, `Code`, [Links](url),
nackte http(s)-URLs, '-'/'*'-Aufzaehlungen, '1.'-Nummerierungen,
'> '-Zitate und ```-Code-Bloecke. Leerzeilen trennen Absaetze,
einfache Zeilenumbrueche werden zu <br>.

Keine externen Abhaengigkeiten — reine Regex-Konvertierung; der Text
wird vor der Inline-Konvertierung HTML-escaped.
"""

import html
import re

_FENCE_RE = re.compile(r"^```")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_UL_RE = re.compile(r"^[-*]\s+(.+)$")
_OL_RE = re.compile(r"^\d+[.)]\s+(.+)$")
_QUOTE_RE = re.compile(r"^>\s?(.*)$")

# Inline-Elemente in einem Durchlauf, damit nackte URLs in fertigen
# <a>-Tags nicht noch einmal verlinkt werden.
_INLINE_RE = re.compile(
    r"(?P<code>`[^`]+`)"
    r"|(?P<bold>\*\*.+?\*\*)"
    r"|(?P<italic>\*[^*\n]+\*)"
    r"|(?P<link>\[[^\]\n]+\]\([^\s)]+\))"
    r"|(?P<url>https?://[^\s<>\"']+)"
)


def _inline(text: str) -> str:
    """Wandelt Inline-Markdown in HTML; Eingabe wird vorher escaped."""
    escaped = html.escape(text, quote=True)

    def _repl(m: "re.Match") -> str:
        if m.group("code") is not None:
            return "<code>" + m.group("code")[1:-1] + "</code>"
        if m.group("bold") is not None:
            return "<b>" + m.group("bold")[2:-2] + "</b>"
        if m.group("italic") is not None:
            return "<i>" + m.group("italic")[1:-1] + "</i>"
        if m.group("link") is not None:
            # "[Label](url)" -> Label ohne eckige Klammern
            label, _, rest = m.group("link")[1:].partition("](")
            return '<a href="' + rest[:-1] + '">' + label + "</a>"
        # Nackte URL
        url = m.group("url")
        return '<a href="' + url + '">' + url + "</a>"

    return _INLINE_RE.sub(_repl, escaped)


def markdown_to_html(text: str) -> str:
    """Konvertiert einen Markdown-String in ein HTML-Fragment.

    Das Ergebnis ist ein Fragment (ohne <html>-Wrapper) und kann z.B.
    per QTextEdit.setHtml() angezeigt werden. Leerer/Whitespace-Eingabe
    ergibt einen leeren String.
    """
    if not text or not text.strip():
        return ""

    blocks = []      # fertige HTML-Bloecke
    para = []        # Zeilen des aktuellen Absatzes
    items = []       # Listeneintraege der aktuellen Liste
    list_tag = None  # 'ul' oder 'ol'
    quote = []       # Zeilen des aktuellen Zitats
    in_code = False
    code_lines = []

    def flush_para():
        nonlocal para
        if para:
            blocks.append(
                "<p>" + "<br>".join(_inline(line) for line in para) + "</p>")
            para = []

    def flush_list():
        nonlocal items, list_tag
        if items:
            tag = list_tag or "ul"
            blocks.append(
                "<" + tag + ">"
                + "".join("<li>" + _inline(item) + "</li>" for item in items)
                + "</" + tag + ">")
            items = []
            list_tag = None

    def flush_quote():
        nonlocal quote
        if quote:
            blocks.append(
                "<blockquote>"
                + "<br>".join(_inline(line) for line in quote)
                + "</blockquote>")
            quote = []

    def flush_code():
        nonlocal code_lines, in_code
        if code_lines:
            blocks.append("<pre>" + html.escape("\n".join(code_lines)) + "</pre>")
            code_lines = []
        in_code = False

    for line in text.splitlines():
        stripped = line.strip()

        if _FENCE_RE.match(stripped):
            if in_code:
                flush_code()
            else:
                flush_para()
                flush_list()
                flush_quote()
                in_code = True
            continue

        if in_code:
            code_lines.append(line)
            continue

        if not stripped:
            flush_para()
            flush_list()
            flush_quote()
            continue

        m = _HEADING_RE.match(stripped)
        if m:
            flush_para()
            flush_list()
            flush_quote()
            level = len(m.group(1))
            blocks.append(
                "<h%d>" % level + _inline(m.group(2))
                + "</h%d>" % level)
            continue

        m = _UL_RE.match(stripped)
        if m:
            flush_para()
            flush_quote()
            if list_tag not in (None, "ul"):
                flush_list()
            list_tag = "ul"
            items.append(m.group(1))
            continue

        m = _OL_RE.match(stripped)
        if m:
            flush_para()
            flush_quote()
            if list_tag not in (None, "ol"):
                flush_list()
            list_tag = "ol"
            items.append(m.group(1))
            continue

        m = _QUOTE_RE.match(stripped)
        if m:
            flush_para()
            flush_list()
            quote.append(m.group(1))
            continue

        flush_list()
        flush_quote()
        para.append(stripped)

    flush_para()
    flush_list()
    flush_quote()
    if in_code:
        flush_code()

    return "\n".join(blocks)