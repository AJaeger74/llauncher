#!/usr/bin/env python3
"""Tests für core/markdown_render.py (Markdown->HTML-Fragment).

Lauf: python3 -m unittest tests.test_markdown_render -v
(headless: QT_QPA_PLATFORM=offscreen, hier nicht noetig — keine Qt-Abhaengigkeit)
"""

import sys
import unittest
from pathlib import Path

# Repo-Wurzel importierbar machen, wenn Tests direkt aus tests/ laufen
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.markdown_render import markdown_to_html  # noqa: E402


class TestInline(unittest.TestCase):
    def test_bold(self):
        self.assertEqual(
            markdown_to_html("**llauncher**"),
            "<p><b>llauncher</b></p>")

    def test_italic(self):
        self.assertEqual(
            markdown_to_html("*schön*"),
            "<p><i>schön</i></p>")

    def test_code(self):
        self.assertEqual(
            markdown_to_html("`NEWS.md`"),
            "<p><code>NEWS.md</code></p>")

    def test_markdown_link(self):
        self.assertEqual(
            markdown_to_html("[Repo](https://example.com/x)"),
            '<p><a href="https://example.com/x">Repo</a></p>')

    def test_bare_url_becomes_link(self):
        self.assertEqual(
            markdown_to_html("→ https://github.com/AJaeger74/llauncher"),
            '<p>→ <a href="https://github.com/AJaeger74/llauncher">'
            'https://github.com/AJaeger74/llauncher</a></p>')

    def test_url_inside_link_not_doubled(self):
        out = markdown_to_html("[GitHub](https://gh.example)")
        self.assertEqual(out.count("<a "), 1)

    def test_html_is_escaped(self):
        out = markdown_to_html("5 < 6 & \"ok\"")
        self.assertIn("&lt;", out)
        self.assertIn("&amp;", out)
        self.assertIn("&quot;", out)
        self.assertNotIn("<b>", out)  # kein versehentliches Markup

    def test_plain_text_without_markup(self):
        self.assertEqual(
            markdown_to_html("Einfacher Text."),
            "<p>Einfacher Text.</p>")


class TestBlocks(unittest.TestCase):
    def test_paragraphs_split_on_blank_line(self):
        out = markdown_to_html("Erste.\n\nZweite.")
        self.assertEqual(out, "<p>Erste.</p>\n<p>Zweite.</p>")

    def test_single_newline_becomes_br(self):
        self.assertEqual(
            markdown_to_html("Zeile eins\nZeile zwei"),
            "<p>Zeile eins<br>Zeile zwei</p>")

    def test_headings(self):
        out = markdown_to_html("# Titel\n## Untertitel\n###### Klein")
        self.assertIn("<h1>Titel</h1>", out)
        self.assertIn("<h2>Untertitel</h2>", out)
        self.assertIn("<h6>Klein</h6>", out)

    def test_bullet_list(self):
        out = markdown_to_html("- eins\n- zwei\n* drei")
        self.assertEqual(
            out, "<ul><li>eins</li><li>zwei</li><li>drei</li></ul>")

    def test_ordered_list(self):
        out = markdown_to_html("1. eins\n2. zwei")
        self.assertEqual(out, "<ol><li>eins</li><li>zwei</li></ol>")

    def test_blockquote(self):
        self.assertEqual(
            markdown_to_html("> Hinweis"),
            "<blockquote>Hinweis</blockquote>")

    def test_code_block(self):
        out = markdown_to_html("```bash\npip install PyQt6\n```")
        self.assertEqual(out, "<pre>pip install PyQt6</pre>")

    def test_empty_input(self):
        self.assertEqual(markdown_to_html(""), "")
        self.assertEqual(markdown_to_html("   \n  "), "")

    def test_mixed_document(self):
        doc = ("# Neu\n\n"
               "Text mit **fett** und [Link](https://example.com).\n\n"
               "- Punkt eins\n- Punkt zwei\n")
        out = markdown_to_html(doc)
        self.assertIn("<h1>Neu</h1>", out)
        self.assertIn("<b>fett</b>", out)
        self.assertIn('<a href="https://example.com">Link</a>', out)
        self.assertIn("<ul><li>Punkt eins</li><li>Punkt zwei</li></ul>", out)


if __name__ == "__main__":
    unittest.main()