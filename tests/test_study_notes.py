"""Checks for study/: every note is indexed, follows the template's sections, and has no broken relative links.

Markdown is read with markdown-it-py's CommonMark parser, so code, comments, reference links and headings
count the way a reader sees them rendered (milestone reviews found that regex
parsing missed these).
"""

import os
import posixpath
import tempfile
import unittest
import urllib.parse

from markdown_it import MarkdownIt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDY = os.path.join(ROOT, "study")
SPECIAL = ("README.md", "TEMPLATE.md")
SECTIONS = ["1. 무엇을 공부하나", "2. 개념과 원리", "3. 읽을거리", "4. 스스로 확인할 질문"]
MD = MarkdownIt("commonmark")


def notes(study=STUDY):
    return sorted(f for f in os.listdir(study) if f.endswith(".md") and f not in SPECIAL)


def hrefs(text, images=False):
    # Destinations of rendered links (and image sources if asked), in document order.
    # References are resolved; code and comments are excluded.
    out = []
    for tok in MD.parse(text):
        for child in tok.children or []:
            if child.type == "link_open":
                out.append(child.attrs["href"])
            elif images and child.type == "image":
                out.append(child.attrs["src"])
    return out


def heading_text(inline):
    # What the heading renders as: text and code, without inline HTML (comments) or emphasis markers.
    return "".join(c.content for c in inline.children if c.type in ("text", "code_inline")).strip()


def local_path(href):
    # The file a relative link points at, or None for external links and in-page anchors.
    parts = urllib.parse.urlsplit(href)
    if parts.scheme or parts.netloc or not parts.path:
        return None
    return posixpath.normpath(urllib.parse.unquote(parts.path))


def missing_from_index(study=STUDY):
    with open(os.path.join(study, "README.md"), encoding="utf-8") as f:
        linked = {local_path(h) for h in hrefs(f.read())}
    return [n for n in notes(study) if n not in linked]


def section_errors(text):
    # The template's level-2 headings, in the same order, and no others.
    toks = MD.parse(text)
    found = [heading_text(toks[i + 1]) for i, t in enumerate(toks) if t.type == "heading_open" and t.tag == "h2"]
    return [] if found == SECTIONS else [f"sections {found}, want {SECTIONS}"]


def broken_links(path):
    # Relative links only; external URLs and in-page anchors are not checked.
    with open(path, encoding="utf-8") as f:
        text = f.read()
    base = os.path.dirname(path)
    return [h for h in hrefs(text, images=True) if (p := local_path(h)) is not None and not os.path.exists(os.path.join(base, p))]


class StudyNotes(unittest.TestCase):
    def test_every_note_is_indexed(self):
        self.assertTrue(notes(), "no notes found under study/")
        self.assertEqual(missing_from_index(), [])

    def test_notes_and_template_follow_the_sections(self):
        for name in notes() + ["TEMPLATE.md"]:
            with self.subTest(note=name), open(os.path.join(STUDY, name), encoding="utf-8") as f:
                self.assertEqual(section_errors(f.read()), [])

    def test_relative_links_resolve(self):
        for name in sorted(os.listdir(STUDY)):
            if name.endswith(".md"):
                with self.subTest(note=name):
                    self.assertEqual(broken_links(os.path.join(STUDY, name)), [])


def write(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


class CheckersCatchBreakage(unittest.TestCase):
    # Each checker must fail on a deliberately broken input, or a clean run proves nothing.
    # Inputs marked with a review id reproduce a case that review found.

    def test_broken_link_is_caught(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "n.md")
            cases = [
                ("[ok](n.md) [web](https://example.com) [anchor](#x) [bad](missing.md#y)\n", ["missing.md#y"]),
                ('[titled](gone.md "t") [r][ref]\n\n[ref]: lost.md\n', ["gone.md", "lost.md"]),  # 7b154e4
                ("```\n[fenced](not-a-link.md)\n```\n", []),
                ("```html\n<!-- example\n```\n[bad](missing.md)\n<!-- ordinary -->\n", ["missing.md"]),  # e89401e
                ("````\n```\n[example](not-a-link.md)\n```\n````\n", []),  # e89401e
                ("[q](n.md?plain=1) [enc](%6E.md) [dot](./n.md)\n", []),  # e89401e
                ("<!--\n```\n-->\n[bad](missing.md)\n```python\nexample\n```\n", ["missing.md"]),  # 535152e
                ("`[code](missing.md)` \\[escaped](missing.md)\n", []),  # 535152e
                ("[r][r]\n\n[r]: missing.md\n[r]: n.md\n", ["missing.md"]),  # 535152e: first definition wins
                ("[a](//example.com/doc) [b](HTTPS://example.com/doc)\n", []),  # 535152e
                ("![diagram](missing.png) ![ok](n.md)\n", ["missing.png"]),  # d42cd29
            ]
            for text, want in cases:
                with self.subTest(text=text):
                    write(p, text)
                    self.assertEqual(broken_links(p), want)

    def test_wrong_section_order_is_caught(self):
        good = "\n".join("## " + s for s in SECTIONS) + "\n"
        self.assertEqual(section_errors(good), [])
        swapped = "\n".join("## " + s for s in [SECTIONS[1], SECTIONS[0]] + SECTIONS[2:])
        self.assertNotEqual(section_errors(swapped), [])
        self.assertNotEqual(section_errors("\n".join("## " + s for s in SECTIONS[:3])), [])
        self.assertNotEqual(section_errors("```\n" + good + "```\n"), [])  # 7b154e4
        self.assertNotEqual(section_errors("```\n" + good), [])  # 535152e: unclosed fence runs to the end
        self.assertNotEqual(section_errors("````\n" + good.replace("## 3", "```\n## 3")), [])  # 535152e
        self.assertEqual(section_errors(good + "```\n## Example\n```\n"), [])  # 7b154e4
        self.assertNotEqual(section_errors(good + "  ## Extra section\n"), [])  # e89401e
        self.assertEqual(section_errors("\n".join("  ## " + s for s in SECTIONS)), [])
        self.assertEqual(section_errors(good.replace("공부하나", "공부하나 <!-- editor note -->")), [])  # d42cd29
        self.assertEqual(section_errors(good.replace("개념과 원리", "*개념과* 원리")), [])  # d42cd29

    def test_unindexed_note_is_caught(self):
        with tempfile.TemporaryDirectory() as d:
            write(os.path.join(d, "01-a.md"), "")
            write(os.path.join(d, "02-b.md"), "")
            cases = [
                ("[a](01-a.md)\n", ["02-b.md"]),
                ("[a](01-a.md)\n<!-- [b](02-b.md) -->\n", ["02-b.md"]),  # 7b154e4
                ("[a](01-a.md)\n\n[unused]: 02-b.md\n", ["02-b.md"]),  # e89401e
                ("[a](01-a.md) `[b](02-b.md)`\n", ["02-b.md"]),  # 535152e
                ("[a](01-a.md) [b][r]\n\n[r]: missing.md\n[r]: 02-b.md\n", ["02-b.md"]),  # 535152e
                ("[a](./01-a.md) [b](%30%32-b.md#top)\n", []),  # 535152e
                ("[a](01-a.md) ![b](02-b.md)\n", ["02-b.md"]),  # d42cd29: an image is not an index entry
                ("[a](01-a.md) [b][B]\n\n[b]: 02-b.md\n", []),
            ]
            for readme, want in cases:
                with self.subTest(readme=readme):
                    write(os.path.join(d, "README.md"), readme)
                    self.assertEqual(missing_from_index(d), want)


if __name__ == "__main__":
    unittest.main()
