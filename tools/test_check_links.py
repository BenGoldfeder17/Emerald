"""Tests for check_links: which links count, GitHub's names for headings, and the links of this repository."""
import subprocess
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import check_links as cl  # noqa: E402

# Dead links that are known and wait for their repair: (page, link). An entry that is repaired may stay or go.
KNOWN = {("docs/changelog/0.3.3.md", "../model-file.md#deepseek-nvfp4-pack")}


def dead(pages: dict[str, str], *files: str) -> list[tuple[str, int, str]]:
    return [(d.page, d.line, d.link) for d in cl.dead_links(pages, [*pages, *files])]


class Anchors(unittest.TestCase):
    def test_the_name_github_gives_a_heading(self):
        for heading, name in [
            ("# Two Words", "two-words"),
            ("## `--spec N`: how far (0 to 64)", "--spec-n-how-far-0-to-64"),
            ("### `--out <file>`", "--out-file"),
            ("## A & B", "a--b"),
            ("## A &amp; B", "a--b"),
            ("## See [the page](x.md) now", "see-the-page-now"),
            ("## snake_case stays", "snake_case-stays"),
            ("## Größe", "größe"),
            ("## Closed ##", "closed"),
            ("  ## Two spaces in front", "two-spaces-in-front"),
            ("Underlined\n==========", "underlined"),
            ('<h2 align="center">In HTML</h2>', "in-html"),
        ]:
            with self.subTest(heading):
                self.assertEqual(cl.anchors(f"text\n\n{heading}\n\ntext\n"), {name})

    def test_the_same_heading_twice_and_names_given_by_hand(self):
        text = '# Speed\n\n## Speed\n\n## Speed\n\n<a id="fast"></a><a name="slow"></a>\n'
        self.assertEqual(cl.anchors(text), {"speed", "speed-1", "speed-2", "fast", "slow"})

    def test_a_comment_in_a_code_block_is_no_heading(self):
        for block in ("```sh\n# not a heading\n```", "- list\n\n  ~~~\n  # not a heading\n  ~~~", "````\n```\n# not a heading\n````"):
            with self.subTest(block):
                self.assertEqual(cl.anchors(f"# Real\n\n{block}\n"), {"real"})


class Links(unittest.TestCase):
    def test_a_missing_file_is_named_with_its_line(self):
        self.assertEqual(dead({"docs/a.md": "one\n\n[b](b.md) [c](c.md)\n", "docs/b.md": ""}), [("docs/a.md", 3, "c.md")])

    def test_a_missing_heading_here_and_on_another_page(self):
        pages = {"a.md": "# Here\n[1](#here) [2](#there) [3](b.md#top-of-b) [4](b.md#no)\n", "b.md": "# Top of B\n"}
        self.assertEqual(dead(pages), [("a.md", 2, "#there"), ("a.md", 2, "b.md#no")])

    def test_every_way_to_write_a_link(self):
        for text in ("[a](no.md)", "![a](no.md)", '[a](no.md "title")', "[a](<no.md>)", "[`a`](no.md)", "[a]: no.md", '<a href="no.md">a</a>',
                     '<img width="1" src="no.md">'):
            with self.subTest(text):
                self.assertEqual(dead({"a.md": f"x\n\n{text}\n"}), [("a.md", 3, "no.md")])

    def test_what_is_no_link_of_the_repository(self):
        text = ("[a](https://example.com/no.md) [b](mailto:a@example.com) [c](//example.com/x) [d](#)\n`[e](no.md)`\n"
                "```\n[f](no.md)\n```\n<!-- [g](no.md)\n[h](no.md) -->\n[^1]: note\n")
        self.assertEqual(dead({"a.md": text}), [])

    def test_folders_spaces_brackets_and_paths_from_the_top(self):
        text = "[a](sub) [b](sub/) [c](two%20words.txt) [d](x_(y).md) [e](/docs/sub/f.txt) [f](../LICENSE) [g](../src/x.cpp#L10)\n"
        self.assertEqual(dead({"docs/a.md": text}, "docs/sub/f.txt", "docs/two words.txt", "docs/x_(y).md", "LICENSE", "src/x.cpp"), [])

    def test_the_case_of_a_name_counts(self):
        # Windows would open it, GitHub does not
        self.assertEqual(dead({"a.md": "[a](B.md)\n", "b.md": ""}), [("a.md", 1, "B.md")])

    def test_a_link_out_of_the_repository_is_dead(self):
        self.assertEqual(dead({"a.md": "[a](../b.md)\n", "b.md": ""}), [("a.md", 1, "../b.md")])


class Repository(unittest.TestCase):
    def test_no_page_of_this_tree_has_a_dead_link(self):
        if subprocess.run(["git", "-C", str(cl.ROOT), "rev-parse"], capture_output=True).returncode:
            self.skipTest("no git checkout")
        found = [d for d in cl.tree(cl.ROOT)[0] if (d.page, d.link) not in KNOWN]
        self.assertEqual([str(d) for d in found], [])


if __name__ == "__main__":
    unittest.main()
