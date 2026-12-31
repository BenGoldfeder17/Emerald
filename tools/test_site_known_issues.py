"""tools/site_known_issues.py: the list's Markdown, its markup, the markers, --check."""
import pathlib
import re
import tempfile
import unittest

from tools import site_known_issues as ki

LIST = """# Known issues

For readers only, `<b>`.

## Fixed next
Small faults.

### <a id="tags"></a>Replies with `<tags>` & more
- **Affects:** all models
- **What happens:** a reply with `<image>` gets
  one space more.
- **Until then:** see [the notes](https://example.org/a?b=1&c=2)

### <a id="second"></a>Second
- **Affects:** Qwen4
- **What happens:** it waits

## Limits for now
### <a id="third"></a>Third
- **Affects:** Muse
- **What happens:** slow
"""


class KnownIssues(unittest.TestCase):
    def test_the_list_is_read_with_its_groups_ids_and_continued_lines(self):
        g = ki.parse(LIST)
        self.assertEqual([(x["title"], [i["id"] for i in x["issues"]]) for x in g], [("Fixed next", ["tags", "second"]), ("Limits for now", ["third"])])
        self.assertEqual(g[0]["issues"][0]["rows"][1], ("What happens", "a reply with `<image>` gets one space more."))

    def test_text_is_escaped_and_only_code_and_https_links_become_markup(self):
        page = ki.page_markup(ki.parse(LIST))
        self.assertIn("<h3>Replies with <code>&lt;tags&gt;</code> &amp; more</h3>", page)
        self.assertIn("<code>&lt;image&gt;</code>", page)
        self.assertIn('<a href="https://example.org/a?b=1&amp;c=2">the notes</a>', page)
        self.assertEqual(ki.inline("[x](javascript:alert(1)) <script>"), "[x](javascript:alert(1)) &lt;script&gt;")
        self.assertEqual(page.count("<dt>Until then</dt>"), 1)

    def test_a_row_starts_with_a_capital_unless_it_starts_with_code(self):
        self.assertEqual([ki.sentence(x) for x in ("all models", "`uv` is old", "[a link](https://x.org) helps", "7 to 12 s", "Qwen4")],
                         ["All models", "`uv` is old", "[A link](https://x.org) helps", "7 to 12 s", "Qwen4"])
        self.assertIn("<dd>A reply with <code>", ki.page_markup(ki.parse(LIST)))

    def test_mistakes_in_the_list_are_named(self):
        for text, said in (("## A\n### No id\n", "needs an id"), ("## A\n### <a id=\"x\"></a>X\n- **Why:** y\n", "line 3"), ("## A\n### <a id=\"x\"></a>X\n- **What happens:** y\n", "x: starts with"),
                           ("## A\n### <a id=\"x\"></a>A <video> tag\n", "line 2: put <video> in backticks"),
                           ("## A\n" + "### <a id=\"x\"></a>X\n- **Affects:** a\n- **What happens:** b\n" * 2, "used twice: x")):
            with self.subTest(said), self.assertRaisesRegex(ValueError, said):
                ki.parse(text)

    def test_both_pages_are_written_between_their_markers_and_check_changes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            for p in ("docs", "site/known-issues"):
                (root / p).mkdir(parents=True)
            (root / "docs/known-issues.md").write_text(LIST, encoding="utf-8")
            full, home = root / "site/known-issues/index.html", root / "site/index.html"
            full.write_text("<main><!-- known-issues:start -->old<!-- known-issues:end --></main>", encoding="utf-8")
            home.write_text("a<!-- known-issues-top:start --><!-- known-issues-top:end -->b", encoding="utf-8")
            self.assertEqual(ki.main(["--check", "--root", d]), 1)
            self.assertIn("old", full.read_text(encoding="utf-8"))
            self.assertEqual(ki.main(["--root", d]), 0)
            self.assertEqual(ki.main(["--check", "--root", d]), 0)
            self.assertNotIn("old", full.read_text(encoding="utf-8"))
            self.assertIn('id="ki-limits-for-now"', full.read_text(encoding="utf-8"))
            self.assertIn('<a href="known-issues/#second">Second</a><p>It waits</p>', home.read_text(encoding="utf-8"))
            home.write_text("no markers", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "one pair of markers"):
                ki.main(["--root", d])


class RealList(unittest.TestCase):
    """docs/known-issues.md itself."""

    def setUp(self):
        groups = ki.parse((ki.ROOT / "docs/known-issues.md").read_text(encoding="utf-8"))
        self.rows = {i["id"]: dict(i["rows"]) for g in groups for i in g["issues"]}

    def test_the_stuck_gpu_clock_has_an_entry(self):
        self.assertIn("slow-gpu-clock", self.rows)
        self.assertIn("hibernate", self.rows["slow-gpu-clock"]["Until then"])

    def test_advice_to_hibernate_says_to_stop_emerald_first(self):
        """The entry lid says not to put the laptop to sleep with a model loaded; no other entry may say otherwise."""
        for key, rows in self.rows.items():
            advice = rows.get("Until then", "")
            if "hibernate" in advice:
                with self.subTest(key):
                    self.assertRegex(advice, r"(?s)Stop Emerald.*hibernate")

    def test_the_filter_for_the_installer_finds_the_entries_about_it(self):
        script = (ki.ROOT / "site/assets/js/known-issues.js").read_text(encoding="utf-8")
        word = re.search(r'if \(/(.+)/i\.test\(.*found\.add\("Installer"\)', script)[1]
        groups = ki.parse((ki.ROOT / "docs/known-issues.md").read_text(encoding="utf-8"))
        titles = {i["id"]: i["title"] for g in groups for i in g["issues"] if "installer" in i["id"]}
        self.assertIn("old-uninstaller", titles)
        self.assertEqual([key for key, title in titles.items() if not re.search(word, f"{title} {self.rows[key]['Affects']}", re.I)], [])

    def test_the_filter_for_cascade_3_leaves_out_what_needs_image_input(self):
        """It reads no pictures, so an entry about "every model that reads images" is not about it."""
        script = (ki.ROOT / "site/assets/js/known-issues.js").read_text(encoding="utf-8")
        images = re.compile(re.search(r"const IMAGE_ONLY = /(.+)/i;", script)[1], re.I)
        left_out = {key for key, rows in self.rows.items() if images.search(rows["Affects"])}
        self.assertLessEqual({"video-holds-others", "pdf-drawings", "deskdive"}, left_out)
        self.assertEqual([key for key in left_out if "Cascade-3" in self.rows[key]["Affects"]], [])

    def test_every_entry_says_what_to_do_until_then(self):
        self.assertEqual([key for key, rows in self.rows.items() if not rows.get("Until then")], [])

    def test_cascade_3_making_up_results_with_thinking_has_an_entry(self):
        self.assertIn("also with its usual thinking", self.rows["cascade3-follow-up"]["Affects"])


if __name__ == "__main__":
    unittest.main()
