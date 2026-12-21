"""tools/third_party/rust_notices.py: the parts that need no cargo, and the notices file it wrote for deskdive.exe."""
from __future__ import annotations

import re
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rust_notices as N  # noqa: E402

PAGE = '''<h2 id="longer-version">Longer version</h2><p>Dual-licensed.</p><div><b>File/Directory:</b> <code>x.rs</code></div>
<h2 id="out-of-tree-dependencies">Out</h2><h3>&#128230; one-1.0.0</h3><p><b>Authors:</b> A &#60;a@b&#62;</p>
<p><b>License:</b> MIT</p><pre>MIT &#34;text&#34;</pre><h3>&#128230; two-2.0.0</h3><p><b>Authors:</b> B</p><p><b>License:</b> ISC</p>'''


class RustNoticesTest(unittest.TestCase):
    def test_texts_that_differ_in_white_space_are_one(self):
        t = N.Texts()
        self.assertEqual([t.add("a  b\r\nc\r\n", "x"), t.add("other", "x"), t.add("a b c", "y"), t.add("a b c", "y")], [1, 2, 1, 1])
        self.assertEqual(t.items[0], ("a  b\nc", ["x", "y"]))

    def test_standard_library_page(self):
        t = N.Texts()
        lines, crates = N.standard_library(PAGE, t)
        self.assertEqual(crates, {"one-1.0.0", "two-2.0.0"})
        self.assertEqual(t.items[0][0], 'MIT "text"')
        text = "\n".join(lines)
        self.assertIn("one-1.0.0  MIT  [1]", text)
        self.assertIn("two-2.0.0  ISC  no licence file; authors: B", text)
        self.assertIn("File/Directory: x.rs", text)

    def test_exe_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "p.exe"
            commit = "0123456789" * 4
            exe.write_bytes(rb"\0/rustc/" + commit.encode() + rb"\library\0C:\reg\aa-1.2.3\src\lib.rs\0C:\reg\std-9.0.0\src\l.rs\0")
            self.assertIn("2 crates", N.check_exe(exe, {"aa-1.2.3"}, {"std-9.0.0"}, commit))
            with self.assertRaisesRegex(SystemExit, "aa-1.2.3"):
                N.check_exe(exe, {"aa-1.2.4"}, {"std-9.0.0"}, commit)
            with self.assertRaisesRegex(SystemExit, "another version"):
                N.check_exe(exe, {"aa-1.2.3"}, {"std-9.0.0"}, "f" * 40)

    def test_nested_licence_files_are_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            for n in ("LICENSE-MIT", "src/license.rs", "third_party/fiat/LICENSE", "COPYING", "src/lib.rs", "NOTICE.txt"):
                p = Path(tmp) / n
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(n)
            self.assertEqual([p.relative_to(tmp).as_posix() for p in N.licence_files(Path(tmp))],
                             ["COPYING", "LICENSE-MIT", "NOTICE.txt", "third_party/fiat/LICENSE"])

    def test_every_number_in_the_file_for_deskdive_has_its_text(self):
        text = (HERE.parents[1] / "THIRD_PARTY_LICENSES.deskdive.txt").read_text(encoding="utf-8")
        lists, _, texts = text.partition("\nPart 4. The texts\n")
        used = {int(n) for m in re.findall(r"\[(\d+(?:, \d+)*)\]", lists) for n in m.split(", ")}
        have = [int(n) for n in re.findall(r"^\[(\d+)\] used by: ", texts, re.M)]
        self.assertEqual(have, list(range(1, len(have) + 1)))
        self.assertEqual(used, set(have))
        for crate in ("ring-0.17.14", "tiny-skia-0.12.0", "harfrust-0.5.2", "dasp_sample-0.11.0"):
            self.assertRegex(lists, rf"\n  {re.escape(crate)}  .*\[\d")


if __name__ == "__main__":
    unittest.main()
