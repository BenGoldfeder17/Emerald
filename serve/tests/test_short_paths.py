"""serve/util/short_paths.py: an error names the file, not the folder it lies in."""
from __future__ import annotations

import re
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from serve.util import short_paths


class Short(unittest.TestCase):
    def setUp(self):
        for name, value in (("HOME", "C:\\Users\\Ann Lee"), ("_folders", [])):
            p = mock.patch.object(short_paths, name, value)
            p.start()
            self.addCleanup(p.stop)
        short_paths.know()

    def check(self, *pairs):
        for text, want in pairs:
            with self.subTest(text=text):
                self.assertEqual(short_paths.short(text), want)
                self.assertEqual(short_paths.short(want), want)        # shortening twice changes nothing

    def test_every_way_a_path_is_written(self):
        self.check(
            ("C:\\Users\\bob\\models\\m.basalt: no such file", "m.basalt: no such file"),
            ("D:\\My Models\\new ones\\m.basalt is not a .basalt file", "m.basalt is not a .basalt file"),
            ("[Errno 2] No such file or directory: 'C:\\\\Users\\\\bob\\\\m.basalt'", "[Errno 2] No such file or directory: 'm.basalt'"),
            ("cannot open \"C:/Users/bob/models/m.basalt\"", "cannot open \"m.basalt\""),
            ("C:\\Users\\bob/models/m.basalt: gone", "m.basalt: gone"),
            ("c:\\a\\one.basalt and D:\\b\\two.basalt", "one.basalt and two.basalt"),
            ("\\\\nas\\share\\models\\m.basalt: denied", "m.basalt: denied"),
            ("'\\\\\\\\nas\\\\share\\\\m.basalt'", "'m.basalt'"),
            ("C:\\Users\\O'Brien\\m.basalt: gone", "m.basalt: gone"),
            ("file:///C:/Users/bob/m.basalt", "file:///m.basalt"),
            ("\\\\?\\C:\\Users\\bob\\m.basalt", "\\\\?\\m.basalt"),
            ("C:\\Users\\ANNLEE~1\\AppData\\Local\\Temp\\x.bin", "x.bin"),
            ("cannot write /tmp/basalt-vision-1a2b3c4d/k.part (errno 28)", "cannot write k.part (errno 28)"),
            ("cannot write /tmp/k.part", "cannot write k.part"),
            ("cannot write /var/tmp/basalt-vision-abcd1234/k.part", "cannot write k.part"),
            ("cannot write /private/tmp/basalt-vision-abcd1234/k.part", "cannot write k.part"),
            ("see https://example.com/tmp/keep.png and /tmp", "see https://example.com/tmp/keep.png and /tmp"),
        )

    def test_the_home_folder(self):
        self.check(
            ("C:/Users/Ann Lee/models/m.basalt: gone", "m.basalt: gone"),          # a space in a path with slashes
            ("c:\\users\\ann lee\\m.basalt", "m.basalt"),
            ("'C:\\\\Users\\\\Ann Lee\\\\m.basalt'", "'m.basalt'"),
            ("C:\\Users\\Ann Lee: access denied", "~: access denied"),
        )

    def test_folders_the_configuration_names(self):
        short_paths.know("D:/My Models/m.basalt", "models/m.basalt", "/m.basalt", "/root/m.basalt", "E:/My Chats", "/srv/big packs/m.basalt", "--kv", "int8", "", None, 4, "m.basalt")
        self.check(
            ("D:/My Models/m.basalt: gone", "m.basalt: gone"),
            ("D:\\My Models\\m.basalt: gone", "m.basalt: gone"),
            ("/srv/big packs/m.basalt: gone", "m.basalt: gone"),
            ("E:/My Chats/one.conv: full", "one.conv: full"),
            ("/root/m.basalt: gone; see /v1/models/x", "m.basalt: gone; see /v1/models/x"),
        )

    def test_no_home(self):
        for home in ("~", "/", ""):
            with mock.patch.object(short_paths, "HOME", home):
                short_paths.know()
                self.check(("a/b ~ /", "a/b ~ /"), ("C:\\a\\b.basalt", "b.basalt"))

    def test_no_temp_folder_can_be_written(self):
        """A full disk or a blocked TEMP: the server names its models' folders all the same, and starts."""
        with mock.patch("tempfile.gettempdir", side_effect=FileNotFoundError(2, "No usable temporary directory found")):
            short_paths.know("D:/My Models/m.basalt")
        self.check(("cannot open D:/My Models/m.basalt", "cannot open m.basalt"), ("/tmp/x.log is full", "x.log is full"))

    def test_what_is_no_path_stays(self):
        self.check(*((t, t) for t in (
            "the GPU is in use by another program: 512 MiB of VRAM free, the model needs 900 (min_free_vram_mib)",
            "see https://example.com/a/b and POST /v1/load or /wake",
            "ERR 3: a/b ratio, 12 GiB/s, 1:2, n/a",
            "the engine stopped unexpectedly (exit code -1073741819)",
            "expected \\d+ or \\w",
            "",
        )))
        self.check(("C:\\a\\m.basalt cannot be read/written", "m.basalt cannot be read/written"),
                   ("C:\\a\\m.basalt needs 12 GiB; use D:\\b\\n.basalt", "m.basalt needs 12 GiB; use n.basalt"))

    def test_a_second_thread_in_the_middle_of_know(self):
        """Two requests fail at the same moment before the server has named its folders: neither meets half a set of patterns."""
        real, calls, texts = re.compile, [], []

        def compile_(*a):
            calls.append(a)
            if len(calls) == 2:                     # know() has made one of its two patterns: what another thread gets here
                texts.append(short_paths.short("C:\\a\\b.basalt"))
            return real(*a)

        with mock.patch.object(short_paths, "_path", None), mock.patch.object(short_paths, "_home", None), \
                mock.patch.object(short_paths, "re", SimpleNamespace(**{**vars(re), "compile": compile_})):
            short_paths.know()
        self.assertEqual(texts, ["b.basalt"])

    def test_an_exception_and_a_long_text(self):
        self.assertEqual(short_paths.short(ValueError("C:\\a\\b.basalt")), "b.basalt")
        started = time.monotonic()
        short_paths.short("C:\\" + "a b" * 40000)
        short_paths.short("C:\\a" * 20000)
        short_paths.short("C:/a b/" * 10000)
        self.assertLess(time.monotonic() - started, 2)


if __name__ == "__main__":
    unittest.main()
