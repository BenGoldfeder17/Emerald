"""The digest of rows, pictures and clips is hashlib's, whichever library computes it."""
import hashlib
import io
import os
import tempfile
import unittest
from unittest import mock

from serve.util import digest


class Digest(unittest.TestCase):
    CASES = [(), (b"",), (b"a",), (b"\0" * 64,), (b"x" * 55, b"", b"y" * 9), (os.urandom((1 << 20) + 7),), (os.urandom(3000), b"\0fps=4")]

    def test_every_library_gives_the_same(self):
        libraries = {"none": None, "found": digest._lib}
        refuses = mock.Mock()
        refuses.BCryptCreateHash.return_value = 0
        refuses.BCryptHashData.return_value = -1
        libraries["one that fails"] = refuses
        for name, lib in libraries.items():
            for parts in self.CASES:
                with self.subTest(library=name, sizes=[len(p) for p in parts]), mock.patch.object(digest, "_lib", lib):
                    self.assertEqual(digest.sha256(*parts), hashlib.sha256(b"".join(parts)).hexdigest())
        self.assertEqual(refuses.BCryptDestroyHash.call_count, len(self.CASES))

    def test_a_file_is_digested_and_copied_in_blocks(self):
        refuses_late = mock.Mock()                       # the library fails at the second block: the copy starts again
        refuses_late.BCryptCreateHash.return_value = 0
        refuses_late.BCryptHashData.side_effect = lambda _, block, n, flags, seen=[]: seen.append(n) or (len(seen) == 2)
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(digest, "BLOCK", 1000):
            for size in (0, 1, 1000, 3500):
                path, data = os.path.join(folder, "rows"), os.urandom(size)
                with open(path, "wb") as f:
                    f.write(data)
                for lib in (None, digest._lib, refuses_late):
                    with self.subTest(size=size, library=lib), mock.patch.object(digest, "_lib", lib):
                        if lib is refuses_late:
                            lib.BCryptFinishHash.return_value = 1
                        out = io.BytesIO(b"head")
                        out.seek(4)
                        self.assertEqual(digest.file_digest(path, out), (hashlib.sha256(data).hexdigest(), size))
                        self.assertEqual(out.getvalue(), b"head" + data)
                        self.assertEqual(digest.file_digest(path), (hashlib.sha256(data).hexdigest(), size))

    @unittest.skipUnless(os.name == "nt", "Windows' own library")
    def test_windows_has_its_library(self):
        self.assertIsNotNone(digest._lib)


if __name__ == "__main__":
    unittest.main()
