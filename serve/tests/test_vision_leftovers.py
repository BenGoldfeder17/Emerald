"""The work folders that a server which was ended by force leaves in the temp folder: the next start removes them, and
touches nothing that is alive, too young or not made by a server."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from serve.engine import workdir  # noqa: E402
from serve.engine.vision import EngineVision, Vision  # noqa: E402

# a server's life as far as its pictures go: clean up behind earlier ones, make the folder, put a picture in it, wait
CHILD = """
import sys
from serve.engine import workdir
from serve.engine.vision import EngineVision
workdir.sweep()
v = EngineVision({})
(v.dir / "picture.sve").write_bytes(b"e" * (1 << 20))
print(v.dir, flush=True)
sys.stdin.read()
"""
DAY = 86400


@unittest.skipUnless(os.name == "nt", "the lock rests on Windows' file sharing")
class Leftovers(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(d.cleanup)
        self.temp = Path(d.name) / "temp"            # the servers' temp folder, never the user's own
        self.temp.mkdir()
        self.beside = Path(d.name) / "beside"
        self.beside.mkdir()

    def server(self):
        """A child process that lives like a server; its pid and its folder."""
        env = {**os.environ, "TEMP": str(self.temp), "TMP": str(self.temp), "PYTHONDONTWRITEBYTECODE": "1"}
        env.pop("TMPDIR", None)
        p = subprocess.Popen([sys.executable, "-c", CHILD], cwd=ROOT, env=env, stdin=subprocess.PIPE, text=True,
                             stdout=subprocess.PIPE)
        self.addCleanup(self.end, p)
        folder = Path(p.stdout.readline().strip())
        self.assertEqual(folder.parent.resolve(), self.temp.resolve())
        return p, folder

    def end(self, p):
        """As stop-emerald.ps1 ends a server: at once, children included."""
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
        p.wait(timeout=30)
        p.stdin.close()
        p.stdout.close()

    def made(self, name="basalt-vision-abcd_123", files=("a.sve",), lock=True, age_days=0.0):
        d = self.temp / name
        d.mkdir()
        for f in (*files, *([workdir.LOCK] if lock else [])):
            (d / f).write_bytes(b"x" * 1000)
        when = time.time() - age_days * DAY
        for p in (*d.iterdir(), d):
            os.utime(p, (when, when))
        return d

    def link(self, at, to):
        subprocess.run(["cmd", "/d", "/c", "mklink", "/J", str(at), str(to)], check=True, capture_output=True)

    def test_a_server_ended_by_force_is_cleaned_up_by_the_next_and_a_living_one_is_left(self):
        alive, alive_dir = self.server()
        killed, killed_dir = self.server()
        self.end(killed)
        self.assertTrue((killed_dir / "picture.sve").is_file())          # nobody ran its close()
        _, third_dir = self.server()                                     # the next start
        self.assertFalse(killed_dir.exists())
        self.assertTrue((alive_dir / "picture.sve").is_file())
        self.assertTrue((third_dir / "picture.sve").is_file())
        self.assertIsNone(alive.poll())

    def test_what_was_removed_is_counted(self):
        for name in ("basalt-vision-aaaaaaaa", "basalt-vision-bbbbbbbb"):
            self.made(name, files=("a.sve", "b.img", "req-1.sve"))
        self.assertEqual(workdir.sweep(self.temp), (2, 6000))
        self.assertEqual(list(self.temp.iterdir()), [])
        self.assertEqual(workdir.sweep(self.temp), (0, 0))
        self.assertEqual(workdir.sweep(self.temp / "gone"), (0, 0))

    def test_a_folder_of_an_older_version_goes_after_three_days_without_a_write(self):
        old = self.made("basalt-vision-old00000", lock=False, age_days=3.1)
        young = self.made("basalt-vision-young000", lock=False, age_days=2.9)
        written = self.made("basalt-vision-written0", lock=False, age_days=9)
        os.utime(written / "a.sve", None)                                # the folder is old, a file in it is not
        ahead = self.made("basalt-vision-ahead000", lock=False, age_days=-30)
        empty = self.made("basalt-vision-empty000", files=(), lock=False, age_days=4)
        self.assertEqual(workdir.sweep(self.temp)[0], 2)
        self.assertEqual([p.exists() for p in (old, young, written, ahead, empty)], [False, True, True, True, False])

    def test_only_names_a_server_makes(self):
        names = ["basalt-vision-", "basalt-vision-abc", "basalt-vision-abcdefghi", "basalt-vision-test-abcd1234",
                 "basalt-vision-ABCDEFGH", "basalt-visionabcdefgh", "x-basalt-vision-abcdefgh", "basalt-vision-abcd.123"]
        kept = [self.made(n, age_days=30) for n in names]
        (self.temp / "basalt-vision-aaaaaaaa").write_bytes(b"a file")
        self.assertEqual(workdir.sweep(self.temp), (0, 0))
        self.assertTrue(all((d / "a.sve").is_file() for d in kept))
        self.assertTrue((self.temp / "basalt-vision-aaaaaaaa").is_file())

    def test_a_folder_with_a_file_that_no_server_makes_is_somebody_elses(self):
        # "pictures" has eight letters as well: a user's own folder, whatever else is in it
        mine = self.made("basalt-vision-pictures", files=("family.jpg", "notes.docx"), lock=False, age_days=10)
        mixed = self.made("basalt-vision-examples", files=("a.sve", "family.jpg"), age_days=10)
        odd = self.made("basalt-vision-odd00000", files=("sve", "a.sve.txt"), lock=False, age_days=10)
        servers = self.made("basalt-vision-server00", files=("a.sve", "a-1.img", "a-1.part", "v-a-1.vid", "req-1.sve"), age_days=10)
        self.assertEqual(workdir.sweep(self.temp), (1, 5000))
        self.assertFalse(servers.exists())
        self.assertEqual(sorted(p.name for d in (mine, mixed, odd) for p in d.iterdir()),
                         sorted(["family.jpg", "notes.docx", "a.sve", "family.jpg", workdir.LOCK, "sve", "a.sve.txt"]))

    def test_links_are_never_followed(self):
        for name in ("a.sve", workdir.LOCK):
            (self.beside / name).write_bytes(b"not a server's")
            os.utime(self.beside / name, (1e9, 1e9))
        os.utime(self.beside, (1e9, 1e9))
        self.link(self.temp / "basalt-vision-junction", self.beside)     # the folder itself is a junction
        holds = self.made("basalt-vision-holds000", age_days=30)         # and one that has a junction in it
        self.link(holds / "inner", self.beside)
        deep = self.made("basalt-vision-deep0000", age_days=30)          # a server makes no folder in its folder
        (deep / "sub").mkdir()
        self.assertEqual(workdir.sweep(self.temp), (0, 0))
        self.assertEqual(sorted(p.name for p in self.beside.iterdir()), sorted(["a.sve", workdir.LOCK]))
        self.assertTrue((holds / "a.sve").is_file() and (deep / "a.sve").is_file())

    def test_a_folder_that_cannot_be_emptied_keeps_its_lock_file_for_the_next_start(self):
        d = self.made(files=("a.sve", "b.sve"))
        with open(d / "a.sve", "rb"):                                    # an encoder that has not quite ended
            self.assertEqual(workdir.sweep(self.temp)[0], 0)
            self.assertEqual(sorted(p.name for p in d.iterdir()), sorted(["a.sve", workdir.LOCK]))
        self.assertEqual(workdir.sweep(self.temp), (1, 1000))            # b.sve went before
        self.assertFalse(d.exists())

    def test_two_cleaners_at_once(self):
        d = self.made()
        claim = workdir._claim(d / workdir.LOCK)                         # another start is emptying it
        try:
            self.assertEqual(workdir.sweep(self.temp), (0, 0))
            self.assertTrue((d / "a.sve").is_file())
        finally:
            workdir._let_go(claim)
        self.assertEqual(workdir.sweep(self.temp)[0], 1)

    def test_the_line_in_the_log(self):
        self.made()
        with mock.patch.object(workdir.tempfile, "gettempdir", return_value=str(self.temp)), \
                mock.patch("builtins.print") as out:
            workdir.sweep_and_say()
            workdir.sweep_and_say()                                      # nothing left: nothing to say
        self.assertEqual(out.call_count, 1)
        self.assertRegex(out.call_args.args[0], r"^\[server\] images +removed 1 folder .*0\.0 MiB")

    def test_a_start_that_cannot_clean_up_still_starts(self):
        with mock.patch.object(workdir, "sweep", side_effect=RuntimeError("no")), mock.patch("builtins.print") as out:
            workdir.sweep_and_say()
        self.assertEqual(out.call_count, 1)

    # ---- the folder of a living server
    def vision(self, make=lambda: EngineVision({})):
        with mock.patch.object(workdir.tempfile, "tempdir", str(self.temp)):
            v = make()
        self.addCleanup(v.close)
        return v

    def test_both_encoders_hold_their_folder_and_leave_nothing_at_a_clean_stop(self):
        for make in (lambda: EngineVision({}),
                     lambda: Vision({"vision_bin": "basalt-vision", "model": "m.basalt"}, start=False)):
            v = self.vision(make)
            (v.dir / "k.sve").write_bytes(b"e")
            v.unload()                                                   # a change of model
            v.restart = lambda: None
            self.assertEqual(workdir.sweep(self.temp), (0, 0))
            self.assertTrue((v.dir / "k.sve").is_file())
            v.close()
            self.assertEqual(list(self.temp.iterdir()), [])
            v.close()

    def test_a_folder_made_again_is_held_too(self):
        v = self.vision()
        first = v.dir
        shutil.rmtree(first, ignore_errors=True)                         # a cleaning program: Windows keeps the lock file
        self.assertEqual([p.name for p in first.iterdir()], [workdir.LOCK])
        self.assertEqual(v._ensure_workdir(), first)
        v._workdir_held.close()                                          # and if the folder goes all the same
        shutil.rmtree(first)
        with mock.patch.object(workdir.tempfile, "tempdir", str(self.temp)):
            second = v._ensure_workdir()
        self.assertNotEqual(second, first)
        self.assertEqual(workdir.sweep(self.temp), (0, 0))
        self.assertTrue(second.is_dir())
        v.close()
        self.assertEqual(list(self.temp.iterdir()), [])

    def test_a_clean_stop_that_cannot_delete_everything_leaves_it_to_the_next_start(self):
        v = self.vision()
        (v.dir / "k.sve").write_bytes(b"e")
        with open(v.dir / "k.sve", "rb"):
            v.close()
        self.assertTrue((v.dir / workdir.LOCK).is_file())
        self.assertEqual(workdir.sweep(self.temp), (1, 1))


if __name__ == "__main__":
    unittest.main()
