"""tools/skipped_tests.py: what the logs of ctest and pytest say about the tests that did nothing."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import skipped_tests as S  # noqa: E402

CTEST = """\
      Start   3: record_event_test
 1/64 Test   #3: record_event_test .................***Skipped   0.16 sec
      Start   7: loader_test
 2/64 Test   #7: loader_test .......................   Passed    0.40 sec
3/3 Test #112: iq_avx2_test .........................***Not Run (Disabled)   0.00 sec

100% tests passed out of 2

The following tests did not run:
	  3 - record_event_test (Skipped)
"""
PYTEST = """\
..s.                                                                     [100%]
=========================== short test summary info ===========================
SKIPPED [2] serve\\tests\\test_lifeline.py:155: Linux
SKIPPED [1] serve\\tests\\test_ids.py: needs a pack: BASALT_X
12 passed, 3 skipped, 1 warning, 4 subtests passed in 3.21s
"""
LIST = """\
# comment

ctest  record_event_test  needs a second graphics card
ctest  iq_avx2_test       x86 only
pytest serve/tests/test_lifeline.py  Linux
pytest serve/tests/test_ids.py       needs a pack
"""


class SkippedTests(unittest.TestCase):
    def run_on(self, *logs, listed=LIST):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "list.txt").write_text(listed, encoding="utf-8")
            names = []
            for i, text in enumerate(logs):
                names.append(str(Path(d) / f"{i}.log"))
                Path(names[-1]).write_text(text, encoding="utf-8")
            out = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", newline="")
            with contextlib.redirect_stdout(out):
                code = S.main([*names, "--list", str(Path(d) / "list.txt")])
            out.flush()
            return code, out.buffer.getvalue().decode()

    def test_listed_skips_are_counted_and_named(self):
        code, out = self.run_on(CTEST, PYTEST)
        self.assertEqual(code, 0, out)
        self.assertIn("ctest:  1 passed, 2 skipped, 0 failed", out)
        self.assertIn("pytest: 12 passed, 3 skipped, 0 failed", out)
        self.assertIn("record_event_test: needs a second graphics card", out)
        self.assertIn("test_lifeline.py: 2 x Linux", out)

    def test_a_skip_that_is_not_listed_fails(self):
        for line in ("ctest  record_event_test", "ctest  iq_avx2_test", "pytest serve/tests/test_ids.py"):
            with self.subTest(line=line):
                code, out = self.run_on(CTEST, PYTEST, listed="\n".join(x for x in LIST.split("\n") if not x.startswith(line)))
                self.assertEqual(code, 1, out)
                self.assertIn(line.split()[1], out.split("SKIPPED AND NOT ON THE LIST:")[1])

    def test_the_same_file_with_another_reason_is_not_listed(self):
        code, out = self.run_on(PYTEST.replace(": Linux", ": the new pack is missing"))
        self.assertEqual(code, 1, out)
        self.assertIn("2 x the new pack is missing", out.split("SKIPPED AND NOT ON THE LIST:")[1])

    def test_failures_fail(self):
        for word in ("***Failed ", "***Timeout ", "***Exception: SegFault", "***Not Run ",
                     "Exit code 0xc0000409***Exception:", "Exit code 0xc0000135***Exception:"):
            code, out = self.run_on(CTEST.replace("   Passed ", word))
            self.assertEqual(code, 1, out)
            self.assertIn("FAILED:\n  loader_test", out)
            self.assertIn("0 passed, 2 skipped, 1 failed", out)
            self.assertNotIn("NOT COMPLETE", out)
        self.assertEqual(self.run_on(PYTEST.replace("12 passed", "1 failed, 11 passed"))[0], 1)
        self.assertEqual(self.run_on(PYTEST.replace("12 passed", "1 error, 11 passed"))[0], 1)

    def test_a_later_log_of_the_same_test_counts(self):
        self.assertEqual(self.run_on(CTEST.replace("   Passed ", "***Failed "), CTEST)[0], 0)

    def test_a_listed_test_that_ran_is_named(self):
        code, out = self.run_on(CTEST.replace("***Skipped", "   Passed"))
        self.assertEqual(code, 0, out)
        self.assertIn("take them off it):\n  record_event_test", out)

    def test_a_log_that_was_cut_off_fails(self):
        for text in (CTEST.split("100% tests")[0], CTEST.replace("out of 2", "out of 5"), PYTEST.split("12 passed")[0], ""):
            code, out = self.run_on(text)
            self.assertEqual(code, 1, out)
            self.assertIn("NOT COMPLETE:", out)

    def test_a_pytest_run_that_was_stopped_fails(self):
        # pytest prints its last line all the same: only the line of exclamation marks says that tests were left out
        for why in ("!!!!!!!! KeyboardInterrupt !!!!!!!!", "! _pytest.outcomes.Exit: the reason of a test that ended the run !",
                    "!!! _pytest.outcomes.Exit: a reason", "!!!!!! stopping after 1 failures !!!!!!",
                    "!!! Interrupted: 1 error during collection !!!",
                    "! xdist.dsession.Interrupted: <WorkerController gw1> received keyboard-interrupt !"):
            with self.subTest(why=why):
                code, out = self.run_on(PYTEST.replace("12 passed", f"{why}\n12 passed"))
                self.assertEqual(code, 1, out)
                self.assertIn(why.strip("! "), out.split("NOT COMPLETE:")[1])

    def test_a_pytest_that_broke_off_fails(self):
        error = "INTERNALERROR> Traceback (most recent call last):\nINTERNALERROR> KeyError: 'x'\n"
        code, out = self.run_on(PYTEST.replace("12 passed", error + "12 passed"))
        self.assertEqual(code, 1, out)
        self.assertEqual(out.split("NOT COMPLETE:")[1].count("pytest broke off with an internal error"), 1, out)

    def test_tests_that_pytest_left_out_fail(self):
        for end in ("12 passed, 3 skipped, 2 deselected in 3.21s", "=== 12 passed, 3 skipped, 2 deselected, 1 warning in 3.21s ==="):
            code, out = self.run_on(PYTEST[:PYTEST.index("12 passed")] + end + "\n")
            self.assertEqual(code, 1, out)
            self.assertIn("2 tests left out (deselected)", out.split("NOT COMPLETE:")[1])
        code, out = self.run_on(PYTEST + "3 deselected in 0.01s\n")
        self.assertEqual(code, 1, out)
        self.assertIn("3 tests left out (deselected)", out)

    def test_pytest_without_rs_fails(self):
        code, out = self.run_on("\n".join(x for x in PYTEST.splitlines() if not x.startswith("SKIPPED")))
        self.assertEqual(code, 1, out)
        self.assertIn("run pytest with -rs", out)

    def test_the_list_of_the_repository_reads(self):
        entries = S.read_list(S.LIST)
        self.assertTrue({"ctest", "pytest"} <= {suite for suite, _, _ in entries})
        self.assertEqual(len(entries), len(set(entries)))
        for suite, name, _ in entries:
            if suite == "pytest":
                self.assertTrue((S.LIST.parents[1] / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
