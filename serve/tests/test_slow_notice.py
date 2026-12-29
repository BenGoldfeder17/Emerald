"""The engine says that replies became much slower than they were (INFO slow=...): one line in the console, the fact in
/metrics as long as it holds, and gone with the engine that said it."""
from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.process import ProcessEngine
from serve.engine.slow_notice import SlowConsole, slow_text

FAKE = r'''
import sys
print("INFO engine=fake context=4096", flush=True)
print("READY 4096 stop", flush=True)
n = 0
for raw in sys.stdin:
    if raw.startswith("GEN"):
        n += 1
        print("T 65", flush=True)
        print("INFO slow=clock slow_times=9" if n == 1 else "INFO slow=none" if n == 2 else "INFO slow=later slow_times=2", flush=True)
        print("DONE 1 3 1.0 1.0 length 0 0 0", flush=True)
    elif raw.startswith("QUIT"):
        break
'''

POPEN = subprocess.Popen

# one reply of 40 tokens, with the notice in its middle
FAKE_LONG = r'''
import sys, time
print("INFO engine=fake context=4096", flush=True)
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.startswith("GEN"):
        for i in range(40):
            print("T 65", flush=True)
            if i == 9:
                print("INFO slow=clock slow_times=9", flush=True)
            time.sleep(0.005)
        print("DONE 40 3 1.0 1.0 length 0 0 0", flush=True)
    elif raw.startswith("QUIT"):
        break
'''


class Console(io.StringIO):
    """A console that does something else with the notice than to take it."""

    def __init__(self, do=lambda: None):
        super().__init__()
        self.do = do

    def write(self, s):
        if "slower than after" in s:
            self.do()
        return super().write(s)


class SlowNotice(unittest.TestCase):
    def setUp(self):
        self.start(FAKE, Console())

    def start(self, fake, console):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        script = Path(d.name) / "fake_engine.py"
        script.write_text(fake, encoding="utf-8")
        self.console = console
        for patch in (contextlib.redirect_stdout(self.console), mock.patch.object(
                subprocess, "Popen", lambda cmd, **kw: POPEN([sys.executable, str(script), *cmd[1:]], **kw))):
            patch.__enter__()
            self.addCleanup(patch.__exit__, None, None, None)
        self.engine = ProcessEngine("basalt", [], log=str(Path(d.name) / "engine.log"))
        self.addCleanup(self.engine.close)

    def reply(self, slow):
        """One reply, and the fact it leaves behind."""
        self.assertEqual([t for t in self.engine.generate([1, 2, 3], 4, {}, threading.Event()) if t is not None], [65])
        deadline = time.monotonic() + 10
        while self.engine.info.get("slow") != slow and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertEqual(self.engine.info.get("slow"), slow)

    def lines(self, n):
        """The console's lines about the speed, once there are n of them: they come from a thread of their own."""
        deadline = time.monotonic() + 10
        while len(self.said()) < n and time.monotonic() < deadline:
            time.sleep(0.02)
        return self.said()

    def said(self):
        return [x for x in self.console.getvalue().splitlines() if "slower" in x or "usual speed" in x]

    def test_one_line_when_it_begins_and_one_when_it_ends(self):
        self.assertNotIn("slow", self.engine.info)
        self.reply("clock")
        self.assertEqual(self.engine.info["slow_times"], 9)
        self.assertEqual(len(self.lines(1)), 1)
        said = self.said()[0]
        self.assertTrue(said.startswith("[server] warning: replies are about 9 times slower than after the start, probably "), said)
        # what costs least comes first, and hibernating last
        order = [said.index(x) for x in ("Close other programs", "wait a minute", "save your work", "Stop Emerald", "hibernate")]
        self.assertEqual(order, sorted(order))
        self.reply("none")
        self.assertEqual(self.lines(2)[1:], ["[server] replies run at their usual speed again"])
        self.reply("later")                         # a newer engine's cause: kept as a fact, nothing said
        time.sleep(0.1)
        self.assertEqual(len(self.said()), 2)

    def test_a_restarted_engine_is_not_slow(self):
        self.reply("clock")
        self.engine.restart()
        self.assertNotIn("slow", self.engine.info)
        self.assertNotIn("slow_times", self.engine.info)
        self.assertEqual(self.engine.info["engine"], "fake")

    def test_a_fact_without_its_figure_says_nothing(self):
        self.assertIsNone(slow_text({"slow": "clock"}))
        self.assertIsNone(slow_text({"slow_times": 3}))

    def test_a_console_that_does_not_take_the_line_holds_no_reply_up(self):
        taken = threading.Event()                   # text is marked in its window: it takes nothing until that ends
        self.addCleanup(taken.set)
        self.start(FAKE_LONG, Console(lambda: taken.wait(20)))
        got, t0 = [], time.monotonic()
        for t in self.engine.generate([1, 2, 3], 40, {}, threading.Event()):
            if t is not None:
                got.append(t)
        self.assertEqual(len(got), 40)
        self.assertLess(time.monotonic() - t0, 10)
        self.assertFalse(taken.is_set())
        self.assertEqual(self.engine.info["slow"], "clock")
        self.assertEqual(self.said(), [])
        taken.set()
        self.assertEqual(len(self.lines(1)), 1)

    def test_a_console_that_fails_ends_no_reply(self):
        for error in (OSError(28, "No space left on device"), ValueError("I/O operation on closed file")):
            with self.subTest(error=error):
                failed = threading.Event()

                def fail(error=error):
                    failed.set()
                    raise error
                self.start(FAKE_LONG, Console(fail))
                got = [t for t in self.engine.generate([1, 2, 3], 40, {}, threading.Event()) if t is not None]
                self.assertEqual(len(got), 40)
                self.assertTrue(failed.wait(10))
                self.assertTrue(self.engine.alive())


class HowOften(unittest.TestCase):
    """A clock that sticks and recovers again and again does not fill the console."""
    SLOW, WELL = {"slow": "clock", "slow_times": 9}, {"slow": "none"}

    def console(self, quiet_s):
        out = io.StringIO()
        c = SlowConsole(quiet_s)
        self.addCleanup(c.close)
        redirect = contextlib.redirect_stdout(out)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

        def feed(facts, n):
            c.feed(facts)
            deadline = time.monotonic() + 5
            while len(out.getvalue().splitlines()) < n and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.05)
            self.assertEqual(len(out.getvalue().splitlines()), n, out.getvalue())
        return c, feed, out

    def test_a_second_warning_waits(self):
        c, feed, _ = self.console(600)
        feed(self.SLOW, 1)
        feed(self.WELL, 2)
        for _ in range(5):
            feed(self.SLOW, 2)
            feed(self.WELL, 2)

    def test_a_clock_that_stays_stuck_is_said_after_the_wait(self):
        c, feed, out = self.console(3.0)
        feed(self.SLOW, 1)
        feed(self.WELL, 2)
        c.feed(self.SLOW)
        time.sleep(0.1)
        self.assertEqual(len(out.getvalue().splitlines()), 2)
        feed(self.SLOW, 3)                          # the console's last word is not that all is well
        self.assertIn("slower", out.getvalue().splitlines()[2])
        feed(self.WELL, 4)

    def test_nothing_of_an_engine_that_ended(self):
        c, feed, out = self.console(1.5)
        feed(self.SLOW, 1)
        feed(self.WELL, 2)
        c.feed(self.SLOW)
        c.close()
        time.sleep(1.8)
        self.assertEqual(len(out.getvalue().splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
