"""An encode command that times out retires the engine: a late reply must never reach the next request."""
from __future__ import annotations

import queue
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from serve.engine.beat import Beat, Wait
from serve.engine.errors import ClientGone, EngineDied
from serve.engine.process import ProcessEngine
from serve.engine.process_run import EngineRun


class ScriptedQueue:
    """The engine's line queue as a script: each get() pops the next scripted behavior.

    A ("empty",) entry raises queue.Empty - the read that finds nothing. A ("line", text)
    entry delivers that line. The commands sent to the engine are recorded, so a test can
    prove a retired engine never receives another one.
    """

    def __init__(self, script):
        self.script, self.commands = list(script), []

    def get(self, timeout=0.0):
        if not self.script:
            raise AssertionError("an unscripted read: the encode loop read past its deadline")
        entry = self.script.pop(0)
        if entry[0] == "empty":
            raise queue.Empty
        return entry[1]


class RetireCase(unittest.TestCase):
    def _engine(self, script) -> tuple[ProcessEngine, ScriptedQueue]:
        lines = ScriptedQueue(script)
        eng = ProcessEngine.__new__(ProcessEngine)
        eng.lines = lines
        eng.ended = False
        eng.silent_note = None
        eng.batch = 0
        eng.stopped = []
        eng.proc = SimpleNamespace(poll=lambda: None,
                                   stdin=SimpleNamespace(write=lines.commands.append, flush=lambda: None,
                                                         close=lambda: None),
                                   terminate=lambda: None, kill=lambda: eng.stopped.append("kill"),
                                   wait=lambda timeout=None: eng.stopped.append("wait"))
        eng.wlock = threading.Lock()
        return eng, lines

    def test_a_timeout_retires_the_engine_and_names_it(self):
        eng, _ = self._engine([("empty",)])
        with self.assertRaises(EngineDied):
            eng._encode("ENC img out", 1, "image", timeout=0.0)
        self.assertTrue(eng.ended)          # retired: alive() is False from here on
        self.assertFalse(eng.alive())
        self.assertIn("timed out", eng.silent_note)
        self.assertEqual(eng.stopped, ["kill", "wait"])   # killed, then waited on: not left holding VRAM

    def test_a_late_reply_never_reaches_the_next_command(self):
        eng, lines = self._engine([("empty",)])
        with self.assertRaises(EngineDied):
            eng._encode("ENC img out", 1, "image", timeout=0.0)
        self.assertTrue(eng.ended)
        lines.script.append(("line", "ENC OK 1 2 2 5"))   # the engine finally speaks, too late
        with self.assertRaises(EngineDied):                # the next command never reads it
            eng._encode("ENC img2 out2", 1, "image", timeout=0.2)
        self.assertEqual(lines.commands, ["ENC img out\n"])   # only the first command: nothing new reached the retired child
        self.assertEqual([e[1] for e in lines.script], ["ENC OK 1 2 2 5"])   # the late line stays unread

    def test_diagnostics_without_a_reply_retire_too(self):
        eng, lines = self._engine([("line", "something")])     # one diagnostic, then no more reads
        clock, get = [0.0], lines.get

        def late(timeout=0.0):                                  # the line comes at t=100
            clock[0] = 100.0
            return get(timeout)
        lines.get = late
        with mock.patch("time.monotonic", lambda: clock[0]):
            with self.assertRaises(EngineDied):
                eng._encode("ENC img out", 1, "image", timeout=1.0)
        self.assertTrue(eng.ended)
        self.assertIn("timed out", eng.silent_note)
        self.assertEqual(lines.script, [])                      # the deadline fired on the read, not on exhaustion
        self.assertIn("wait", eng.stopped)                      # this exit stops the child too


class Moving(RetireCase):
    """An engine that says it moves may take as long as it needs; the limit is for its silence."""

    def encode(self, script):
        """The answer to an encode whose lines come as (second, line); (second, None): nothing until then."""
        eng, lines = self._engine([])
        clock = [0.0]

        def get(timeout=0.0):
            if script and script[0][0] <= clock[0] + timeout:
                clock[0], line = max(clock[0], script[0][0]), script.pop(0)[1]
                return line
            clock[0] += timeout
            raise queue.Empty
        lines.get = get
        with mock.patch("time.monotonic", lambda: clock[0]):
            try:
                return eng._encode("ENCV video out", 1, "video", None), clock[0], eng
            except EngineDied:
                return None, clock[0], eng

    def test_a_video_of_twenty_minutes_is_read_to_its_end(self):
        got, at, eng = self.encode([(s, f"ENC AT {s} 0") for s in range(0, 1200, 250)] + [(1200, "ENC OK 300 2 2 5 0.5")])
        self.assertEqual((got, at, eng.stopped), (["OK 300 2 2 5 0.5"], 1200, []))
        self.assertEqual(eng.batch_progress, 1000)              # the slots that wait for its end do not take it for silence either

    def test_an_engine_that_falls_silent_is_ended(self):
        got, at, eng = self.encode([(1, "ENC AT 1 0"), (200, "ENC AT 2 0"), (400, "BWAIT 1"), (900, "ENC OK 1 1 1 1 0")])
        self.assertIsNone(got)
        self.assertAlmostEqual(at, 500, delta=1)
        self.assertEqual(eng.stopped, ["kill", "wait"])

    def test_an_engine_without_the_line_has_the_time_for_the_whole_command(self):
        got, at, eng = self.encode([(200, "something"), (310, "ENC OK 1 1 1 1 0")])
        self.assertIsNone(got)
        self.assertAlmostEqual(at, 300, delta=1)


class Leaving(RetireCase):
    """The client whose pictures the engine reads leaves: the engine is told to stop, and its answer is read to the end."""

    def encode(self, lines, leaves_at, replies=2, run=None):
        """The commands the engine got while its answer came as `lines`; the client leaves at the look number `leaves_at`."""
        eng, script = self._engine(lines)
        gone, looks, sent = threading.Event(), [], []

        class Looks(Wait):
            LOOK_S = 0.0

            def left(self):
                looks.append(1)
                if len(looks) == leaves_at:
                    gone.set()
                return super().left()
        with Looks(lambda: gone, Beat(time.monotonic() - 60), lambda: sent.append(1)).as_current():
            try:
                self.got = eng._encode("ENC a b c d", replies, "image", None)
            except ClientGone:
                self.got = "gone"
        self.assertEqual((sent, script.script, eng.stopped), ([1], [], []))
        return script.commands

    def test_the_engine_is_told_once_and_answers_that_it_stopped(self):
        lines = [("empty",), ("empty",), ("empty",), ("line", "ENC ERR stopped")]
        self.assertEqual(self.encode(lines, 2), ["ENC a b c d\n", "STOP\n"])
        self.assertEqual(self.got, "gone")

    def test_rows_that_come_all_the_same_are_kept(self):
        # an engine that reads on, or was done already: the pictures are encoded, and the cache takes them
        lines = [("empty",), ("line", "ENC OK 1 2 2 5"), ("line", "ENC OK 3 2 2 5")]
        self.assertEqual(self.encode(lines, 1), ["ENC a b c d\n", "STOP\n"])
        self.assertEqual(self.got, ["OK 1 2 2 5", "OK 3 2 2 5"])

    def test_a_client_that_stays(self):
        self.assertEqual(self.encode([("empty",), ("line", "ENC OK 1 2 2 5")], 99, 1), ["ENC a b c d\n"])
        self.assertEqual(self.got, ["OK 1 2 2 5"])


class OtherEngine(RetireCase):
    def test_an_engine_started_meanwhile_is_neither_read_nor_ended(self):
        # rows a running request sends again are encoded without the turn: the engine may end, and another request start a new one
        for how in ("silent", "ended"):
            with self.subTest(how):
                eng, old = self._engine([])
                fresh = EngineRun(ended=False)
                fresh.proc = SimpleNamespace(poll=lambda: None, kill=lambda: self.fail("the new engine was ended"))
                fresh.lines.put("ENC OK 9 9 9 9")

                def get(timeout=0.0, eng=eng, fresh=fresh, how=how):
                    eng._run = fresh
                    if how == "ended":
                        return None
                    raise queue.Empty
                old.get = get
                with self.assertRaises(EngineDied):
                    eng._encode("ENC img out", 1, "image", timeout=0.0)
                self.assertTrue(eng.alive())
                self.assertEqual((fresh.lines.qsize(), fresh.silent_note), (1, None))
                self.assertEqual(eng.stopped, ["kill", "wait"] if how == "silent" else [])


if __name__ == "__main__":
    unittest.main()
