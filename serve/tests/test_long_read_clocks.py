"""A long prompt read beside a paused reply, over real pipes with a small engine of this test's own: a read that takes
several times the silence allowance ends nothing while it moves, and one that hangs still ends the engine."""
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

from serve.engine.errors import EngineDied
from serve.engine.process import ProcessEngine

SILENCE_S = 0.8
READ_S = 4 * SILENCE_S

# A prompt of up to 9 tokens is a short reply: its first tokens come, then its slot is paused (no line) until a long read
# has ended. A longer prompt reads for READ_S, a PP line every tenth of a second; "hang" stands still halfway, repeating
# its last position for good. Stops (BSTOP) wait in the pipe until the read is over, as they do behind a real one.
CHILD = """
import sys, time
mode, read_s = sys.argv[1], float(sys.argv[2])
def say(s): print(s, flush=True)
say("INFO batch_slots=2"); say("INFO continuous=1"); say("READY 4096 stop")
held, paused = {}, []
for line in sys.stdin:
    f = line.split()
    if f[0] == "QUIT":
        break
    if f[0] == "PROMPTI":
        h = len(held) + 1
        held[h] = len(f[1].split(","))
        say(f"PROMPT {h} {held[h]}")
    elif f[0] == "PMATCH":
        say(f"PMATCH {f[1]} 0:0 0:0")
    elif f[0] == "BGEN":
        slot, n = int(f[1]), held[int(f[-1].lstrip("#"))]
        if n > 9:
            steps = int(read_s / 0.1)
            for i in range(1, steps + 1):
                time.sleep(0.1)
                at = min(i, steps // 2) if mode == "hang" else i
                say(f"PP {at * n // steps} {n} 1 100000.0")
            while mode == "hang":
                time.sleep(0.1)
                say(f"PP {n // 2} {n} 1 100000.0")
        say("T 65"); say(f"DONE 1 {n} 1.0 0.0 length 0 0 0"); say(f"BADM {slot} 1")
        if n > 9:
            say(f"BT {slot} 66"); say(f"BDONE {slot} 2 length 1.0")
            for b in paused:
                say(f"BT {b} 67"); say(f"BDONE {b} 3 length 1.0")
        else:
            say(f"BT {slot} 66"); paused.append(slot)
"""


class LongReadClocks(unittest.TestCase):
    def start(self, mode):
        e = self.engine = ProcessEngine("fake", [], lazy=True)
        e.silence_s = SILENCE_S
        self.addCleanup(e.close)

        def launch(argv, **kw):
            return subprocess.Popen([sys.executable, "-u", "-c", CHILD, mode, str(READ_S)], **kw)
        patch = mock.patch("serve.engine.lifeline.popen", launch)
        patch.start()
        self.addCleanup(patch.stop)
        e.restart(tries=1)

    def ask(self, n, cancel=None):
        """A request of `n` prompt tokens on a thread of its own: its result, filled in as it runs."""
        got = {"tokens": [], "error": None, "second": threading.Event()}

        def run():
            try:
                for t in self.engine.generate(list(range(1, n + 1)), 8, {}, cancel or threading.Event()):
                    if t is not None:
                        got["tokens"].append(int(t))
                    if len(got["tokens"]) == 2:
                        got["second"].set()
            except EngineDied as e:
                got["error"] = e
        got["thread"] = threading.Thread(target=run, daemon=True)
        got["thread"].start()
        return got

    def beside_a_long_read(self, mode, cancel=None):
        self.start(mode)
        short = self.ask(3, cancel)
        self.assertTrue(short["second"].wait(10), short)
        t0 = time.monotonic()
        long = self.ask(64)
        return short, long, t0

    def join(self, *asked):
        for a in asked:
            a["thread"].join(20)
            self.assertFalse(a["thread"].is_alive(), a)

    def test_a_paused_reply_waits_out_a_read_of_several_allowances(self):
        short, long, t0 = self.beside_a_long_read("read")
        self.join(short, long)
        self.assertGreater(time.monotonic() - t0, 3 * SILENCE_S)
        self.assertEqual((short["error"], long["error"]), (None, None))
        self.assertEqual(short["tokens"], [65, 66, 67])
        self.assertEqual(long["tokens"], [65, 66])
        self.assertTrue(self.engine.alive())

    def test_a_reply_stopped_during_the_read_frees_its_slot_after_it(self):
        cancel = threading.Event()
        short, long, _ = self.beside_a_long_read("read", cancel)
        time.sleep(0.3)
        cancel.set()
        self.join(short, long)
        self.assertEqual((short["error"], long["error"]), (None, None))
        self.assertEqual(long["tokens"], [65, 66])
        end = time.monotonic() + 5
        while any(self.engine.slot_busy) and time.monotonic() < end:
            time.sleep(0.02)
        self.assertEqual(self.engine.slot_busy, [False, False])
        self.assertTrue(self.engine.alive())

    def test_a_read_that_stands_still_ends_the_engine(self):
        short, long, t0 = self.beside_a_long_read("hang")
        self.join(short, long)
        self.assertLess(time.monotonic() - t0, READ_S / 2 + SILENCE_S + 3.0)
        self.assertIsInstance(short["error"], EngineDied)
        self.assertIsInstance(long["error"], EngineDied)
        self.assertFalse(self.engine.alive())
        self.assertIn("did not answer in time", str(self.engine.silent_note))


if __name__ == "__main__":
    unittest.main()
