"""A request that waits for a free slot says so to its client: all slots can stay busy for a whole long prompt read, and a
client with an idle limit on its stream would otherwise leave. Fake clock and fake waits: no sleeps."""
import os
import queue
import sys
import threading
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from serve.engine.process import ProcessEngine  # noqa: E402
from serve.engine.slots import AdmissionQueue  # noqa: E402


class FakeClock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


class SlotWaitKeepAliveTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.on_wait = lambda: None                     # what else happens while the request waits
        e = self.eng = ProcessEngine("missing-executable", [], lazy=True)
        e.ctl, e.slot_cv, e.admission = threading.Lock(), threading.Condition(), AdmissionQueue()
        e.batch, e.gen, e.max_context, e.silence_s = 1, 1, 4096, 300.0
        e.info = {"continuous": 1}
        e.slot_busy, e.slot_held, e.slot_epoch = [True], [0], [0]
        e.slot_used, e.slot_order, e.slot_owner, e.slot_thread = [0.0], [0], {}, [None]
        e.slot_q = [queue.Queue()]
        e.slot_ends = e.waiting = e.ctl_epoch = 0
        e.wait_lens, e._yielded = [], None
        e.last = None
        e.sent = []
        e.alive = lambda: True
        e._meet = lambda handle, born: ([0], set())
        e._send = self.send

        e.slot_cv.wait = self.wait
        self.wake_after = float("inf")                  # another request's slot business wakes the wait this often
        self.quiet_since = self.clock.now               # when the client last heard something

    def wait(self, timeout=None):
        self.clock.now += min(timeout, self.wake_after)
        self.on_wait()
        if self.clock.now - self.quiet_since > 60.0:
            raise AssertionError("the client heard nothing for a minute")
        return False

    def send(self, line, **kw):
        self.eng.sent.append(line)
        if line.startswith("BGEN "):
            self.eng.lines.put("T 65")
            self.eng.lines.put("DONE 1 3 1.0 0.0 length 0 0 0")
            self.eng.lines.put("BADM 0 0")

    def run_request(self, cancel):
        return self.eng._generate_batched([1, 2, 3], {"handle": 1, "gen": 1}, 3, 4, {}, cancel, None, None, None)

    def test_a_request_waiting_for_a_slot_beats_every_ten_seconds(self):
        gen = self.run_request(threading.Event())
        waits = []
        self.on_wait = lambda: waits.append(self.clock.now)
        with mock.patch("time.monotonic", self.clock):
            for _ in range(5):
                self.assertIsNone(next(gen))
                self.assertLessEqual(self.clock.now - self.quiet_since, 10.0)
                self.quiet_since = self.clock.now
                self.assertTrue(self.eng.slot_cv.acquire(blocking=False), "the beat must not hold the slots' lock")
                self.eng.slot_cv.release()
                self.assertEqual(len(self.eng.admission), 1, "the beat must keep the request's place in the line")
            self.eng.slot_busy[0] = False
            self.assertEqual([x for x in gen if x is not None], [65])
        self.assertEqual(len(waits), 5)
        self.assertEqual(len(self.eng.admission), 0)
        self.assertFalse(self.eng.ctl.locked())

    def test_a_wake_before_the_ten_seconds_does_not_restart_them(self):
        self.wake_after = 3.0
        gen = self.run_request(threading.Event())
        with mock.patch("time.monotonic", self.clock):
            before = self.clock.now
            self.assertIsNone(next(gen))
            self.assertAlmostEqual(self.clock.now - before, 10.0)
            gen.close()
        self.assertEqual(len(self.eng.admission), 0)

    def test_a_client_that_left_ends_the_wait(self):
        cancel = threading.Event()
        self.on_wait = cancel.set
        with mock.patch("time.monotonic", self.clock):
            self.assertEqual(list(self.run_request(cancel)), [])
        self.assertEqual(len(self.eng.admission), 0)
        self.assertFalse(any(x.startswith("BGEN") for x in self.eng.sent))


if __name__ == "__main__":
    unittest.main()
