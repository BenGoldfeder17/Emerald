"""Requests that outlive a crashed engine leave its replacement alone, and none waits for a slot nobody frees any more.
Real pipes, a scripted engine, no model."""
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

from serve.engine import process_batch
from serve.engine.errors import EngineDied, EngineStartError
from serve.engine.process import ProcessEngine

# GEN and `BGEN 1 8` read a prompt that says how far it is twice, and end with the engine; `BGEN 1 7` gives way as the
# engine ends; `BGEN 1 6` finds no room; `BGEN 0` runs in its slot and never ends.
CHILD = """
import sys
for line in sys.argv[1:]:
    print(line, flush=True)
for line in sys.stdin:
    if line == "QUIT\\n":
        break
    if line == "STATS\\n":
        print("TRACE online", flush=True)
    elif line.startswith("PROMPTI "):
        print("PROMPT 1 1", flush=True)
    elif line.startswith("PMATCH "):
        print("PMATCH 1 0:0 0:0", flush=True)
    elif line.startswith("PFREE "):
        pass
    elif line.startswith(("GEN ", "BGEN 1 8 ")):
        print("PP 2 8 1 100")
        print("PP 4 8 1 100", flush=True)
        sys.exit(1)
    elif line.startswith("BGEN 1 7 "):
        print("PP 2 8 1 100")
        print("YIELDED 1 3", flush=True)
        sys.exit(1)
    elif line.startswith("BGEN 1 6 "):
        print("BWAIT 1", flush=True)
    elif line.startswith("BGEN 0 "):
        print("DONE 0 1 1 0 length")
        print("BADM 0 2")
        print("BT 0 7 8", flush=True)
    else:
        print("TRACE " + line.strip(), flush=True)
"""


class Clock:
    """The time as process_batch sees it: `skip` lets its beats come without waiting for them."""

    def __init__(self):
        self.skip = 0.0

    def monotonic(self):
        return time.monotonic() + self.skip

    time = staticmethod(time.time)


class RestartOwnership(unittest.TestCase):
    def setUp(self):
        self.engine = ProcessEngine("fake", [], lazy=True)
        self.addCleanup(self.engine.close)
        self.engine.silence_s = 5.0
        self.children = []

        def launch(argv, **kw):
            child = subprocess.Popen([sys.executable, "-u", "-c", CHILD, *self.headers], **kw)
            self.children.append(child)
            return child

        self.clock = Clock()
        for patch in (mock.patch("serve.engine.lifeline.popen", launch), mock.patch.object(process_batch, "time", self.clock)):
            patch.start()
            self.addCleanup(patch.stop)

    def start(self, info):
        self.headers = ["INFO " + info, "READY 4096 stop"]
        self.engine.restart(tries=1)
        self.assertEqual(self.engine.trace_q.get(timeout=5), "TRACE online\n")

    def until(self, met, what):
        end = time.monotonic() + 10
        while not met():
            self.assertLess(time.monotonic(), end, what)
            time.sleep(0.01)

    def crash(self):
        child = self.children[-1]
        child.kill()
        child.wait(5)
        self.engine.pump.join(5)

    def failed_restart(self, failure):
        if failure == "handshake":                  # the engine ends before it has slots: those of the old one stay
            self.headers = ["READY invalid"]
            with self.assertRaises(EngineStartError):
                self.engine.restart(tries=1)
            return
        start = threading.Thread.start

        def fail_reader(thread):                    # it has them, and fewer than before, but never runs
            if thread.name == "read_output":
                raise RuntimeError("cannot start reader")
            start(thread)

        self.headers = ["INFO batch_slots=1 continuous=1", "READY 4096 stop"]
        with mock.patch.object(threading.Thread, "start", fail_reader), self.assertRaises(RuntimeError):
            self.engine.restart(tries=1)

    def waiter(self, max_new):
        """A request in a thread of its own: (thread, what it ended with)."""
        ended = []

        def run():
            try:
                ended.append([t for t in self.engine.generate([2], max_new, {}, self.cancel) if t is not None])
            except BaseException as e:
                ended.append(e)

        self.cancel = threading.Event()
        self.addCleanup(self.cancel.set)
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread, ended

    def end_with_the_engine(self, failure, first, thread, ended):
        e = self.engine
        self.crash()
        generation = e.gen
        self.failed_restart(failure)
        self.assertEqual(e.gen, generation)
        with self.assertRaises(EngineDied):
            next(first)
        self.clock.skip = 11.0                      # the waiting request's next beat
        with e.slot_cv:
            e.slot_cv.notify_all()
        thread.join(5)
        self.assertFalse(thread.is_alive(), "the request waits for a slot of an engine that is gone")
        self.assertIsInstance(ended[0], EngineDied, ended)
        self.assertFalse(e.ctl.locked())
        self.assertEqual((len(e.admission), e.admission.room, e.waiting, e.admitting), (0, [], 0, 0))

    def test_a_request_waiting_for_a_slot_ends_when_the_engine_does_not_come_back(self):
        e = self.engine
        for failure, slots in (("handshake", 1), ("reader", 2)):
            with self.subTest(failure=failure):
                self.clock.skip = 0.0
                self.start(f"batch_slots={slots} continuous=1")
                running = [e.generate([1], 3, {}, threading.Event())]
                self.assertEqual(next(t for t in running[0] if t is not None), 7)
                if slots == 2:                      # the other slot runs too, for a request this test does not have
                    with e.slot_cv:
                        e.slot_busy[1] = True
                thread, ended = self.waiter(3)
                self.until(lambda: len(e.admission) == 1 and not e.ctl.locked(), "the request did not reach the line")
                self.end_with_the_engine(failure, running[0], thread, ended)

    def test_a_request_waiting_for_room_ends_when_the_engine_does_not_come_back(self):
        e = self.engine
        self.start("batch_slots=2 continuous=1")
        first = e.generate([1], 3, {}, threading.Event())
        self.assertEqual(next(t for t in first if t is not None), 7)
        thread, ended = self.waiter(6)
        self.until(lambda: e.admission.room and not e.ctl.locked(), "the request did not wait for room")
        self.end_with_the_engine("handshake", first, thread, ended)

    def test_a_read_that_gave_way_as_the_engine_ended_is_forgotten(self):
        e = self.engine
        self.start("batch_slots=2 continuous=1")
        old = e.generate(list(range(8)), 7, {}, threading.Event())
        with mock.patch.object(e, "pick_slot", return_value=1):
            for item in old:                        # paused after the read's progress, with YIELDED behind it
                if e.progress is not None:
                    break
        self.assertEqual(self.children[-1].wait(timeout=5), 1)
        e.pump.join(5)
        self.start("batch_slots=2 continuous=1")
        with self.assertRaises(EngineDied):
            next(old)
        self.assertIsNone(e._yielded, "the next request would take the old read for its own")
        self.assertFalse(e.ctl.locked())
        new = e.generate([1], 3, {}, threading.Event())
        epoch = list(e.slot_epoch)
        self.assertEqual(next(t for t in new if t is not None), 7)
        self.assertEqual(e.slot_epoch, [epoch[0] + 1, epoch[1]])    # one admission, nothing else
        with e.slot_cv:
            e.slot_q[0].put("BDONE 0 2 cancel\n")
        new.close()

    def test_an_old_read_asks_nothing_of_the_replacement(self):
        e = self.engine
        for mode in ("", " continuous=1"):
            with self.subTest(mode=mode or "solo"):
                self.start("batch_slots=2" + mode)
                old = e.generate(list(range(8)), 8, {}, threading.Event())
                with mock.patch.object(e, "pick_slot", return_value=1):
                    for item in old:                # paused after the first progress line, the second is behind it
                        if e.progress is not None:
                            break
                self.assertEqual(self.children[-1].wait(timeout=5), 1)
                e.pump.join(5)
                self.start("batch_slots=1" + mode)
                with mock.patch.object(e, "_shorter_waiting", return_value=True), \
                        mock.patch.object(e, "claim_slot", side_effect=AssertionError("claimed a slot of the replacement")):
                    with self.assertRaises(EngineDied):
                        while True:
                            next(old)
                e._send("ping")
                self.assertEqual(e.trace_q.get(timeout=5), "TRACE ping\n")
                self.assertEqual((e.slot_busy, e._yielded, e.ctl.locked()), ([False], None, False))


if __name__ == "__main__":
    unittest.main()
