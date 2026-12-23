"""The display request the server holds while an engine starts or ends (serve/util/awake.py): from before the engine
process exists until its own request takes over, and past its end until the driver has the GPU memory back."""
from __future__ import annotations

import ctypes
import sys
import threading
import time
import unittest
from unittest import mock

from serve.engine.errors import EngineStartError
from serve.engine.process import ProcessEngine
from serve.util import awake


class Recorder:
    """Stands for the operating system's request: how often it was asked for, and whether it is held now."""

    def __init__(self, grant=True):
        self.grant, self.asked, self.held = grant, 0, 0
        self.lock = threading.Lock()

    def acquire(self):
        with self.lock:
            self.asked += 1
            if not self.grant:
                return None
            self.held += 1
        return self.release

    def release(self):
        with self.lock:
            self.held -= 1


class Holding(unittest.TestCase):
    def until(self, want, seconds=5):
        end = time.monotonic() + seconds
        while not want() and time.monotonic() < end:
            time.sleep(0.01)
        self.assertTrue(want())

    def test_held_inside_and_given_back_after_the_linger(self):
        rec = Recorder()
        hold = awake.DisplayHold(rec.acquire, linger_s=0.3)
        with hold.held():
            self.assertEqual(rec.held, 1)
        self.assertEqual(rec.held, 1)                   # the GPU memory of an ended process may still be on its way out
        self.until(lambda: rec.held == 0)
        self.assertEqual(rec.asked, 1)

    def test_two_holds_share_one_request_and_a_new_one_keeps_it_past_the_first_s_linger(self):
        rec = Recorder()
        hold = awake.DisplayHold(rec.acquire, linger_s=0.2)
        with hold.held():
            with hold.held():
                pass
            time.sleep(0.4)
            self.assertEqual(rec.held, 1)               # the inner end does not end the outer hold
        with hold.held():                               # a swap: one engine ends, the next starts
            time.sleep(0.4)
            self.assertEqual(rec.held, 1)
        self.assertEqual(rec.asked, 1)
        self.until(lambda: rec.held == 0)

    def test_an_error_inside_gives_it_back_and_a_refusal_changes_nothing(self):
        rec = Recorder()
        hold = awake.DisplayHold(rec.acquire, linger_s=0.0)
        with self.assertRaises(KeyError):
            with hold.held():
                raise KeyError("x")
        self.until(lambda: rec.held == 0)
        refused = Recorder(grant=False)
        with awake.DisplayHold(refused.acquire, linger_s=0.0).held():
            pass
        self.assertEqual((refused.asked, refused.held), (1, 0))

    @unittest.skipUnless(awake.SHARED_MEMORY_WINDOWS, "Windows on Arm's power requests")
    def test_windows_grants_the_request_and_its_handle_goes_again(self):
        def handles():
            n = ctypes.c_ulong()
            k = ctypes.WinDLL("kernel32")
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.GetProcessHandleCount.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
            self.assertTrue(k.GetProcessHandleCount(k.GetCurrentProcess(), ctypes.byref(n)))
            return n.value
        awake.display_request()()               # what the first call loads stays loaded
        before = handles()
        gives = [awake.display_request() for _ in range(20)]
        self.assertTrue(all(callable(g) for g in gives))
        self.assertGreaterEqual(handles(), before + 20)
        for give in gives:
            give()
        self.assertLess(handles(), before + 20)

    def test_elsewhere_nothing_is_asked_for(self):
        with mock.patch.object(awake, "SHARED_MEMORY_WINDOWS", False):
            self.assertIsNone(awake.display_request())
            self.assertFalse(awake.display_is_off())


class ADisplayThatIsOff(unittest.TestCase):
    """A request can arrive while the display is off, now that an idle model leaves and lets it go off."""

    def run_with(self, answers):
        did, left = [], list(answers)

        def is_off():
            return left.pop(0) if len(left) > 1 else left[0]
        with mock.patch("builtins.print", lambda *a, **k: did.append(" ".join(a))):
            awake.display_on_first(is_off, lambda: did.append("on"), lambda s: did.append(s))
        return did

    def test_a_display_that_is_on_costs_nothing(self):
        self.assertEqual(self.run_with([False]), [])

    def test_it_comes_on_before_the_load_and_the_driver_gets_a_moment(self):
        did = self.run_with([True, True, True, False])
        self.assertIn("the screen is off", did[0])
        self.assertEqual(did[1:], ["on", 1.0, 1.0, 1.0, awake.SETTLE_S])

    def test_one_that_stays_off_does_not_stop_the_load(self):
        did = self.run_with([True])
        self.assertEqual(did.count(1.0), awake.WAKE_WAIT_S)
        self.assertIn("warning: the screen stays off", did[-1])

    @unittest.skipUnless(awake.SHARED_MEMORY_WINDOWS, "Windows on Arm's display notices")
    def test_windows_says_the_present_state(self):
        t = time.monotonic()
        self.assertIsInstance(awake.display_is_off(wait_s=20), bool)
        self.assertLess(time.monotonic() - t, 10)       # answered, not timed out


ENGINE = """
import sys, time
print("READY 4096", flush=True)
for line in sys.stdin:
    if line.strip() == "QUIT":
        break
"""


class AroundTheEngine(unittest.TestCase):
    """The engine asks for the display itself only once its model is loaded, and gives it back before its memory is freed."""

    def setUp(self):
        self.rec = Recorder()
        self.hold = awake.DisplayHold(self.rec.acquire, linger_s=0.2)
        patch = mock.patch("serve.engine.process.display_hold", self.hold)
        patch.start()
        self.addCleanup(patch.stop)
        first = mock.patch("serve.engine.process.display_on_first", lambda: self.first.append(self.rec.held))
        self.first = []
        first.start()
        self.addCleanup(first.stop)

    def launch(self, seen, body):
        import subprocess
        from serve.engine import lifeline
        real = lifeline.popen

        def popen(argv, **kw):
            seen.append(("start", self.rec.held, len(self.first)))
            kw.pop("env", None)
            return real([sys.executable, "-c", body], **{**kw, "stderr": subprocess.DEVNULL})
        return mock.patch("serve.engine.lifeline.popen", popen)

    def test_held_before_the_process_starts_and_until_after_it_ended(self):
        seen = []
        with self.launch(seen, ENGINE):
            engine = ProcessEngine("basalt", [], cwd=".", log=None)
        self.assertEqual(seen, [("start", 1, 1)])       # asked for, a display that is off is on, and only then the engine
        self.assertEqual(self.first, [1])
        proc = engine.proc
        wait = proc.wait
        proc.wait = lambda timeout=None: (seen.append(("end", self.rec.held)), wait(timeout))[1]
        time.sleep(0.5)
        self.assertEqual(self.rec.held, 0)              # loaded: the engine's own request counts now
        engine.unload()
        self.assertEqual(seen[1], ("end", 1))
        self.assertEqual(self.rec.held, 1)              # and a little longer
        end = time.monotonic() + 5
        while self.rec.held and time.monotonic() < end:
            time.sleep(0.01)
        self.assertEqual(self.rec.held, 0)
        asked = self.rec.asked
        engine.unload()                                 # nothing runs: nothing to hold for
        self.assertEqual(self.rec.asked, asked)

    def test_a_start_that_fails_gives_it_back(self):
        with self.launch([], "raise SystemExit(3)"), self.assertRaises(EngineStartError):
            ProcessEngine("basalt", [], cwd=".", log=None)
        end = time.monotonic() + 5
        while self.rec.held and time.monotonic() < end:
            time.sleep(0.01)
        self.assertEqual((self.rec.held, self.rec.asked), (0, 1))


if __name__ == "__main__":
    unittest.main()
