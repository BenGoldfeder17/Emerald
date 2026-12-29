"""Requests waiting for the engine's control lines while it restarts: they go on with the new engine or end with a
503, never hang. The fake engine of test_parallel runs behind the real ProcessEngine and Service."""
import json
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.engine import lifeline
from serve.engine.beat import Beat
from serve.engine.errors import EngineStartError, GpuBusy, NotSent
from serve.prompt import PromptText
from serve.service_turn import ServiceTurn
from serve.tests import test_parallel

REAL_POPEN = subprocess.Popen
REAL_LIFELINE_POPEN = lifeline.popen

class RestartWaiters(unittest.TestCase):
    # the fake-engine helpers of test_parallel (its module, not its class, is imported: no duplicate tests)
    chat = test_parallel.ParallelService.chat
    _start, tearDown = test_parallel.ParallelService.start, test_parallel.ParallelService.tearDown

    def start(self, slots, fit=None):
        """The fake engine, and it stays the engine for the restarts that follow (Popen is patched for the test)."""
        real = REAL_POPEN
        self._start(slots, fit=fit)
        script = Path(self.tmp.name) / "fake_engine.py"
        patch = mock.patch.object(subprocess, "Popen",
                                  lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw))
        patch.start()
        self.addCleanup(patch.stop)

    def post(self, text, out, i):
        try:
            out[i] = ("ok", self.chat(text)["choices"][0]["message"]["content"])
        except urllib.error.HTTPError as e:
            out[i] = ("http", e.code, json.loads(e.read().decode())["error"]["message"])
        except Exception as e:      # noqa: BLE001 - reported by the assertions
            out[i] = ("exc", repr(e))

    def waiters(self, n):
        """n requests that wait for the control lines: the test holds them (as a prompt read would)."""
        assert self.engine.ctl.acquire(timeout=5)
        out, threads = {}, []
        for i in range(n):
            th = threading.Thread(target=self.post, args=(f"question {i}", out, i))
            th.start()
            threads.append(th)
        deadline = time.time() + 20
        while self.engine.waiting < n and time.time() < deadline:
            time.sleep(0.02)
        self.assertEqual(self.engine.waiting, n)
        return out, threads

    def joined(self, threads):
        for th in threads:
            th.join(60)
        self.assertFalse([th for th in threads if th.is_alive()], "a waiter hung")

    def clean(self):
        e = self.engine
        self.assertEqual((e.waiting, e.wait_lens), (0, []))
        self.assertFalse(e.ctl.locked())

    def kill(self):
        self.engine.proc.kill()
        self.engine.proc.wait(timeout=10)

    def go_on(self, slots):
        self.start(slots)
        e = self.engine
        cv, ctl, old_proc = e.slot_cv, e.ctl, e.proc
        out, threads = self.waiters(3)
        self.kill()
        restarter = threading.Thread(target=e.restart)               # what ensure_loaded does for the next request
        restarter.start()
        time.sleep(0.2)
        e.ctl.release()                                              # the request that held the lines is gone
        restarter.join(120)
        self.joined(threads)
        self.assertEqual(out, {i: ("ok", "ok, done.") for i in range(3)})
        self.assertIsNot(e.proc, old_proc)
        self.assertIs(e.slot_cv, cv)                                 # the same condition variable and lock
        self.assertIs(e.ctl, ctl)
        self.clean()

    def test_waiters_go_on_with_the_new_engine_2_slots(self):
        self.go_on(2)

    def test_waiters_go_on_with_the_new_engine_4_slots(self):
        self.go_on(4)

    def ends(self, slots):
        """The engine ends while three requests wait for it. Nothing of them was sent: one of them starts it again, and each is
        answered. The reserve somebody had set is told before any of them can send."""
        self.start(slots)
        out, threads = self.waiters(3)
        told, e = [], self.engine
        e.vram = lambda reserve: told.append((reserve, e.starting))
        self.svc.vram_reserve = 2048
        old = e.gen
        self.kill()
        e.ctl.release()
        self.joined(threads)
        self.assertEqual(out, {i: ("ok", "ok, done.") for i in range(3)})
        self.assertEqual((e.gen, told), (old + 1, [(2048, True)]))
        self.clean()

    def test_waiters_are_answered_when_the_engine_ends_2_slots(self):
        self.ends(2)

    def test_waiters_are_answered_when_the_engine_ends_4_slots(self):
        self.ends(4)

    def test_waiters_get_a_clean_503_when_the_engine_cannot_start_again(self):
        self.start(2)
        out, threads = self.waiters(3)
        self.kill()
        with mock.patch.object(self.engine, "restart", side_effect=EngineStartError("no room")) as starts:
            self.engine.ctl.release()
            self.joined(threads)
        for i in range(3):
            self.assertEqual(out[i][:2], ("http", 503), out[i])
            self.assertIn("no room", out[i][2])
        self.assertEqual(starts.call_count, 1)                       # for all that waited: each start takes three tries, 15 s apart
        self.clean()
        self.assertEqual(self.chat("after")["choices"][0]["message"]["content"], "ok, done.")

    def test_a_waiter_that_sees_the_end_only_after_the_failed_start_gets_it_too(self):
        """A wait looks at the engine now and then: the first to see that it is gone has tried to start it by then."""
        self.start(2)
        out, threads = self.waiters(3)
        real, late = self.svc._loaded_turn, []

        def turn(*a, **kw):
            if kw.get("ping", 1) is None and late:              # not the first one to see it
                self.until(lambda: self.svc.load_failures == 1)
            late.append(1)
            return (yield from real(*a, **kw))
        self.kill()
        with mock.patch.object(self.engine, "restart", side_effect=EngineStartError("no room")) as starts, \
                mock.patch.object(self.svc, "_loaded_turn", turn):
            self.engine.ctl.release()
            self.joined(threads)
        self.assertEqual(({k: v[:2] for k, v in out.items()}, starts.call_count), ({k: ("http", 503) for k in range(3)}, 1))
        self.clean()

    def test_a_failed_start_holds_no_request(self):
        """What is kept of the failure for those who wait: with its traceback it held the body of the request that met it."""
        self.start(2)
        self.kill()
        for failure in (EngineStartError("no room", "its log"), GpuBusy("taken")):
            with self.subTest(failure=type(failure).__name__):
                with mock.patch.object(self.engine, "restart", side_effect=failure):
                    self.post("a long document", out := {}, 0)
                kept = self.svc.load_failed
                self.assertEqual((out[0][:2], type(kept), str(kept), kept.__traceback__), (("http", 503), type(failure), str(failure), None))
        self.assertEqual(self.chat("after")["choices"][0]["message"]["content"], "ok, done.")

    def test_a_request_that_comes_after_a_failed_start_tries_again(self):
        self.start(2)
        self.kill()
        with mock.patch.object(self.engine, "restart", side_effect=EngineStartError("no room")) as starts:
            for k in (1, 2):
                out = {}
                self.post("one after the other", out, 0)
                self.assertEqual((out[0][:2], starts.call_count), (("http", 503), k))
        self.assertEqual(self.chat("after")["choices"][0]["message"]["content"], "ok, done.")

    def test_a_failed_start_answers_who_waited_for_the_only_place(self):
        """Without slots a request waits for its turn before it asks for the engine, and holds the turn when it does."""
        self.start(0)
        out, texts = {}, ["first", "second", "third", "fourth"]
        threads = [threading.Thread(target=self.post, args=(text, out, i)) for i, text in enumerate(texts)]
        self.assertTrue(self.svc.fifo.acquire(timeout=5))               # as the reply before them does
        for th in threads:
            th.start()
        with mock.patch.object(self.engine, "restart", side_effect=EngineStartError("no room")) as starts:
            try:
                self.until(lambda: self.svc.status["queued"] == 4)
                self.kill()
            finally:
                self.svc.fifo.release()
            self.joined(threads)
        self.assertEqual(({k: v[:2] for k, v in out.items()}, starts.call_count), ({k: ("http", 503) for k in range(4)}, 1))
        self.assertEqual(self.chat("after")["choices"][0]["message"]["content"], "ok, done.")

    def test_a_failed_start_answers_nobody_once_another_worked(self):
        """What a request saw when it began to wait may be older than a start that failed and one that worked after it."""
        self.start(2)
        seen = self.svc.load_failures
        self.kill()
        with mock.patch.object(self.engine, "restart", side_effect=EngineStartError("no room")), self.assertRaises(EngineStartError):
            self.svc.load()
        self.svc.load()
        self.kill()
        with self.svc.fifo:
            self.svc.ensure_loaded(seen)
        self.assertTrue(self.engine.alive())

    def test_a_wait_for_a_slot_says_what_is_due_before_it_ends(self):
        """The beat counts a keep-alive as sent; the look at the engine came between and dropped it: 20 s without a word."""
        self.start(2)
        e = self.engine
        busy = [threading.Thread(target=self.post, args=(f"LONGREPLY {i}", {}, i)) for i in range(2)]
        for th in busy:
            th.start()
        self.until(lambda: sum(e.slot_busy) == 2)
        ended, counted, heard = threading.Event(), [], []
        with mock.patch.object(e, "gone", ended.is_set), self.assertRaises(NotSent), \
                mock.patch.object(Beat, "due", lambda beat, now, every=10.0: ended.set() or counted.append(now) or True):
            for token in e.generate(PromptText(self.svc.tok, "word word"), 8, None, threading.Event(), stamps={}):
                heard.append(token)
        self.assertTrue(counted)
        self.assertEqual(heard, [None] * (1 + len(counted)))        # the first says that the length of the prompt is known
        self.joined(busy)

    def starts_again_once(self, fit):
        """A run whose engine had ended starts once more, and only while it has written nothing."""
        self.start(2, fit=fit)
        real, runs = self.engine.generate, []

        def fails(times, after):
            def generate(*a, **kw):
                runs.append(1)
                if len(runs) > times:
                    yield from real(*a, **kw)
                    return
                yield None
                yield from after
                raise NotSent("gone")
            return generate
        for times, after, answered in ((1, [], True), (2, [], False), (1, [111], False)):
            for raw in (False, True):
                with self.subTest(times=times, after=after, raw=raw):
                    runs.clear()
                    self.engine.generate = fails(times, after)
                    ids = self.svc.tok.encode("hi")
                    run = self.svc.run_raw(ids, 9, {}, threading.Event()) if raw else \
                        self.svc.run(ids, False, None, 9, {}, threading.Event())
                    if answered:
                        self.assertEqual(list(run)[-1][1]["completion_tokens"], 9)
                    else:
                        with self.assertRaises(NotSent):
                            list(run)
                    self.assertEqual(len(runs), 1 if after else 2)
                    self.assertFalse(self.svc.fifo.locked())

    def test_a_run_in_a_slot_starts_again_once(self):
        self.starts_again_once(None)

    def test_a_run_in_the_only_place_starts_again_once(self):       # which holds the turn all the time
        self.starts_again_once(0)

    def test_a_restart_that_fails_wakes_the_waiters(self):
        self.start(2)
        e = self.engine
        out, threads = self.waiters(2)
        self.kill()

        def refuse(*a, **k):
            return REAL_POPEN([sys.executable, "-c", "pass"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True)

        with mock.patch("serve.engine.lifeline.popen", refuse):
            with self.assertRaisesRegex(RuntimeError, "exited before it was ready"):
                e.restart(tries=1)
        e.ctl.release()
        self.joined(threads)
        self.assertEqual(out, {i: ("ok", "ok, done.") for i in range(2)})     # each tried once itself
        self.clean()

    def killed_mid_read(self, slots, others):
        """The engine dies during a long prompt read (alone or giving way): the one it ran for ends at once with a 503,
        those that waited, a read that gave way among them, are answered by the next engine."""
        self.start(slots)
        out, threads = {}, []
        threads.append(threading.Thread(target=self.post, args=("LONGREPLY " + "word " * 740, out, "long")))
        threads[0].start()
        time.sleep(0.25)
        for i in range(others):
            th = threading.Thread(target=self.post, args=(f"short {i}", out, i))
            th.start()
            threads.append(th)
            time.sleep(0.05)
        time.sleep(0.1)
        t0 = time.time()
        self.kill()
        self.joined(threads)
        self.assertLess(time.time() - t0, 20)
        self.assertTrue(all(v[0] == "ok" or v[:2] == ("http", 503) for v in out.values()), out)
        if not others:
            self.assertEqual(out["long"][:2], ("http", 503), out)
        self.clean()
        self.assertEqual(self.chat("after")["choices"][0]["message"]["content"], "ok, done.")

    def test_killed_while_reading_alone(self):
        self.killed_mid_read(2, 0)

    def test_killed_while_reading_with_others_arriving(self):
        self.killed_mid_read(2, 2)

    def start_slow_to_end(self, slots):
        """start(), with an engine that is killed at once and gone only when the event this returns is set."""
        ends = threading.Event()

        class Output:
            def __init__(self, stream):
                self.stream, self.close = stream, stream.close

            def __iter__(self):
                for line in self.stream:             # (not `yield from`: that closes the stream with the first reader)
                    yield line
                ends.wait(20)

        def slow_to_end(args, **kw):
            child = REAL_LIFELINE_POPEN(args, **kw)
            poll, wait = child.poll, child.wait
            child.stdout = Output(child.stdout)
            child.poll = lambda: poll() if ends.is_set() else None

            def wait_for_it(timeout=None):
                if not ends.wait(timeout):
                    raise subprocess.TimeoutExpired("engine", timeout)
                return wait(timeout)
            child.wait = wait_for_it
            return child

        self.addCleanup(ends.set)
        with mock.patch.object(lifeline, "popen", slow_to_end):
            self.start(slots)
        return ends

    def outlasts(self, wait):
        """Requests that wait for the control lines, a prompt place or a slot when the engine is killed look at it every half
        second. While Windows still ends it, a restart can come: they wait for it, and send nothing to the old engine."""
        ends = self.start_slow_to_end(4)
        e, old, busy = self.engine, self.engine.proc, []
        if wait == "lines":
            out, threads = self.waiters(3)
        else:
            out, taken = {}, {object(): e.gen for _ in range(64 + 4 * e.batch)}
            if wait == "place":
                e.__dict__.setdefault("prompt_permits", {}).update(taken)
            else:
                busy = [threading.Thread(target=self.post, args=(f"LONGREPLY {i}", {}, i)) for i in range(4)]
                for th in busy:
                    th.start()
                self.until(lambda: sum(e.slot_busy) == 4)
            threads = [threading.Thread(target=self.post, args=(f"question {i}", out, i)) for i in range(3)]
            for th in threads:
                th.start()
            self.until(lambda: getattr(e, "prompt_waiting", 0) == 3 if wait == "place" else len(self.svc.live_reqs) == 7)
        old.kill()
        for permit in list(taken) if wait == "place" else ():
            e._release_prompt(permit)                        # there is room now, but not on the old engine
        time.sleep(1.2)
        meanwhile = dict(out), e.proc
        restarter = threading.Thread(target=e.restart)       # what the next request's ensure_loaded does
        restarter.start()
        self.until(lambda: e.starting)
        if wait == "lines":
            e.ctl.release()
        ends.set()
        restarter.join(60)
        self.joined(threads + busy)
        self.assertEqual(meanwhile, ({}, old))
        self.assertEqual(out, {i: ("ok", "ok, done.") for i in range(3)})
        self.clean()

    @unittest.skipUnless(lifeline.WINDOWS, "Windows takes seconds to end a process that holds much GPU memory")
    def test_a_wait_for_the_lines_outlasts_an_engine_that_is_slow_to_end(self):
        self.outlasts("lines")

    @unittest.skipUnless(lifeline.WINDOWS, "Windows takes seconds to end a process that holds much GPU memory")
    def test_a_wait_for_a_place_outlasts_an_engine_that_is_slow_to_end(self):
        self.outlasts("place")

    @unittest.skipUnless(lifeline.WINDOWS, "Windows takes seconds to end a process that holds much GPU memory")
    def test_a_wait_for_a_slot_outlasts_an_engine_that_is_slow_to_end(self):
        self.outlasts("slot")

    def until(self, there):
        deadline = time.time() + 20
        while not there() and time.time() < deadline:
            time.sleep(0.01)
        self.assertTrue(there())

    @unittest.skipUnless(lifeline.WINDOWS, "Windows takes seconds to end a process that holds much GPU memory")
    def test_a_request_while_windows_still_ends_the_killed_engine(self):
        """Until the process is gone its output stays open and poll() says that it runs. A request sent in that time
        waits for the new engine: the old one never answers it."""
        ends = self.start_slow_to_end(4)
        e, old = self.engine, self.engine.proc
        self.assertTrue(e.alive())
        old.kill()
        self.assertIsNone(old.poll())
        self.assertFalse(e._run.ended)
        note, out = e.death_note(), {}
        threads = [threading.Thread(target=self.post, args=(f"question {i}", out, i)) for i in range(3)]
        for th in threads:
            th.start()
        time.sleep(1.0)
        self.assertEqual((out, e.proc), ({}, old))           # it is started again only once the old one is gone
        ends.set()
        self.joined(threads)
        self.assertEqual(out, {i: ("ok", "ok, done.") for i in range(3)})
        self.assertIsNot(e.proc, old)
        self.assertIn("code 1", note)                           # what is printed of its end names the exit code already
        self.clean()

    def test_an_old_request_meets_a_restart_in_progress(self):
        """A request whose engine died while restart() holds the process gets EngineDied, not AttributeError."""
        from serve.engine.errors import EngineDied
        self.start(2)
        self.kill()
        self.engine.close()                                           # what restart() does first
        self.assertIsNone(self.engine.proc)
        self.assertTrue(self.engine.death_note())                    # a sentence, no AttributeError
        self.assertFalse(self.engine.alive())
        with self.assertRaises(EngineDied):
            self.engine._send("STOP")

    def test_a_restart_between_a_requests_two_steps(self):
        """The engine is started again after a request saw its slots and before it waited for its turn. While it starts
        there are no slots, and the request must not queue for the single turn as well: it held it against itself."""
        self.start(4)
        between, waited, real_turn, real_popen = threading.Event(), [], ServiceTurn._wait_turn, lifeline.popen

        def held_turn(service, *args):
            if not between.is_set():
                between.set()
                deadline = time.time() + 20
                while self.engine.batch and time.time() < deadline:
                    time.sleep(0.001)
                waited.append(self.engine.batch)
            return (yield from real_turn(service, *args))

        def slow_start(*args, **kw):
            time.sleep(0.5)
            return real_popen(*args, **kw)

        out = {}
        with mock.patch.object(ServiceTurn, "_wait_turn", held_turn), mock.patch.object(lifeline, "popen", slow_start):
            held = threading.Thread(target=self.post, args=("held", out, "held"), daemon=True)
            held.start()
            self.assertTrue(between.wait(20))
            self.kill()
            starter = threading.Thread(target=self.post, args=("starter", out, "starter"), daemon=True)
            starter.start()
            for th in (held, starter):
                th.join(20)
        self.assertEqual(waited, [0])                                 # the request did look during the start
        self.assertEqual(out, {"held": ("ok", "ok, done."), "starter": ("ok", "ok, done.")})
        self.assertFalse(self.svc.fifo.locked())
        self.clean()

    def refused(self, slots):
        """The engine refuses a request up front (ERR, then idle): the server answers at once instead of draining a
        DONE that never comes while holding the control lines."""
        self.start(slots)
        out = {}
        t0 = time.time()
        self.post("REFUSEME please", out, 0)
        self.assertLess(time.time() - t0, 20)
        self.assertEqual(out[0][0], "http", out)
        self.assertIn("refused", out[0][2])
        self.clean()
        self.assertEqual(self.chat("after")["choices"][0]["message"]["content"], "ok, done.")

    def test_an_engine_err_answers_at_once_solo_loop(self):
        self.refused(2)

    def test_an_engine_err_answers_at_once_not_batched(self):
        self.refused(0)

    def test_solo_engine_is_unchanged(self):
        self.start(4, fit=0)                                          # the engine turns batching off
        self.kill()
        self.assertEqual(self.chat("hi")["choices"][0]["message"]["content"], "ok, done.")


if __name__ == "__main__":
    unittest.main()
