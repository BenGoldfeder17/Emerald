"""A reply that goes on in a further pass (its thinking reached its limit) does not stand still behind other prompts.
The real ProcessEngine, the scripted engine of test_parallel, no model."""
import random
import threading
import time
import unittest
from unittest import mock

from serve.engine.process import WakeEvent
from serve.engine.process_slots import EngineSlots
from serve.engine.slots import LineOrder, LineWaiter
from serve.engine.think_cap import THINK_CAP_KEY, ThinkCap
from serve.tests import test_parallel

CLOSE = [1, 2, 3, 4]            # the ids the server writes to close the thinking


class Order(unittest.TestCase):
    """Who gets the control lines, with a reply that only goes on in the line."""

    def test_it_passes_a_prompt_that_has_waited_long_enough(self):
        for size in (300, 17000):
            due, new, on = LineWaiter(size), LineWaiter(16000), LineWaiter(4, goes_on=True)
            due.passed = 18000
            for line in ([due, new, on], [on, due, new], [due, on, new]):
                self.assertEqual([w for w in line if not LineOrder.behind(w, line)], [on])

    def test_a_read_gives_way_to_it_whoever_is_next(self):
        due, on = LineWaiter(17000), LineWaiter(4, goes_on=True)
        due.passed = 18000
        self.assertFalse(LineOrder.worth_yielding(18000, [due]))
        self.assertTrue(LineOrder.worth_yielding(18000, [due, on]))
        self.assertFalse(LineOrder.worth_yielding(6, [due, on]))           # nearly done

    def test_two_of_them_go_one_after_the_other(self):
        due, a, b = LineWaiter(17000), LineWaiter(4, goes_on=True), LineWaiter(2, goes_on=True)
        due.passed = 18000
        line, went = [due, a, b], []
        while line:
            w = next(w for w in line if not LineOrder.behind(w, line))
            LineOrder.went(w, line)
            line.remove(w)
            went.append(w)
        self.assertEqual(went, [a, b, due])

    def test_one_with_much_to_read_waits_like_a_new_prompt(self):
        """Its conversation is gone from the slot (a restart, another chat took it): it would be a whole read."""
        due, on = LineWaiter(17000), LineWaiter(9000, goes_on=True)
        due.passed = 18000
        line = [due, on]
        self.assertEqual([w for w in line if not LineOrder.behind(w, line)], [due])

    def test_one_that_gave_way_is_no_exception_any_more(self):
        """The guess of what it has to read was wrong. Two such passes gave way to each other without an end."""
        self.assertTrue(LineWaiter(4, goes_on=True).goes_on)
        self.assertFalse(LineWaiter(4, True, True).goes_on)


class Request(threading.Thread):
    """One request, as Service.run makes its passes: the same stamps, the prompt grown by the reply so far. `limits`: the
    thinking tokens after which each pass but the last ends; `pause`: how long the server takes between two passes."""

    def __init__(self, engine, prompt, limits, pause=0.0, close=CLOSE):
        super().__init__(daemon=True)
        self.close = close
        self.engine, self.prompt, self.limits, self.pause = engine, list(prompt), limits, pause
        self.cancel, self.stamps = WakeEvent(), {}
        self.got, self.ended, self.error = [], [], None         # a pass: its tokens; when it ended
        self.began = None                                       # the first token of the last pass

    def run(self):
        try:
            prompt = self.prompt
            for limit in (*self.limits, None):
                sampling = {} if limit is None else {THINK_CAP_KEY: ThinkCap([[300]], left=limit)}
                out = []
                self.got.append(out)
                for t in self.engine.generate(prompt, 4000, sampling, self.cancel, stamps=self.stamps):
                    if t is None:
                        continue
                    out.append(t)
                    if limit is None and self.began is None:
                        self.began = time.monotonic()
                self.ended.append(time.monotonic())
                time.sleep(self.pause)
                prompt = prompt + out + self.close
        except BaseException as e:
            self.error = e


class PlaceOfAReply(test_parallel.ParallelCase):
    """More requests than slots: the slot of a reply whose thinking is at its limit stays its own until its next pass."""

    def tearDown(self):
        for r in getattr(self, "requests", []):
            r.cancel.set()
        for r in getattr(self, "requests", []):
            r.join(5)
        super().tearDown()

    def ask(self, text, *limits, **kw):
        r = Request(self.engine, text.encode(), limits, **kw)
        self.requests = [*getattr(self, "requests", []), r]
        r.start()
        return r

    def until(self, met, what, seconds=15):
        end = time.monotonic() + seconds
        while not met():
            self.assertLess(time.monotonic(), end, what)
            time.sleep(0.005)

    def kinds(self):
        return [x.split()[:3] for x in self.log.read_text().splitlines() if x.startswith("BGEN")]

    def full(self, head="", engine=None, **first):
        """Two slots, both busy with replies that do not end by themselves, a third request waiting for a slot. `head`: what
        the first and the third prompt begin with."""
        self.start(2, continuous=True, slot_cache=True, multi=1, long_last=True, **(engine or {}))
        a = self.ask(head + "a LONGREPLY", 150, **first)    # three seconds of windows, for a busy machine
        self.until(lambda: a.got and a.got[0], "the first reply runs")
        b = self.ask("b LONGREPLY")
        self.until(lambda: b.got and b.got[0], "the second reply runs")
        c = self.ask(head + "c LONGREPLY")
        self.until(lambda: len(self.engine.admission) == 1, "the third waits for a slot")
        self.assertEqual(len(a.ended), 0, "the first reply was over too soon for this test")
        return a, b, c

    def clean(self):
        e = self.engine
        self.until(lambda: not any(e.slot_busy), "all slots free")
        self.assertEqual((len(e.admission), e.admission.room, e.waiting, e.wait_lens), (0, [], 0, []))
        self.assertEqual((getattr(e, "slot_kept", {}), e.prompt_permits, e.prompt_waiting), ({}, {}, 0))
        self.assertFalse(e.ctl.locked())

    def test_the_next_pass_runs_where_the_last_one_ended(self):
        a, b, c = self.full()
        self.until(lambda: a.began is not None or a.error or not a.is_alive(), "the reply stands still: another request has its place")
        self.assertIsNone(a.error)
        self.assertEqual((c.got, b.is_alive()), ([[]], True))
        a.cancel.set()                                          # its slot is free for good now
        self.until(lambda: c.got[0], "the third request got the slot after it")
        for r in (b, c):
            r.cancel.set()
        for r in (a, b, c):
            r.join(10)
        self.assertEqual([r.error for r in (a, b, c)], [None] * 3)
        slots = [k[1] for k in self.kinds()]
        self.assertEqual((slots[0], slots[2]), (slots[0], slots[0]), self.kinds())      # a, b, a again, c
        self.clean()

    def test_its_place_outlasts_a_long_encode(self):
        """An encode has the engine's lines for as long as a clip takes, and the place was kept for 30 s at most: another request
        got it, and the reply stood still in the middle until some reply ended."""
        with mock.patch.object(EngineSlots, "KEPT_MAX_S", 1.0):
            a, b, c = self.full()
            e = self.engine
            for _ in e._take_control(threading.Event(), 1, weighs=e.ENC_WEIGHS):        # as _encode takes them
                pass
            self.until(lambda: a.ended, "its thinking is at its limit")
            time.sleep(2.5)
            e._release_control()
            self.until(lambda: a.began is not None or a.error or not a.is_alive(), "the reply lost its place", seconds=5)
            self.assertEqual((a.error, c.got), (None, [[]]))
        for r in (a, b, c):
            r.cancel.set()
        for r in (a, b, c):
            r.join(10)
        self.clean()

    def crowd(self):
        """The engine holds 64 + 4 a slot of prompts: all these places are taken, and a fourth request waits for one."""
        e = self.engine
        with e.slot_cv:
            others = [object() for _ in range(64 + 4 * e.batch - len(e.prompt_permits))]
            e.prompt_permits.update(dict.fromkeys(others, e.gen))
        d = self.ask("d LONGREPLY")
        self.until(lambda: e.prompt_waiting == 1, "the fourth waits for a place for its prompt")
        return d, others

    def test_the_next_pass_needs_no_new_place_for_its_prompt(self):
        """Its last pass gave the place to the next in line and queued for another, with the slot kept: those that have the
        places wait for a slot, so with more than 80 requests at four slots nothing ran for 30 s at a time."""
        a, b, c = self.full()
        d, others = self.crowd()
        self.until(lambda: a.began is not None or a.error or not a.is_alive(), "the reply waits for a place, and its slot for it")
        self.assertEqual((a.error, c.got, d.got, self.engine.prompt_waiting), (None, [[]], [[]], 1))
        self.assertEqual(len(self.engine.prompt_permits), 72)
        a.cancel.set()
        self.until(lambda: c.got[0], "the third request got the slot after it")
        self.until(lambda: self.engine.prompt_waiting == 0, "the fourth got the place after it")
        for r in (b, c, d):
            r.cancel.set()
        for r in (a, b, c, d):
            r.join(10)
            self.assertIsNone(r.error)
        for x in others:
            self.engine._release_prompt(x)
        self.clean()

    def test_a_reply_that_does_not_go_on_gives_its_place_away(self):
        a, _, c = self.full(pause=30.0)
        d, _ = self.crowd()
        self.until(lambda: c.got[0], "the third request never got the slot")
        self.assertLess(time.monotonic() - a.ended[0], 5.0)
        self.until(lambda: self.engine.prompt_waiting == 0, "the fourth request never got the place", 5)

    def test_the_next_pass_does_not_wait_for_a_prompt_that_begins_like_it(self):
        """A prompt waits while an earlier one with the same long start is read. That one waits for a slot here."""
        a, _, c = self.full("The same long system prompt. " * 100, {"prefix": True, "ready": 200000})
        self.until(lambda: a.began is not None or a.error or not a.is_alive(), "the reply waits for the prompt that waits for its slot")
        self.assertEqual((a.error, c.got), (None, [[]]))

    def test_a_reply_that_is_over_keeps_nothing(self):
        self.start(2, continuous=True, slot_cache=True)
        a = self.ask("hello")
        a.join(10)
        self.assertIsNone(a.error)
        self.clean()


    def test_many_replies_with_limits_beside_long_prompts(self):
        """Three slots, more requests than that, some of which leave: everybody gets the words of their own reply. This
        engine reads every prompt whole, so here a next pass reads much more than the server thinks."""
        rnd = random.Random(3)
        self.start(3, continuous=True, slot_cache=True)
        want, leaving = list(b"ok, " + b"la " * 15 + b"done.") + [257], []
        for i in range(12):
            prompt = f"{i} LONGREPLY" + " word" * rnd.choice([0, 0, 100, 300])
            limits = [rnd.randint(3, 12) for _ in range(rnd.choice([0, 1, 1, 2]))]
            r = self.ask(prompt, *limits, close=[], pause=rnd.choice([0.0, 0.0, 0.05]))
            if i % 6 == 5:
                leaving.append(r)
                threading.Timer(rnd.uniform(0.1, 1.0), r.cancel.set).start()
            time.sleep(rnd.uniform(0, 0.1))
        for r in self.requests:
            r.join(60)
            self.assertFalse(r.is_alive(), "a request hangs")
            self.assertIsNone(r.error)
            got = [t for out in r.got for t in out]
            self.assertEqual(got, want[:len(got)] if r in leaving else want)
        self.clean()


class PlaceInLine(unittest.TestCase):
    """EngineSlots.keep_slot and who may take a kept slot."""

    def engine(self):
        from serve.engine.process import ProcessEngine
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.batch, e.slot_order = 2, [0, 1]
        e.slot_busy, e.slot_held, e.slot_used = [False, True], [100, 0], [0.0, 0.0]
        e.slot_epoch, e.slot_owner, e.slot_thread = [3, 0], {}, [None, None]
        return e

    def test_only_its_own_request_takes_it_and_only_for_a_moment(self):
        e, mine, other = self.engine(), {}, {}
        with e.slot_cv:
            e.stamp_slot(mine, 0)
            e.keep_slot(mine, 0)
            self.assertEqual((e.kept_slot(mine), e.kept_slot(other)), (0, None))
            self.assertIsNone(e.pick_slot([0, 0], 50))
            self.assertLessEqual(e.kept_left(), e.KEEP_S)
            e.slot_kept[0][1] = time.monotonic() - 0.01         # the time is over
            self.assertEqual((e.kept_slot(mine), e.pick_slot([0, 0], 50), e.kept_left()), (None, 0, float("inf")))

    def test_a_request_that_is_back_keeps_it_until_it_has_it_or_leaves(self):
        e, mine = self.engine(), {}
        with e.slot_cv:
            e.stamp_slot(mine, 0)
            e.keep_slot(mine, 0)
        e.keep_on(mine)
        with e.slot_cv:
            self.assertGreater(e.kept_left(), e.KEEP_S)
            self.assertIsNone(e.pick_slot([0, 0], 50))
        e.keep_end(mine)
        with e.slot_cv:
            self.assertEqual((e.slot_kept, e.pick_slot([0, 0], 50)), ({}, 0))
            e.stamp_slot(mine, 0)
            e.keep_slot(mine, 0)
        e.keep_on(mine)
        with e.slot_cv:
            e.claim_slot(0, None)
            self.assertEqual(e.slot_kept, {})

    def test_a_read_gives_way_to_a_reply_that_goes_on_as_often_as_it_takes(self):
        e = self.engine()
        e.wait_lens = [LineWaiter(100)]
        self.assertTrue(e._shorter_waiting(9000))
        self.assertFalse(e._shorter_waiting(9000, 1, e.YIELDS_MAX))
        e.wait_lens = [LineWaiter(100), LineWaiter(4, goes_on=True)]
        self.assertTrue(e._shorter_waiting(9000, 1, e.YIELDS_MAX))

    def test_a_read_does_not_give_way_for_a_slot_that_is_kept(self):
        e, mine = self.engine(), {}
        e.wait_lens = [LineWaiter(100)]
        with e.slot_cv:
            e.stamp_slot(mine, 0)
            e.keep_slot(mine, 0)
        self.assertFalse(e._shorter_waiting(9000))              # the only free slot is not for that one
        e.wait_lens.append(LineWaiter(4, goes_on=True))
        self.assertTrue(e._shorter_waiting(9000))


if __name__ == "__main__":
    unittest.main()
