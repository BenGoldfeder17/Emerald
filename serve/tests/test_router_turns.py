"""The queue's rule with several models: a few requests for the loaded model go ahead of one that waits for another
model, within limits, so that programs with different models do not cost a load for every request and nobody starves."""
from __future__ import annotations

import heapq
import itertools
import types
import unittest
from unittest import mock

from serve import router, router_turns
from serve.router import GRANTED, Router
from serve.tests.test_router import Base


PASS_MAX = router_turns.PASS_MAX
START = 1000.0


class Clock:
    def __init__(self):
        self.now = START

    def time(self):
        return self.now


class Model:
    gpu_index = 0

    def __init__(self, name, slots):
        self.model, self.engine, self.up = name, types.SimpleNamespace(batch=slots, asleep=False), True

    def loaded(self):
        return self.up


class Machine:
    """A router without threads, engines or real time: the router decides, this plays its worker, the loads and the
    programs that send requests."""

    def __init__(self, names, slots=4, swap_s=10.0):
        self.clock, self.swap_s = Clock(), swap_s
        self.events, self.serial = [], itertools.count()
        self.svcs = {n: Model(n, slots) for n in names}
        self.router = Router(list(self.svcs.values()))
        self.router._start_worker = lambda: None
        self.waiting, self.log, self.swaps = [], [], []
        self.waits = {n: [] for n in names}

    def at(self, delay, fn):
        heapq.heappush(self.events, (self.clock.now + delay, next(self.serial), fn))

    def ask(self, name, runs_s, then=None):
        """One request now, `runs_s` long; `then` runs at its end."""
        turn = self.router.join(self.svcs[name], generation=True)
        self.waiting.append((turn, name, self.clock.now, runs_s, then))
        return turn

    def loaded(self, name):
        """Load a model and let it give the short replies after which the router knows it for one that gives such."""
        for _ in range(router_turns.KNOWN):
            self.ask(name, 1.0)
        return self.run()

    def program(self, name, requests, runs_s, gap_s=0.1):
        """A program that sends its next request `gap_s` after the last reply."""
        def send(left=requests):
            if left:
                self.ask(name, runs_s, lambda: self.at(gap_s, lambda: send(left - 1)))
        send()

    def _settle(self):
        """What the router's worker does, and the requests just let go."""
        r = self.router
        if r.swap is None:
            step, wait = r._next_swap()
            if step is not None:
                svc, victims = step
                r.swap = {"svc": svc, "victims": victims}
                for v in victims:
                    assert not r.busy[v], "a running request lost its model"
                    del r.active[v]
                self.swaps.append((self.clock.now, svc.model))
                self.at(self.swap_s, lambda: self._loaded(svc))
            elif wait is not None:
                assert wait > 0
                self.at(wait, lambda: None)
        for entry in [e for e in self.waiting if e[0].state == GRANTED]:
            turn, name, asked, runs_s, then = entry
            self.waiting.remove(entry)
            assert turn.svc in r.active, "a request was let go without its model"
            self.waits[name].append(self.clock.now - asked)
            self.log.append(name)
            self.at(runs_s, lambda turn=turn, then=then: (r.leave(turn), then and then()))

    def _loaded(self, svc):
        self.router._took_turn(svc)
        self.router.swap = None

    def run(self, seconds=None):
        """For `seconds`, or until everything is served."""
        end = self.clock.now + (float("inf") if seconds is None else seconds)
        with self.router.cv:
            self._settle()
            while self.events and self.events[0][0] <= end:
                self.clock.now, _, fn = heapq.heappop(self.events)
                fn()
                self._settle()
        if seconds is not None:
            self.clock.now = end
        return self


class Simulation(unittest.TestCase):
    def machine(self, *names, strict=False, **kw):
        m = Machine(names, **kw)
        for target in (router, router_turns):
            p = mock.patch.object(target, "time", m.clock)
            p.start()
            self.addCleanup(p.stop)
        m.router.clock = m.clock.time
        p = mock.patch.object(router_turns, "PASS_MAX", 0 if strict else PASS_MAX)   # 0: the rule of 1.2.0
        p.start()
        self.addCleanup(p.stop)
        return m

    def two_programs(self, strict):
        m = self.machine("A", "B", strict=strict)
        m.program("A", 40, 2.0)
        m.program("B", 40, 2.0)
        return m.run()

    def test_two_programs_with_two_models_share_the_loads(self):
        old, new = self.two_programs(True), self.two_programs(False)
        for m in (old, new):
            self.assertEqual((len(m.waits["A"]), len(m.waits["B"])), (40, 40))
        self.assertGreaterEqual(len(old.swaps), 79)          # a load for every request
        self.assertLess(len(new.swaps), 20)
        self.assertLess(new.clock.now - START, (old.clock.now - START) / 2)      # all the work in less than half the time
        self.assertLess(sum(new.waits["A"] + new.waits["B"]), sum(old.waits["A"] + old.waits["B"]) / 2)
        # a request waits for one turn of the other model and one load, never for more
        for name in ("A", "B"):
            self.assertLessEqual(max(new.waits[name]), router_turns.PASS_S + 2.0 + router_turns.FOLLOW_UP_S + 2 * new.swap_s)

    def test_nobody_starves_beside_a_flood(self):
        """Forty programs keep the loaded model busy without a pause; one request for another model comes."""
        for runs_s in (0.05, 1.0, 5.0):
            m = self.machine("A", "B")
            for i in range(40):
                m.at(i * 0.01, lambda: m.program("A", 400, runs_s, gap_s=0.0))
            m.at(20.0, lambda: m.ask("B", 1.0))
            m.run(120)
            self.assertEqual(len(m.waits["B"]), 1, f"replies of {runs_s} s")
            self.assertLessEqual(m.waits["B"][0], router_turns.PASS_S + runs_s + router_turns.FOLLOW_UP_S + m.swap_s)

    def test_a_waiting_request_is_passed_at_most_so_often(self):
        m = self.machine("A", "B", "C", slots=1).loaded("A")
        m.program("A", 100, 0.01, gap_s=0.001)
        m.run(0.0001)
        b, c = m.ask("B", 1.0), m.ask("C", 1.0)
        m.at(m.swap_s + 1.5, lambda: m.program("B", 100, 0.01, gap_s=0.001))   # B's own program keeps B busy in turn
        m.run(200)
        self.assertEqual(b.passed, router_turns.PASS_MAX)
        self.assertEqual(c.passed, router_turns.PASS_MAX)    # C is not passed again on B's turn: its count is its own
        self.assertEqual([name for _, name in m.swaps[:3]], ["A", "B", "C"])

    def test_three_models_all_get_their_turns(self):
        m = self.machine("A", "B", "C")
        for name in ("A", "B", "C"):
            m.program(name, 30, 1.0)
        m.run()
        self.assertEqual([len(m.waits[n]) for n in "ABC"], [30, 30, 30])
        turn = router_turns.PASS_S + 1.0 + router_turns.FOLLOW_UP_S + m.swap_s
        self.assertLessEqual(max(map(max, m.waits.values())), 2 * turn + m.swap_s)

    def test_a_short_question_does_not_wait_behind_a_long_reply_and_two_loads(self):
        """The case of the known issue: a 20 s reply runs, another model is asked for, then a short question comes."""
        waits = {}
        for strict in (True, False):
            m = self.machine("A", "B", strict=strict).loaded("A")
            m.ask("A", 20.0)
            m.at(1.0, lambda: m.ask("B", 1.0))
            m.at(2.0, lambda: m.ask("A", 1.0))
            m.run()
            waits[strict] = m.waits["A"][-1], m.waits["B"][-1]
        self.assertAlmostEqual(waits[True][0], 39.0)         # the reply, a load, B's answer, a load back
        self.assertEqual(waits[False][0], 0.0)
        self.assertEqual(waits[False][1], waits[True][1])    # it ended before the long reply: B waited no longer for it

    def other_model_waits(self, m, *replies):
        """How long a request for B waits that comes 1 s into the first of `replies`, a program's on A."""
        def send(left):
            if left:
                m.ask("A", left[0], lambda: m.at(0.2, lambda: send(left[1:])))
        send(replies)
        m.at(1.0, lambda: m.ask("B", 1.0))
        m.run()
        return round(m.waits["B"][-1], 6)

    def test_a_long_reply_does_not_go_ahead_on_a_model_not_known_for_short_ones(self):
        """An agent that sends one step after the other on A: the other model waits for the step that runs, as in 1.2.0,
        and not for a long one after it."""
        for steps in ((5.0, 60.0, 5.0), (5.0, 300.0)):
            m = self.machine("A", "B")
            m.ask("A", 1.0)
            m.run()
            self.assertEqual(self.other_model_waits(m, *steps), 4.0 + m.swap_s)

    def test_a_long_reply_beside_a_running_one_does_not_go_ahead_either(self):
        m = self.machine("A", "B")
        m.ask("A", 1.0)
        m.run()
        m.ask("A", 5.0)
        m.at(1.0, lambda: m.ask("B", 1.0))
        m.at(2.0, lambda: m.ask("A", 300.0))
        m.run()
        self.assertEqual(m.waits["B"], [4.0 + m.swap_s])

    def test_one_long_reply_after_short_ones_holds_the_other_model_up_once(self):
        """Nothing tells beforehand that a reply will be long. The one that goes ahead is finished first; from then on
        the model has no request go ahead until its last RECENT replies are short again."""
        m = self.machine("A", "B").loaded("A")
        self.assertEqual(self.other_model_waits(m, 5.0, 300.0), 4.0 + 0.2 + 300.0 + m.swap_s)     # past PASS_S: no hold
        m.loaded("A")
        self.assertEqual(self.other_model_waits(m, 5.0, 300.0), 4.0 + m.swap_s)

    def test_a_model_is_known_for_short_replies_again(self):
        m = self.machine("A", "B")
        m.ask("A", 300.0)
        for _ in range(router_turns.RECENT - 1):
            m.ask("A", 1.0)
        m.run()                                              # the long one ends last
        self.assertFalse(m.router._replies_short(m.svcs["A"]))
        for i in range(router_turns.RECENT):
            self.assertFalse(m.router._replies_short(m.svcs["A"]), i)
            m.ask("A", 1.0)
            m.run()
        self.assertTrue(m.router._replies_short(m.svcs["A"]))

    def test_only_replies_say_how_long_a_model_s_replies_are(self):
        """Counting tokens or an embedding takes a turn too, of a few milliseconds."""
        m = self.machine("A")
        for _ in range(router_turns.RECENT):
            m.router.leave(m.router.join(m.svcs["A"]))
        self.assertFalse(m.router._replies_short(m.svcs["A"]))

    def test_one_program_that_changes_the_model_is_not_held_up(self):
        m = self.machine("A", "B")
        m.ask("A", 1.0, lambda: m.at(0.05, lambda: m.ask("B", 1.0, lambda: m.at(0.05, lambda: m.ask("A", 1.0)))))
        m.run()
        self.assertEqual([round(w, 6) for w in m.waits["A"] + m.waits["B"]], [m.swap_s] * 3)

    def test_the_change_waits_no_longer_than_the_follow_up_time(self):
        m = self.machine("A", "B").loaded("A")
        m.ask("A", 5.0)
        m.run(1.0)
        m.ask("B", 1.0)                                      # while A's last request runs, and no other comes
        m.run()
        self.assertAlmostEqual(m.waits["B"][0], 4.0 + router_turns.FOLLOW_UP_S + m.swap_s)

    def test_a_clock_set_back_does_not_make_the_hold_longer(self):
        m = self.machine("A", "B").loaded("A")
        m.ask("A", 5.0)
        m.run(1.0)
        m.ask("B", 1.0)
        m.run(4.0)                                           # A's reply has ended, the change is held for the next one
        m.clock.now -= 3600
        step, wait = m.router._next_swap()
        self.assertIsNone(step)
        self.assertLessEqual(wait, router_turns.FOLLOW_UP_S)

    def test_programs_that_pause_between_requests_pay_for_one_hold(self):
        ends = {}
        for strict in (True, False):
            m = self.machine("A", "B", strict=strict)
            m.program("A", 20, 1.0, gap_s=3.0)
            m.program("B", 20, 1.0, gap_s=3.0)
            ends[strict] = m.run().clock.now
        self.assertLessEqual(ends[False], ends[True] + 2 * router_turns.FOLLOW_UP_S)     # one for each model

    def test_a_load_asked_for_is_not_passed(self):
        m = self.machine("A", "B").loaded("A")
        m.ask("A", 5.0)
        begun = m.clock.now
        m.run(1.0)
        m.router.preload(m.svcs["B"])                        # POST /v1/load
        late = m.ask("A", 1.0)
        m.run(1.0)
        self.assertNotEqual(late.state, GRANTED)
        m.run()
        self.assertEqual([name for _, name in m.swaps], ["A", "B", "A"])
        self.assertAlmostEqual(m.swaps[1][0], begun + 5.0)       # as soon as the running reply ends

    def test_a_sleeping_model_is_not_woken_to_go_ahead(self):
        m = self.machine("A", "B").loaded("A")
        m.ask("A", 30.0)
        m.run(1.0)
        m.ask("B", 1.0)
        m.svcs["A"].engine.asleep = True
        self.assertNotEqual(m.ask("A", 1.0).state, GRANTED)


    def test_a_dead_engine_is_not_started_again_ahead_of_a_waiting_request(self):
        """The router keeps a model whose engine has died until the next change: a retry would load it only to end it."""
        for retry in (False, True):
            with self.subTest(retry=retry):
                m = self.machine("A", "B").loaded("A")

                def died():
                    m.svcs["A"].up = False
                    if retry:
                        m.at(0.2, lambda: m.ask("A", m.swap_s + 2.0))    # its load, then its reply
                m.ask("A", 3.0, died)
                m.at(1.0, lambda: m.ask("B", 1.0))
                m.run()
                self.assertAlmostEqual(m.waits["B"][0], 2.0 + m.swap_s)      # as in 1.2.0: the crash, then the change
                self.assertEqual([name for _, name in m.swaps], ["A", "B", "A"] if retry else ["A", "B"])

    def test_a_request_without_a_reply_says_nothing_about_replies(self):
        """Refused after its turn, cancelled, ended by an error."""
        m = self.machine("A")
        for _ in range(router_turns.RECENT):
            m.ask("A", 0.01).replied = False
        m.run()
        self.assertFalse(m.router._replies_short(m.svcs["A"]))
        m.loaded("A")
        self.assertTrue(m.router._replies_short(m.svcs["A"]))
        m.ask("A", router_turns.LONG_S + 1).replied = False         # given up after a while: a long one all the same
        m.run()
        self.assertFalse(m.router._replies_short(m.svcs["A"]))


class Served(Base):
    def test_only_a_request_with_a_reply_counts(self):
        with mock.patch.object(self.engines["A"], "generate", side_effect=ValueError("the prompt does not fit")):
            for _ in range(router_turns.KNOWN):
                self.assertEqual(self.chat("A")[0], 400)
        self.assertFalse(self.router.reply_s)
        self.assertEqual(self.chat("A")[0], 200)
        self.wait_until(lambda: self.router.reply_s)                # noted right after the reply's last byte
        self.assertEqual([len(took) for took in self.router.reply_s.values()], [1])

    def test_a_short_question_is_answered_while_another_model_waits(self):
        a = self.engines["A"]
        for _ in range(router_turns.KNOWN):
            self.assertEqual(self.chat("A")[0], 200)
        with mock.patch.object(self.router, "_replica_slots", lambda replica: 2):
            a.release.clear()
            out = {}
            running = self.chat_later("A", out, "long")
            self.wait_until(lambda: a.generating == 1)
            other = self.chat_later("B", out)
            self.wait_until(lambda: self.queued() == ["B"])
            short = self.chat_later("A", out, "short")
            self.wait_until(lambda: self.router.running == 2)       # let go beside the long reply, ahead of B
            self.assertEqual(self.queued(), ["B"])
            third = self.chat_later("A", out, "third")       # no free slot: it waits
            self.wait_until(lambda: self.queued() == ["B", "A"])
            self.assertEqual(self.order(), [("start", "A")])
            a.release.set()
            for t in (running, other, short, third):
                t.join(10)
        self.assertEqual({k: v[0] for k, v in out.items()}, {"long": 200, "short": 200, "third": 200, "B": 200})
        self.assertEqual(self.order(), [("start", "A"), ("end", "A"), ("start", "B")])
        self.assertEqual(self.router.swaps, 2)


if __name__ == "__main__":
    unittest.main()
