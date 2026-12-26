"""A streamed request hears something at least every ten seconds, also when one wait follows another: all its waits share one
clock. The engine's waits run on a fake clock with a scripted engine, the server's on short real ones."""
import http.client
import itertools
import json
import queue
import threading
import time
import unittest
from unittest import mock

from serve import handler, service as service_module, service_raw, service_turn
from serve.engine.process import ProcessEngine
from serve.engine.slots import AdmissionQueue
from serve.tests.test_concurrency import Slots
from serve.tests.test_queue_keepalive import service

BEAT = 10.0
POLL = 0.5          # how often the waits look, at the latest


class World:
    """The time, and how long each wait of the request still takes. A wait that nobody asked for takes no time."""

    def __init__(self, takes):
        self.now, self.left, self.done = 1000.0, dict(takes), {}

    def clock(self):
        return self.now

    def on(self, name):
        return self.left.get(name, 0.0) > 0

    def wait(self, name, timeout):
        """Wait in `name` for up to `timeout`; the end of it does what `done` says."""
        step = min(timeout, self.left[name])
        self.now += step
        self.left[name] -= step
        if self.left[name] <= 1e-9:
            self.left[name] = 0.0
            self.done.get(name, lambda: None)()


class Lines(queue.Queue):
    """The engine's lines; before each of them it can be quiet for a while."""

    def __init__(self, world):
        super().__init__()
        self.world, self.script = world, []

    def get(self, block=True, timeout=None):
        if not self.script:
            raise AssertionError("the request waits for a line the engine never sends")
        quiet, line = self.script[0]
        if self.world.on(quiet):
            self.world.wait(quiet, min(timeout or 1.0, POLL))
            raise queue.Empty
        self.script.pop(0)
        return line

    def empty(self):
        return True         # nothing is left over from an earlier request

    def qsize(self):
        return len(self.script)


class Batch(unittest.TestCase):
    """The waits of a request on an engine with slots, in the order they come."""

    # the held prompts' table, another prompt with the same start, the control lines, a slot, the control lines again, a quiet
    # read that ends without room, the wait for room, the control lines, the read, the first words
    WAITS = ("table", "start", "control", "slot", "control 2", "read", "room", "control 3", "read 2", "words")

    def engine(self, w):
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.ctl, e.slot_cv, e.admission = threading.Lock(), threading.Condition(), AdmissionQueue()
        e.batch, e.gen, e.max_context, e.silence_s = 2, 1, 4096, 300.0
        e.info, e.last, e._yielded = {"continuous": 1}, None, None
        e.slot_held, e.slot_epoch, e.slot_used, e.slot_thread = [0, 0], [0, 0], [0.0, 0.0], [None, None]
        e.slot_order, e.slot_owner = [0, 1], {}
        e.slot_busy = [w.on("slot"), True]              # slot 1 runs another request
        e.slot_ends = e.waiting = e.ctl_epoch = 0
        e.wait_lens = []
        e.alive = lambda: True
        e._meet = lambda handle, born: ([0, 0], set())
        e._begin_prefix = lambda *a, **kw: ({"handle": 1, "gen": 1}, 3)
        e._hold_prompt = lambda *a, **kw: (1, 3, 1)
        e._prefix_blocked = lambda flight: w.on("start")
        e._send = lambda line, **kw: self.sent.append(line)
        e.prompt_permits = {object(): 1 for _ in range(64 + 4 * e.batch)} if w.on("table") else {}
        e.lines = Lines(w)
        e.lines.script = ([("read", "BWAIT 0")] if w.on("room") else []) + [
            ("read 2" if w.on("room") else "read", "DONE 0 3 1.0 0.0 length 0 0 0"), ("", "BADM 0 2")]
        e.slot_q = [Lines(w), Lines(w)]
        e.slot_q[0].script = [("words", "BT 0 65"), ("", "BDONE 0 1 length 1.0 0 0 1")]
        self.sent = []

        class Control:                                  # another request has the control lines
            def __init__(self):
                self.turns, self.held = iter(("control", "control 2", "control 3")), False
                self.name = next(self.turns)

            def acquire(self, blocking=True, timeout=None):
                if w.on(self.name):
                    w.wait(self.name, timeout)
                    return False
                self.name, self.held = next(self.turns, ""), True
                return True

            def release(self):
                self.held = False

            def locked(self):
                return self.held

        e.ctl = Control()

        def cv_wait(timeout=None):
            for name, here in (("table", e.prompt_waiting), ("start", getattr(e, "prefix_waiting", 0)),
                               ("control", False), ("slot", all(e.slot_busy)), ("room", bool(e.admission.room))):
                if here and w.on(name):
                    return w.wait(name, timeout)
            return None                                 # woken for nothing

        w.done = {"table": e.prompt_permits.clear, "slot": lambda: e.slot_busy.__setitem__(0, False),
                  "room": lambda: setattr(e, "slot_ends", e.slot_ends + 1)}
        e.slot_cv.wait = cv_wait
        if not w.on("slot"):                            # the lines are taken once only when a slot is free
            e.ctl.turns = iter(("control 3",))
        return e

    def silence(self, takes):
        """The longest time the client heard nothing, and the tokens of the reply."""
        w = World(takes)
        heard, longest, tokens = w.now, 0.0, []
        with mock.patch("time.monotonic", w.clock):
            for x in self.engine(w).generate_batched([1, 2, 3], 1, {}, threading.Event()):
                longest, heard = max(longest, w.now - heard), w.now
                if x is not None:
                    tokens.append(int(x))
        self.assertEqual({k: v for k, v in w.left.items() if v}, {}, "a wait of the test never came")
        return longest, tokens

    def test_each_pair_of_waits(self):
        for a, b in itertools.combinations(self.WAITS, 2):
            takes = {a: 9.0, b: 9.0}
            if "control 2" in takes:
                takes.setdefault("slot", 0.01)          # they are taken again only after a wait for a slot
            if {"control 3", "read 2"} & set(takes):
                takes.setdefault("room", 0.01)
            with self.subTest(first=a, then=b):
                longest, tokens = self.silence(takes)
                self.assertEqual(tokens, [65])
                self.assertLessEqual(longest, BEAT + POLL)

    def test_all_of_them_and_long_ones(self):
        for each in (3.0, 9.0, 25.0):
            with self.subTest(each=each):
                longest, tokens = self.silence(dict.fromkeys(self.WAITS, each))
                self.assertEqual(tokens, [65])
                self.assertLessEqual(longest, BEAT + POLL)

    def test_a_request_that_waits_for_nothing_gets_no_keep_alives_but_its_first(self):
        w = World({})
        with mock.patch("time.monotonic", w.clock):
            self.assertEqual(list(self.engine(w).generate_batched([1, 2, 3], 1, {}, threading.Event())), [65])

    def test_windows_without_a_word_are_no_sign_of_life(self):
        w, longest = World({"words": 25.0}), 0.0
        heard = w.now
        with mock.patch("time.monotonic", w.clock):
            e = self.engine(w)
            get = e.slot_q[0].get

            def empty_windows(block=True, timeout=None):    # the slot answers all the time, without a token
                try:
                    return get(block, timeout)
                except queue.Empty:
                    return "BT 0"

            e.slot_q[0].get = empty_windows
            for _ in e.generate_batched([1, 2, 3], 1, {}, threading.Event()):
                longest, heard = max(longest, w.now - heard), w.now
        self.assertLessEqual(longest, BEAT + POLL)


class Server(unittest.TestCase):
    """The waits in the server go on with the time the router handed over, and hand it to the engine."""

    def first_ping(self, raw, waits, quiet):
        """Seconds to the first keep-alive of a request whose client has heard nothing for `quiet` s, waiting in `waits`."""
        from serve.engine.beat import Beat
        svc, tok = service("</think>\n\nok")
        svc.request_ctx.beat = Beat(time.monotonic() - quiet)
        if waits == "turn":
            svc.fifo.acquire()
        else:
            svc.vram_queued = {"reserve_mib": 1}
        gen = svc.run_raw(tok.encode("hi"), 9, {}, threading.Event()) if raw else \
            svc.run(tok.encode("hi"), True, None, 9, {}, threading.Event())
        t0 = time.monotonic()
        with mock.patch.object(service_turn, "QUEUE_BEAT_S", 2.0), mock.patch.object(service_raw, "QUEUE_BEAT_S", 2.0):
            self.assertEqual(next(gen)[0], "ping")
        took = time.monotonic() - t0
        if waits == "turn":
            svc.fifo.release()
        else:
            svc.vram_queued = None
        given = []
        generate = svc.engine.generate
        svc.engine.generate = lambda ids, max_new, sampling, cancel, embeddings=None, session=None, stamps=None: \
            given.append(stamps) or generate(ids, max_new, sampling, cancel, embeddings, session, stamps)
        list(gen)
        self.assertIs(given[0]["beat"], svc.request_ctx.beat)
        return took

    def test_a_wait_in_the_server_goes_on_with_the_routers_time(self):
        for raw in (False, True):
            for waits in ("turn", "resize"):
                with self.subTest(raw=raw, waits=waits):
                    self.assertLess(self.first_ping(raw, waits, quiet=1.9), 1.0)

    def test_text_that_is_held_back_is_no_sign_of_life(self):
        """The engine wrote tokens the client did not get (the start of a tool call): the next quiet wait counts from the last
        thing it did get."""
        svc, tok = service("</think>\n\n<tool_call>\n<function=put>")
        beats, written = [], []

        def generate(ids, max_new, sampling, cancel, embeddings=None, session=None, stamps=None):
            for t in tok.encode("</think>\n\nok<tool_call>\n<function=put>\n", parse_special=True):
                written.append(t)
                stamps["beat"].heard(time.monotonic())      # as the engine does with each token
                yield t
                beats.append(stamps["beat"].at)

        svc.engine.generate = generate
        got = []
        for _ in svc.run(tok.encode("hi"), True, [{"name": "put", "parameters": {"properties": {}}}], 99, {}, threading.Event()):
            got.append(len(written))                        # an event for the client, after so many tokens
        quiet = [i for i in range(1, len(beats)) if not {i, i + 1} & set(got)]     # this token and the one before gave nothing
        self.assertGreater(len(quiet), 5)
        for i in quiet:
            self.assertEqual(beats[i], beats[i - 1])


class Streams(Slots):
    """Over the wire: a stream that waits before its prompt is counted gets its headers and keep-alives."""
    PATHS = {"/v1/completions": {"prompt": "slow"},
             "/api/extra/generate/stream": {"prompt": "slow", "max_length": 9},
             "/v1/chat/completions": {"messages": [{"role": "user", "content": "slow"}]},
             "/v1/messages": {"messages": [{"role": "user", "content": "slow"}]},
             "/v1/responses": {"input": "slow"}}

    def setUp(self):
        self.start({"slow": "x" * 60}, delay=0.0)
        self.engine.takes_text = True                       # its prompts are counted by the engine
        for where in (handler, service_turn, service_raw):
            patch = mock.patch.object(where, "QUEUE_BEAT_S", 0.1)
            patch.start()
            self.addCleanup(patch.stop)

    def stream(self, path, **more):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
        self.addCleanup(c.close)
        c.request("POST", path, body=json.dumps({"model": "basalt", "max_tokens": 9, "stream": True, **self.PATHS[path], **more}).encode(),
                  headers={"Content-Type": "application/json"})
        return c

    def test_a_stream_that_waits_for_a_resize(self):
        for path in self.PATHS:
            with self.subTest(path):
                with self.svc.vram_cv:
                    self.svc.vram_queued = {"reserve_mib": 1}       # waits for the running replies, for minutes
                try:
                    r = self.stream(path).getresponse()
                    self.assertEqual((r.status, r.fp.readline()), (200, b": keep-alive\n"))
                    self.assertEqual((r.fp.readline(), r.fp.readline()), (b"\n", b": keep-alive\n"))
                finally:
                    with self.svc.vram_cv:
                        self.svc.vram_queued = None
                        self.svc.vram_cv.notify_all()
                self.assertIn(b"x", r.read())

    def test_a_prompt_over_the_context_is_still_an_error_of_its_own(self):
        """No headers before the prompt is counted when nothing waits, however long the request took to get there."""
        def generate(ids, max_new, sampling, cancel, embeddings=None, session=None, stamps=None):
            ids.settle(9999, max_new, 4096)
            yield None

        self.engine.generate = generate
        with mock.patch.object(self.svc, "load", lambda: time.sleep(0.3)):      # a model that loads first
            for path in self.PATHS:
                with self.subTest(path):
                    self.assertEqual(self.stream(path).getresponse().status, 400)


class CallsSentWhole(Slots):
    """/v1/responses sends the call of a custom tool and of tool_search in one piece at its end: while the model writes it the
    client gets keep-alives, as it would for text the server holds back."""
    LINES = 60
    TOOLS = {"custom_tool_call": {"type": "custom", "name": "slow_patch", "description": "patch"},
             "tool_search_call": {"type": "tool_search", "execution": "client"}}

    def stream(self, item, **more):
        """The reply's lines from the call's start to its end, `item` the call's type."""
        name, field = ("slow_patch", "input") if item == "custom_tool_call" else ("tool_search", "query")
        body = "".join(f"+line {i}\n" for i in range(self.LINES))
        self.start({"slow": f"<tool_call>\n<function={name}>\n<parameter={field}>\n{body}</parameter>\n</function>\n</tool_call>"}, **more)
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        self.addCleanup(c.close)
        c.request("POST", "/v1/responses", headers={"Content-Type": "application/json"}, body=json.dumps(
            {"model": "basalt", "input": "slow", "stream": True, "max_output_tokens": 5000, "tools": [self.TOOLS[item]]}).encode())
        lines = c.getresponse().read().decode().splitlines()
        marks = [i for i, x in enumerate(lines) if f'"type": "{item}"' in x and "response.output_item." in x]
        self.assertEqual(len(marks), 2)
        self.assertIn("+line 59", lines[marks[1]])
        return lines[marks[0]:marks[1]]

    def test_the_client_hears_something_while_the_call_is_written(self):
        for item in self.TOOLS:
            with self.subTest(item), mock.patch.object(service_module, "KEEPALIVE_S", 0.05):
                got = self.stream(item, delay=0.002)        # over a second for the call's 500 tokens and more
                self.assertGreater(got.count(": keep-alive"), 5)

    def test_a_wait_after_it_counts_from_the_last_thing_the_client_got(self):
        """The engine may pause in the middle of the call: its wait goes on with the silence there was already."""
        for item in self.TOOLS:
            with self.subTest(item):
                beats, real = [], self.Engine.generate

                def generate(engine, *a, stamps=None, **kw):
                    for t in real(engine, *a, stamps=stamps, **kw):
                        stamps["beat"].heard(time.monotonic())      # as the engine does with each token
                        yield t
                        beats.append(stamps["beat"].at)

                with mock.patch.object(self.Engine, "generate", generate):
                    self.stream(item, delay=0.0)
                body = beats[-300:-40]                              # inside the call
                self.assertEqual(body, body[:1] * 260)


if __name__ == "__main__":
    unittest.main()
