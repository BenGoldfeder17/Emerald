"""While a request's pictures are read, the other requests go on: those that need nothing of the encoder do not wait for its
turn, the rest hear something, and an engine that ends meanwhile costs its own request alone."""
import base64
import contextlib
import http.client
import io
import json
import socket
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from serve import handler, service_turn
from serve.engine import encode_groups, image_source, suspend
from serve.engine.beat import Beat, Wait
from serve.engine.errors import EngineDied
from serve.engine.process_run import EngineRun
from serve.engine.slots import LineOrder, LineWaiter
from serve.engine.vision import EngineVision
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.router import Router
from serve.service import Service
from serve.tests._media_engine import Owned, World, mark
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"


def picture(n: int) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (64, 64), (n % 256, n // 256, 9)).save(out, "PNG")
    return out.getvalue()


def clip(n: int) -> bytes:
    return b"clip %d" % n


def url(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode()


class Served(unittest.TestCase):
    """The server over HTTP with the scripted engine behind it."""
    BEAT_S, LOOK_S = 0.3, 0.05

    def start(self, **world):
        self.world = World(**world)
        for patch in (mock.patch("serve.engine.lifeline.popen", self.world.popen), mock.patch("serve.engine.process.display_on_first"),
                      mock.patch.object(Beat.due, "__defaults__", (self.BEAT_S,)), mock.patch.object(Beat.left, "__defaults__", (self.BEAT_S,)),
                      mock.patch.object(Wait, "EVERY_S", self.BEAT_S), mock.patch.object(Wait, "LOOK_S", self.LOOK_S),
                      mock.patch.object(service_turn, "QUEUE_BEAT_S", self.BEAT_S), mock.patch.object(handler, "QUEUE_BEAT_S", self.BEAT_S),
                      # the driver can put a process to sleep, as on Linux
                      mock.patch.object(suspend, "available", lambda: True), mock.patch.object(suspend, "suspend", lambda pid: None),
                      mock.patch.object(suspend, "resume", lambda pid: None), mock.patch.object(Service, "_sleep_fits", lambda svc: None)):
            self.enterContext(patch)
        self.said = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.engine, self.vision, tok = self.world.engine(), EngineVision({}), ByteTokenizer()
        self.vision.attach(self.engine)
        self.vision.lock = self.world.vision_lock = Owned()
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(TEMPLATE), vision=self.vision)
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.vision._close_workdir)
        self.addCleanup(self.engine.unload)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    @staticmethod
    def body(n, pictures=(), clips=(), stream=False, words=0, model="basalt") -> dict:
        parts = [{"type": "image_url", "image_url": {"url": url(p)}} for p in pictures]
        parts += [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(c).decode()}} for c in clips]
        return {"model": model, "max_tokens": 4000, "stream": stream, "reasoning_effort": "none",
                "messages": [{"role": "user", "content": [*parts, {"type": "text", "text": "word " * words + f"<<{n}>>"}]}]}

    @staticmethod
    def expected(n, pictures=(), clips=()) -> str:
        return f"r{n}:" + "".join(mark(data) for data in (*pictures, *clips)) + "."

    def open(self, body, path="/v1/chat/completions", timeout=30):
        data = json.dumps(body).encode()
        s = socket.create_connection(self.httpd.server_address, timeout=timeout)
        self.addCleanup(s.close)
        s.sendall(b"POST %s HTTP/1.0\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n"
                  % (path.encode(), len(data)) + data)
        return s

    @staticmethod
    def text_of(raw: bytes) -> tuple[int, str]:
        """(status, the reply's text or its error's message) of a whole answer, streamed or not."""
        head, _, data = raw.partition(b"\r\n\r\n")
        status = int(head.split()[1])
        if b"event-stream" not in head:
            obj = json.loads(data)
            if "error" in obj:
                return status, obj["error"]["message"]
            choice = obj["choices"][0]
            return status, choice["message"]["content"] if "message" in choice else choice["text"]
        text = ""
        for line in data.split(b"\n"):
            if line.startswith(b"data: {"):
                obj = json.loads(line[6:])
                if "error" in obj:
                    return 500, obj["error"]["message"]
                text += obj["choices"][0].get("text") or obj["choices"][0].get("delta", {}).get("content") or ""
        return status, text

    def finish(self, s) -> bytes:
        got = b""
        while part := s.recv(1 << 16):
            got += part
        return got

    def ask(self, n, pictures=(), clips=(), **kw) -> tuple[int, str]:
        return self.text_of(self.finish(self.open(self.body(n, pictures, clips, **kw))))

    def count(self, pictures):
        """POST /v1/messages/count_tokens."""
        parts = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(p).decode()}} for p in pictures]
        return self.finish(self.open({"model": "basalt", "messages": [{"role": "user", "content": parts}]}, "/v1/messages/count_tokens"))

    def beside(self, *a, **kw):
        """A request in a thread of its own; its answer is in the list once the thread has ended."""
        out = []
        t = threading.Thread(target=lambda: out.append(self.ask(*a, **kw)), daemon=True)
        t.start()
        self.addCleanup(t.join, 20)
        return t, out

    def until(self, what, within=10.0):
        end = time.monotonic() + within
        while not what():
            self.assertLess(time.monotonic(), end, "it did not happen")
            time.sleep(0.002)

    def encodes(self) -> int:
        return sum(word.startswith("ENC") for _, word in self.world.log)

    def replies(self) -> int:
        return sum("GEN" in word for _, word in self.world.log)

    def assertClean(self):
        self.until(lambda: not self.svc.live_reqs and not self.svc.images_waiting and not self.vision.pinned)
        self.assertEqual(self.world.faults, [])
        self.assertFalse(self.svc.encoding)
        for lock in (self.svc.fifo, self.engine.ctl, self.vision.lock):
            self.until(lambda lock=lock: not lock.locked())
        self.assertEqual((self.engine.waiting, self.engine.wait_lens), (0, []))
        # (a request whose client left before its reply began drops its file as the last thing it does)
        self.until(lambda: not [p for p in self.vision.dir.iterdir() if p.suffix in (".img", ".vid", ".part") or p.name.startswith("req-")])


class Beside(Served):
    def test_a_text_beside_an_encode_waits_in_the_engines_line(self):
        # it does not stand at the turn: a stream has its headers and its first sign of life at once
        self.start(picture_s=0.4)
        reading, out = self.beside(1, [picture(n) for n in range(3)])
        self.until(self.encodes)
        s, t0 = self.open(self.body(2, stream=True)), time.monotonic()
        self.assertIn(b"200 OK", s.recv(1 << 12))
        self.assertLess(time.monotonic() - t0, 0.3)
        self.until(lambda: self.engine.waiting == 1)
        self.assertTrue(self.svc.fifo.locked())
        self.assertEqual(self.text_of(b"HTTP/1.0 200 OK\r\nevent-stream\r\n\r\n" + self.finish(s)), (200, "r2:."))
        reading.join(10)
        self.assertEqual(out, [(200, self.expected(1, [picture(n) for n in range(3)]))])
        self.assertClean()

    def test_pictures_read_already_wait_for_nobody(self):
        self.start()
        seen, video = [picture(1), picture(2)], [clip(1)]
        self.assertEqual(self.ask(1, seen, video), (200, self.expected(1, seen, video)))
        for named in (True, False):                     # the engine has read them, or it has not and their rows go along
            if not named:
                self.vision.seen.clear()
            with self.svc.fifo, self.engine.ctl, self.subTest(named=named):
                done = []
                t = threading.Thread(target=lambda done=done: done.append(self.svc._encode_items(
                    [{"type": "image", "source": url(p)} for p in seen] + [{"type": "video", "source": "data:video/mp4;base64," + base64.b64encode(video[0]).decode()}],
                    [url(p) for p in seen], video, None)), daemon=True)
                t.start()
                t.join(2)
                self.assertTrue(done, "it waits for the turn or the engine's lines")
        self.assertEqual(self.encodes(), 2)

    def test_the_client_whose_pictures_wait_or_are_read_hears_something(self):
        self.start(picture_s=0.8)
        for n, held in enumerate((self.svc.fifo, self.engine.ctl, contextlib.nullcontext()), 1):     # its turn, the engine's lines, the encode itself
            with self.subTest(n=n):
                with held:
                    s, t0, got = self.open(self.body(n, [picture(n)], stream=True)), time.monotonic(), b""
                    while b": keep-alive" not in got:
                        got += s.recv(1 << 12) or self.fail(got)
                    self.assertLess(time.monotonic() - t0, 1.2)         # the line for the engine looks every half second
                self.assertEqual(self.text_of(got + self.finish(s)), (200, self.expected(n, [picture(n)])))
        self.assertClean()

    def test_a_refusal_is_a_400_before_the_first_sign_of_life_and_an_event_after_it(self):
        self.start(picture_s=0.0)
        bad = picture(1) + b"bad"
        for path, extra, error in (("/v1/chat/completions", {}, b'data: {"error": '), ("/v1/messages", {}, b"event: error\ndata: "),
                                   ("/v1/responses", {}, b"event: error\ndata: ")):
            if path == "/v1/chat/completions":
                body = self.body(1, [bad], stream=True)
            elif path == "/v1/messages":
                body = {"model": "basalt", "max_tokens": 9, "stream": True, "messages": [{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(bad).decode()}}]}]}
            else:
                body = {"model": "basalt", "stream": True, "input": [{"role": "user", "content": [
                    {"type": "input_image", "image_url": url(bad)}]}]}
            for picture_s in (0.0, 0.7):
                with self.subTest(path=path, picture_s=picture_s):
                    self.world.picture_s = picture_s
                    got = self.finish(self.open(body, path))
                    self.assertIn(b"the image could not be read: bad PNG", got)
                    if picture_s:
                        self.assertIn(b"200 OK", got)
                        self.assertIn(error, got)
                    else:
                        self.assertIn(b" 400 ", got.splitlines()[0])
        self.assertClean()

    def test_a_client_that_leaves_stops_its_encode(self):
        self.start(picture_s=0.5)
        s = self.open(self.body(1, [picture(n) for n in range(20)], stream=True))
        self.until(self.encodes)
        s.close()
        t0 = time.monotonic()
        self.until(lambda: self.world.children[0].answering is None)
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertEqual(self.ask(2, [picture(0)]), (200, self.expected(2, [picture(0)])))      # what it left is nobody's
        self.assertClean()

    def test_what_was_finished_before_a_stop_is_kept(self):
        self.start(picture_s=0.1)
        many = [picture(n) for n in range(10)]
        s = self.open(self.body(1, many, stream=True))
        self.until(self.encodes)
        time.sleep(0.55)                                            # five are finished, or four on a busy machine
        s.close()
        self.until(lambda: self.world.children[0].answering is None)
        self.until(lambda: not self.vision.pinned)
        self.assertGreaterEqual(len(self.vision.cache), 2)
        self.assertLess(len(self.vision.cache), 10)
        kept = set(self.vision.cache)
        self.assertEqual(self.ask(2, many), (200, self.expected(2, many)))
        self.assertLessEqual(kept, set(self.vision.cache))
        self.assertEqual(self.world.pictures, 10)                   # none was read twice
        self.assertClean()

    def test_a_program_that_gives_up_by_its_clock_and_asks_again_gets_on(self):
        # no stream: it hears nothing, leaves after 1 s, and the encode takes 1.25 s
        for slots in (4, 0):
            for pictures, clips, each in (([picture(1), picture(2)], [], 0.62), ([], [clip(1)], 0.25)):
                with self.subTest(slots=slots, clips=bool(clips)):
                    self.start(slots=slots, picture_s=each)
                    self.ask(9)
                    runs = self.replies()
                    for tries in range(1, 6):
                        s = self.open(self.body(tries, pictures, clips), timeout=1.0)
                        try:
                            got = self.text_of(self.finish(s))
                            break
                        except TimeoutError:
                            s.close()
                    else:
                        self.fail(f"no answer in {tries} tries, {self.encodes()} encodes begun")
                    self.assertEqual(got, (200, self.expected(tries, pictures, clips)))
                    self.assertEqual((self.encodes(), self.replies() - runs), (1, 1))    # those that left got no reply either
                    self.assertClean()

    def test_an_encode_nobody_waits_for_ends_when_others_want_the_engine(self):
        for slots in (4, 0):
            with self.subTest(slots=slots):
                self.start(slots=slots, picture_s=0.3)
                self.ask(9)
                s = self.open(self.body(1, [picture(n) for n in range(20)]))
                self.until(self.encodes)
                s.close()
                time.sleep(0.4)
                self.assertIsNotNone(self.world.children[0].answering)      # it goes on for the next try
                t0 = time.monotonic()
                self.assertEqual(self.ask(2), (200, "r2:."))
                self.assertLess(time.monotonic() - t0, 2.0)
                self.assertClean()

    def left(self, *a, **kw):
        """A request without a stream whose client is gone, and its encode under way."""
        before = self.encodes()
        s = self.open(self.body(*a, **kw))
        self.until(lambda: self.encodes() > before)
        s.close()
        time.sleep(0.3)
        self.assertTrue(any(c.answering for c in self.world.children))   # it goes on for the next try

    def post(self, path) -> bytes:
        return self.finish(self.open({}, path)).split()[1]

    def test_whoever_needs_the_engine_ends_an_encode_nobody_waits_for(self):
        def again(path):                                                # "busy" at first, as beside any request
            self.assertEqual(self.post(path), b"409")
            self.until(lambda: self.post(path) == b"200")
        asks = {"picture": lambda: self.assertEqual(self.ask(2, [picture(2)]), (200, self.expected(2, [picture(2)]))),
                "count": lambda: self.assertIn(b"input_tokens", self.count([picture(2)])),
                "resize": lambda: (self.svc.vram(2048), self.until(lambda: self.svc.vram_reserve == 2048)),
                "unload": lambda: again("/v1/unload"), "sleep": lambda: again("/sleep")}
        for slots in (4, 0):
            for who, ask in asks.items():
                with self.subTest(slots=slots, who=who):
                    self.start(slots=slots, picture_s=0.8)              # a clip takes 4 s
                    self.ask(9)
                    self.left(1, clips=[clip(1)])
                    t0 = time.monotonic()
                    ask()
                    self.assertLess(time.monotonic() - t0, 2.5)
                    self.assertClean()

    def test_another_models_request_ends_an_encode_nobody_waits_for(self):
        self.start(picture_s=0.8)
        self.svc.model = "A"
        other = Service(self.world.engine(), ByteTokenizer(), ChatTemplate.from_file(TEMPLATE), model_name="B")
        self.addCleanup(other.engine.unload)
        router = Router([self.svc, other])
        self.addCleanup(router.stop)
        self.httpd = serve(router, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.assertEqual(self.ask(9, model="A"), (200, "r9:."))
        self.left(1, clips=[clip(1)], model="A")
        t0 = time.monotonic()
        self.assertEqual(self.ask(2, model="B"), (200, "r2:."))
        self.assertLess(time.monotonic() - t0, 2.5)
        self.assertClean()

    def test_a_program_that_comes_back_finds_its_encode_beside_others(self):
        # two clips at a time, and it gives up on both after 1 s; the encode of each takes 1.5 s
        for slots in (4, 0):
            with self.subTest(slots=slots):
                self.start(slots=slots, picture_s=0.3)
                self.ask(9)
                got = {}

                def program(n):
                    for _ in range(6):
                        s = self.open(self.body(n, clips=[clip(n)]), timeout=1.0)
                        try:
                            got[n] = self.text_of(self.finish(s))
                            return
                        except TimeoutError:
                            s.close()
                threads = [threading.Thread(target=program, args=(n,), daemon=True) for n in (1, 2)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(15)
                self.assertEqual(got, {n: (200, self.expected(n, clips=[clip(n)])) for n in (1, 2)})
                self.assertEqual(self.encodes(), 2)
                self.assertClean()

    def test_a_program_that_rests_between_its_tries_gets_on_beside_others(self):
        """Its encode is ended for others once: two such programs ended each other's for ever, and steady texts did the same."""
        for slots in (4, 0):
            for others in ("the same", "texts"):
                with self.subTest(slots=slots, others=others):
                    self.start(slots=slots, picture_s=0.3)              # a clip takes 1.5 s, and the program waits 1 s for it
                    self.ask(9)
                    got, over, limit = {}, threading.Event(), 8

                    def program(n):
                        time.sleep(0.5 * n)
                        for tries in range(1, limit + 1):
                            s = self.open(self.body(n, clips=[clip(n)]), timeout=1.0)
                            try:
                                got[n] = tries, *self.text_of(self.finish(s))
                                return
                            except TimeoutError:
                                s.close()
                            time.sleep(0.4)                             # longer than its encode waits for it

                    def texts():
                        while not over.wait(0.2):
                            self.ask(5)
                    names = (1, 2) if others == "the same" else (1,)
                    threads = [threading.Thread(target=program, args=(n,), daemon=True) for n in names]
                    talk = threading.Thread(target=texts, daemon=True)
                    for t in threads + [talk] * (others == "texts"):
                        t.start()
                    for t in threads:
                        t.join(30)
                    over.set()
                    if others == "texts":
                        talk.join(10)
                    self.assertEqual({n: a[1:] for n, a in got.items()}, {n: (200, self.expected(n, clips=[clip(n)])) for n in names})
                    self.assertLessEqual(max(a[0] for a in got.values()), 5)
                    self.assertClean()

    def test_an_unload_ends_an_encode_that_goes_on_the_second_time(self):
        self.start(picture_s=0.8)                                       # a clip takes 4 s
        self.ask(9)
        self.left(1, clips=[clip(1)])
        self.assertEqual(self.ask(2), (200, "r2:."))                    # which ended it
        self.left(1, clips=[clip(1)])
        t0 = time.monotonic()
        beside, answer = self.beside(3)                                 # waits for the clip this time
        time.sleep(0.3)
        self.assertEqual((answer, self.world.children[0].answering is not None), ([], True))
        self.until(lambda: self.post("/v1/unload") == b"200" or answer)
        beside.join(20)
        self.assertEqual(answer, [(200, "r3:.")])
        self.assertLess(time.monotonic() - t0, 2.5)
        self.assertClean()

    def test_an_engine_that_ends_during_an_encode_costs_that_request_alone(self):
        self.start(picture_s=0.5)
        self.svc.vram_reserve = 2048
        reading, out = self.beside(1, [picture(n) for n in range(4)])
        self.until(self.encodes)
        texts = [self.beside(n, stream=n % 2 == 0) for n in range(2, 5)]
        self.until(lambda: self.engine.waiting == 3)                # they have passed the turn
        self.world.children[0].kill()
        for t, _ in (*texts, (reading, out)):
            t.join(10)
        self.assertEqual(out[0][0], 503, out)
        self.assertEqual([got for _, got in texts], [[(200, f"r{n}:.")] for n in range(2, 5)])
        self.assertEqual(len(self.world.children), 2)
        self.assertClean()

    def test_pictures_that_only_waited_while_the_engine_ended_go_to_the_next(self):
        # they stand at the engine's lines behind a long read, and nothing of them was sent
        for stream in (False, True):
            for pictures, clips in (([picture(1), picture(2)], []), ([], [clip(1)])):
                with self.subTest(stream=stream, clips=bool(clips)):
                    self.start(picture_s=0.02)
                    with self.engine.ctl:
                        reading, out = self.beside(1, pictures, clips, stream=stream)
                        self.until(lambda: self.engine.waiting == 1)
                        text, said = self.beside(2)
                        self.until(lambda: self.engine.waiting == 2)
                        self.world.children[0].kill()
                        self.world.children[0].wait(5)
                    reading.join(10)
                    text.join(10)
                    self.assertEqual((out, said), ([(200, self.expected(1, pictures, clips))], [(200, "r2:.")]))
                    self.assertEqual((self.encodes(), len(self.world.children)), (1, 2))
                    self.assertClean()

    def test_an_engine_that_does_not_come_back_costs_a_waiting_picture_one_try(self):
        self.start(picture_s=0.02)
        self.ask(9)
        with self.engine.ctl:
            reading, out = self.beside(1, [picture(1)])
            self.until(lambda: self.engine.waiting == 1)
            self.svc.ensure_loaded = mock.Mock(side_effect=EngineDied("no engine today"))
            self.world.children[0].kill()
            self.world.children[0].wait(5)
        reading.join(10)
        self.assertEqual(out[0][0], 503)
        self.assertIn("no engine today", out[0][1])
        self.svc.ensure_loaded.assert_called_once_with(0)
        self.assertClean()

    def test_with_one_place_a_text_waits_for_the_turn_and_hears_something(self):
        self.start(slots=0, picture_s=0.4)
        reading, out = self.beside(1, [picture(n) for n in range(3)])
        self.until(self.encodes)
        s, t0 = self.open(self.body(2, stream=True)), time.monotonic()
        got = b""
        while not got.partition(b"\r\n\r\n")[2]:
            got += s.recv(1 << 12)
        self.assertLess(time.monotonic() - t0, 0.8)
        self.assertEqual(self.text_of(got + self.finish(s)), (200, "r2:."))
        reading.join(10)
        self.assertEqual(out[0][0], 200)
        self.assertClean()

    def test_with_one_place_and_steady_texts_a_picture_gets_its_turn(self):
        # texts wait for the turn ten seconds at a stretch, a picture, its count and a load look at their client meanwhile
        self.start(slots=0, reply_s=0.08)
        self.ask(1)
        over, numbers = threading.Event(), iter(range(100, 10_000))

        def texts():
            while not over.is_set():
                self.ask(next(numbers))
        clients = [threading.Thread(target=texts, daemon=True) for _ in range(3)]
        for t in clients:
            t.start()
        self.until(lambda: self.svc.status["queued"] == 2)
        count = {"model": "basalt", "messages": [{"role": "user", "content": [{"type": "image", "source": {
            "type": "base64", "media_type": "image/png", "data": base64.b64encode(picture(2)).decode()}}]}]}

        def load():                                                 # as Service.load where it has something to do
            with Wait.current().holding(self.svc.fifo):
                pass
        try:
            for what, ask in (("chat", lambda: self.ask(2, [picture(1)])), ("count", lambda: self.finish(self.open(count, "/v1/messages/count_tokens"))),
                              ("load", load)):
                with self.subTest(what=what):
                    before = sum(word == "GEN" for _, word in self.world.log)
                    t = threading.Thread(target=ask, daemon=True)
                    t.start()
                    t.join(4)
                    texts_before = sum(word == "GEN" for _, word in self.world.log) - before
                    self.assertFalse(t.is_alive(), f"it got no turn, {texts_before} texts did")
                    self.assertLessEqual(texts_before, 12)          # three wait before it, for the encode and again for the reply
        finally:
            over.set()
        for t in clients:
            t.join(10)
        self.assertClean()

    def test_a_resize_beside_steady_counts_of_new_pictures_gets_its_turn(self):
        # new texts wait for the resize, new pictures do not
        self.start(picture_s=0.03)
        self.ask(1)
        over, numbers = threading.Event(), iter(range(100, 10_000))

        def counts():
            while not over.is_set():
                self.count([picture(next(numbers)) for _ in range(4)])
        clients = [threading.Thread(target=counts, daemon=True) for _ in range(3)]
        for t in clients:
            t.start()
        self.until(lambda: len(self.svc.fifo._line) == 2)
        try:
            for reserve in (2000, 2001):
                before = self.encodes()
                self.assertEqual(self.svc.vram(reserve)["status"], "pending")
                text, out = self.beside(reserve)
                text.join(5)
                self.assertEqual((out, self.svc.vram_reserve), ([(200, f"r{reserve}:.")], reserve))
                self.assertLessEqual(self.encodes() - before, 12)       # three before the resize, as many before the text's reply
        finally:
            over.set()
        for t in clients:
            t.join(10)
        self.assertClean()

    def test_a_picture_two_requests_send_at_once_is_encoded_once(self):
        self.start()
        self.ask(9)
        with self.svc.fifo:                                         # neither knows of the other when it comes
            asked = [self.beside(n, [picture(1)]) for n in (1, 2)]
            self.until(lambda: len(self.svc.fifo._line) == 2)
        for n, (t, out) in enumerate(asked, 1):
            t.join(10)
            self.assertEqual(out, [(200, self.expected(n, [picture(1)]))])
        self.assertEqual(self.encodes(), 1)
        self.assertClean()

    def test_an_encode_reads_the_lines_of_its_own_engine(self):
        # a running request holds no turn: the engine may be started again while its encode still reads the last one's answer
        self.start(picture_s=0.4)
        self.ask(9)
        img, part, out = self.vision.dir / "a.img", self.vision.dir / "a.part", []
        img.write_bytes(picture(1))
        t = threading.Thread(target=lambda: out.extend(self.engine.encode_images([(img, part)])), daemon=True)
        t.start()
        self.until(self.encodes)
        mine, other = self.engine._run, EngineRun(ended=False)
        other.lines.put("ENC OK 9 9 9 9\n")
        self.engine._run = other
        t.join(5)
        self.engine._run = mine
        self.assertEqual((out, other.lines.qsize()), (["OK 4 2 2 5 fit=64x64"], 1))
        for f in (img, part):
            f.unlink()
        self.assertClean()

    def test_rows_a_running_request_has_to_send_again(self):
        # the engine has forgotten the pictures: the request that runs takes the lines alone, also while another waits for its turn
        self.start(picture_s=0.02)
        seen = [picture(1), picture(2)]
        self.ask(1, seen)
        self.world.forgets = 1.0
        self.vision.cache_limit = 0
        self.vision._unpin([])                                      # nothing is cached: they are encoded again
        self.assertEqual(self.vision.cache, {})
        others = [self.beside(n, [picture(10 + n)]) for n in range(2, 5)]
        self.assertEqual(self.ask(9, seen), (200, self.expected(9, seen)))
        for n, (t, out) in enumerate(others, 2):
            t.join(10)
            self.assertEqual(out, [(200, self.expected(n, [picture(10 + n)]))])
        self.assertClean()


class Sources(Served):
    """Pictures, clips and documents by URL, read from a slow host before the request has its turn."""

    def start(self, **world):
        super().start(**world)
        self.read = []

        def slow(source, allowed, watch, kind):
            self.read.append(source)
            time.sleep(0.5)
            n = int(source.rpartition("/")[2])
            return clip(n) if kind is image_source.VIDEO else b"some words" if n > 99 else picture(n)
        self.enterContext(mock.patch.object(image_source, "_read_local_url", slow))

    def asks(self, stream=True) -> list:
        """(path, body, what the reply says): four slow sources each."""
        urls = [f"http://127.0.0.1:9/{n}" for n in range(1, 5)]
        chat, video, pages = self.body(1, stream=stream), self.body(1, stream=stream), []
        chat["messages"][0]["content"] = [{"type": "image_url", "image_url": {"url": u}} for u in urls] + chat["messages"][0]["content"]
        video["messages"][0]["content"] = [{"type": "video_url", "video_url": {"url": u}} for u in urls] + video["messages"][0]["content"]
        pages = [{"type": "document", "source": {"type": "url", "url": f"http://127.0.0.1:9/{n}"}, "title": f"{n}.txt"} for n in range(100, 104)]
        return [("/v1/chat/completions", chat, [picture(n) for n in range(1, 5)]), ("/v1/chat/completions", video, [clip(n) for n in range(1, 5)]),
                ("/v1/messages", {"model": "basalt", "max_tokens": 99, "stream": stream, "messages": [
                    {"role": "user", "content": [*pages, {"type": "text", "text": "<<1>>"}]}]}, [])]

    def test_the_stream_hears_something_while_they_are_read(self):
        for k in range(3):
            with self.subTest(k=k):
                self.start()
                self.ask(9)
                path, body, media = self.asks()[k]
                s, t0 = self.open(body, path), time.monotonic()
                got = s.recv(1 << 12)
                self.assertLess(time.monotonic() - t0, 1.0)
                self.assertIn(b"event-stream", got)
                got += self.finish(s)
                if media:
                    self.assertEqual(self.text_of(got), (200, self.expected(1, media)))
                else:
                    self.assertIn(b"message_stop", got)
                self.assertEqual(len(self.read), 4)
                self.assertClean()

    def test_an_answer_that_begins_while_they_are_read_names_its_request(self):
        """The first sign of life sends the headers, and X-Request-Id is what POST /v1/answer_now takes."""
        pages = [{"type": "input_file", "file_url": f"http://127.0.0.1:9/{n}", "filename": f"{n}.txt"} for n in range(100, 104)]
        response = {"model": "basalt", "stream": True, "input": [{"role": "user", "content": [*pages, {"type": "input_text", "text": "<<1>>"}]}]}
        chat = self.body(1, stream=True)
        chat["messages"][0]["content"] = [{"type": "file", "file": {k: v for k, v in page.items() if k != "type"}} for page in pages] \
            + chat["messages"][0]["content"]
        for path, body in (*((path, body) for path, body, _ in self.asks()), ("/v1/chat/completions", chat), ("/v1/responses", response)):
            with self.subTest(path=path):
                self.start()
                head, _, data = self.finish(self.open(body, path)).partition(b"\r\n\r\n")
                self.assertTrue(data.startswith(b": keep-alive"))
                rid = [line.split(b": ")[1] for line in head.split(b"\r\n") if line.startswith(b"X-Request-Id")]
                self.assertEqual(len(rid), 1, head)
                self.assertIn(rid[0], data)
                self.assertClean()

    def test_a_client_that_leaves_is_noticed_while_they_are_read(self):
        for stream in (True, False):
            for k in range(3):
                with self.subTest(stream=stream, k=k):
                    self.start()
                    path, body, _ = self.asks(stream)[k]
                    s = self.open(body, path)
                    self.until(lambda: self.read)
                    s.close()
                    self.until(lambda: not any(t.name.endswith("(process_request_thread)") for t in threading.enumerate()), within=1.0)
                    self.assertLessEqual(len(self.read), 2)
                    self.assertEqual(self.replies(), 0)
                    self.assertClean()

    def test_a_request_without_a_stream_hears_nothing_after_one_with_a_stream(self):
        # the same connection, so the same thread: the first one's wait is not the second one's
        self.start()
        said = []
        with mock.patch.object(Wait, "say", lambda wait: said.append(wait.send)):
            c = http.client.HTTPConnection(*self.httpd.server_address, timeout=20)
            for stream in (True, False):
                path, body, _ = self.asks(stream)[2]
                said.clear()
                c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
                r = c.getresponse()
                self.assertEqual((r.status, "event-stream" in r.headers["Content-Type"]), (200, stream))
                r.read()
                self.assertTrue(said)
                self.assertEqual({send is not None for send in said}, {stream})
            c.close()


class Line(unittest.TestCase):
    def test_an_encode_counts_for_more_than_an_admission_among_those_it_passes(self):
        text, encode = LineWaiter(8000), LineWaiter(1, weighs=16384)
        self.assertTrue(LineOrder.behind(text, [text, encode]))     # as ever: what reads little goes first
        LineOrder.went(encode, [text, encode])
        again = LineWaiter(1, weighs=16384)
        self.assertTrue(LineOrder.behind(again, [text, again]))     # once
        long = LineWaiter(50_000)
        self.assertEqual([LineOrder.went(e, [long, e]) or LineOrder.behind(e, [long, e]) for e in (LineWaiter(1, weighs=16384) for _ in range(4))],
                         [False, False, False, True])


class Groups(Served):
    def test_an_encode_that_waits_weighs_more_than_it_reads(self):
        self.start()
        with self.engine.ctl:
            t, _ = self.beside(1, [picture(1)])
            self.until(lambda: self.engine.wait_lens)
            self.assertEqual([(w.to_read, w.weighs) for w in self.engine.wait_lens], [(1, 16384)])
        t.join(10)
        self.assertClean()

    def test_a_long_text_is_passed_by_two_groups_at_most(self):
        # each picture is a group; three clients with many of them, and texts that would count as passed 32 times before
        self.start(picture_s=0.02)
        passed = []
        with mock.patch.object(encode_groups, "GROUP_S", 0.0), mock.patch.object(encode_groups, "TURN_GAP_S", 0.002):
            clients = [self.beside(n, [picture(100 * n + k) for k in range(30)]) for n in (1, 2, 3)]
            for _ in range(6):
                before = self.encodes()
                self.until(lambda before=before: self.encodes() > before)
                stood = time.monotonic()
                for _ in self.engine._take_control(threading.Event(), 8000):
                    pass
                passed.append(sum(at > stood and word == "ENC" for at, word in self.world.log))
                self.engine._release_control()
            for n, (t, got) in enumerate(clients, 1):
                t.join(20)
                self.assertEqual(got, [(200, self.expected(n, [picture(100 * n + k) for k in range(30)]))])
        self.assertLessEqual(max(passed), 2)
        self.assertClean()


if __name__ == "__main__":
    unittest.main()
