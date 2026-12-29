"""A request that waits in the server for others, their pictures or a load, hears something every ten seconds, and one whose
client has left gives its place up."""
import json
import socket
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from serve import handler, service_turn
from serve.engine.beat import Beat, Wait
from serve.engine.errors import ClientGone
from serve.tests.test_concurrency import Slots
from serve.util.turn import Turn

BEAT, HELD = 0.3, 1.0               # s here: a keep-alive is due, and by when a stream must have heard something
STREAMS = {"/v1/chat/completions": {"messages": [{"role": "user", "content": "red"}]},
           "/v1/messages": {"messages": [{"role": "user", "content": "red"}]},
           "/v1/responses": {"input": "red"},
           "/v1/completions": {"prompt": "red"},
           "/api/extra/generate/stream": {"prompt": "red", "max_length": 9}}


class Waits(Slots):
    def setUp(self):
        for where, name, value in ((service_turn, "QUEUE_BEAT_S", BEAT), (handler, "QUEUE_BEAT_S", BEAT), (Wait, "EVERY_S", BEAT), (Wait, "LOOK_S", 0.1)):
            patch = mock.patch.object(where, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.start({"red": "Red answer."})

    def open(self, path):
        body = json.dumps({"model": "basalt", "max_tokens": 200, "stream": True, **STREAMS[path]}).encode()
        s = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        self.addCleanup(s.close)
        s.sendall(b"POST %s HTTP/1.0\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n"
                  % (path.encode(), len(body)) + body)
        return s

    def ended(self, within):
        end = time.monotonic() + within
        while any(t.name.endswith("(process_request_thread)") for t in threading.enumerate()):
            self.assertLess(time.monotonic(), end, "the request still waits")
            time.sleep(0.01)

    def test_every_stream_hears_something_while_the_turn_is_taken(self):
        for path in STREAMS:
            for loaded in (True, False):                # False: it waits where the model is loaded, before its prompt is made
                with self.subTest(path=path, loaded=loaded):
                    self.svc.loaded = lambda loaded=loaded: loaded
                    with self.svc.fifo:
                        s, t0, got = self.open(path), time.monotonic(), b""
                        while not got.partition(b"\r\n\r\n")[2]:
                            got += s.recv(1 << 16) or self.fail(got)
                        self.assertLess(time.monotonic() - t0, HELD)
                        self.assertIn(b"text/event-stream", got)
                        self.assertEqual(self.engine.requests, [])
                        self.svc.loaded = lambda: True
                    while part := s.recv(1 << 16):
                        got += part
                    self.assertNotIn(b"server_error", got)
                    self.ended(5)
                    self.assertEqual(len(self.engine.requests), 1)
                    self.engine.requests.clear()

    def test_a_client_that_leaves_gives_its_place_up(self):
        for path in STREAMS:
            for loaded in (True, False):
                with self.subTest(path=path, loaded=loaded), self.svc.fifo:
                    self.svc.loaded = lambda loaded=loaded: loaded
                    s = self.open(path)
                    s.recv(1 << 16)
                    s.close()
                    self.ended(1.0)                     # the turn is still taken
                    self.assertEqual((self.svc.live_reqs, self.svc.status["queued"], self.svc.status["busy"]), ({}, 0, False))
        self.assertEqual(self.engine.requests, [])

    def test_a_raw_request_is_known_before_it_loads_the_model(self):
        # an unload or a resize looks for running requests: one that is about to use the engine has to be among them
        seen = []
        ensure = self.svc.ensure_loaded
        self.svc.ensure_loaded = lambda *a: seen.append(len(self.svc.live_reqs)) or ensure(*a)
        for path in ("/v1/completions", "/v1/chat/completions"):
            while self.open(path).recv(1 << 16):
                break
            self.ended(5)
        self.assertEqual(seen, [1, 1])

    def test_whether_a_loaded_engine_reads_video_is_known_at_once(self):
        vision = SimpleNamespace(in_engine=True, alive=lambda: True, video_state=lambda: "on FFmpeg 9")
        self.svc.vision = vision
        self.svc.dialect = mock.Mock(video_pad="<v>")
        with self.svc.fifo:
            asked = threading.Thread(target=lambda: setattr(vision, "answer", self.svc._no_video()), daemon=True)
            asked.start()
            asked.join(1)
            self.assertFalse(asked.is_alive(), "it waits for the turn")
        self.assertIsNone(vision.answer)


class OneWait(unittest.TestCase):
    """serve.engine.beat.Wait"""

    def test_a_keep_alive_when_one_is_due(self):
        sent, clock = [], [0.0]
        with mock.patch("time.monotonic", lambda: clock[0]):
            wait = Wait(threading.Event, Beat(0.0), lambda: sent.append(clock[0]))
            for t in range(0, 36):
                clock[0] = float(t)
                self.assertFalse(wait.left())
            self.assertEqual(sent, [10.0, 20.0, 30.0])

    def test_a_client_that_cannot_be_written_to_has_left(self):
        gone = threading.Event()

        def send():
            raise ConnectionResetError
        wait = Wait(lambda: gone, Beat(time.monotonic() - 60), send)
        self.assertTrue(wait.left())
        self.assertTrue(gone.is_set())

    def test_a_lock_is_waited_for_until_the_client_leaves(self):
        lock, gone = Turn(), threading.Event()
        with mock.patch.object(Wait, "LOOK_S", 0.01), lock:
            threading.Timer(0.1, gone.set).start()
            with self.assertRaises(ClientGone), Wait(lambda: gone).holding(lock):
                self.fail("it got a lock that is taken")
        with Wait().holding(lock):
            self.assertTrue(lock.locked())
        self.assertFalse(lock.locked())

    def test_each_thread_has_its_own(self):
        mine, other = Wait(), []
        mine.set_current()
        self.addCleanup(Wait._of_thread.set, None)
        t = threading.Thread(target=lambda: other.append(Wait.current()))
        t.start()
        t.join()
        self.assertIs(Wait.current(), mine)
        self.assertIsNot(other[0], mine)
        self.assertFalse(other[0].left())


if __name__ == "__main__":
    unittest.main()
