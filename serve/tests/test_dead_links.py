"""A link that failed is waited for once, not at every message of the chat that holds it; what the turn being asked holds is
asked for each time. Who shares that memory, documents by path of up to 64 MiB, and file numbers of a Responses request."""
from __future__ import annotations

import contextlib
import errno
import http.server
import json
import os
import socket
import tempfile
import threading
import unittest
from unittest import mock

from serve.api import documents
from serve.api.responses import ResponsesError, input_messages
from serve.engine import image_source
from serve.engine.image_source import ImageRefused, ImageSources, load_image
from serve.frontend import anthropic_to_messages
from serve.tests import test_earlier_media as media, test_earlier_pictures as pictures
from serve.tests.test_documents import jpeg, make_pdf
from serve.tests.test_earlier_media import PATHS, VideoVision, chat, document_part, video_part, words
from serve.tests.test_image_sources import LOCAL, PNG, POLICY, Web, remote
from serve.tests.test_tool_result_images import Qwen

IMAGE_NOTE = "[image omitted: it could not be read]"
WAIT_S = 0.3


class Silent:
    """A web server that takes each connection and never answers; `asked` counts them."""

    def __enter__(self):
        self.asked, self.held = 0, []
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self.take, daemon=True).start()
        return self

    def take(self):
        with contextlib.suppress(OSError):
            while True:
                self.held.append(self.sock.accept()[0])
                self.asked += 1

    def __exit__(self, *a):
        self.sock.close()
        for sock in self.held:
            sock.close()

    def url(self, name):
        return f"http://127.0.0.1:{self.port}/{name}"


def image_part(api, source):
    if api == "anthropic":
        return {"type": "image", "source": {"type": "url", "url": source}}
    return {"type": "input_image", "image_url": source} if api == "responses" else {"type": "image_url", "image_url": {"url": source}}


KINDS = {"a.png": (image_part, IMAGE_NOTE), "a.mp4": (video_part, media.VIDEO_NOTE),
         "a.pdf": (document_part, '[document "a.pdf" omitted: it could not be read]')}


@contextlib.contextmanager
def flaky(body, failure, fails_at):
    """A web server that answers with `body`, but at the requests `fails_at` (counted from 1) with the status `failure`, with a
    closed connection, or with half of the body. Yields its port and the list of what it was asked."""
    asked, lock = [], threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            with lock:
                asked.append(self.path)
                failed = len(asked) in fails_at
            if failed and failure == "closed":
                self.close_connection = True
                return
            half = failed and failure == "half"
            self.send_response(failure if failed and not half else 200)
            self.send_header("Content-Length", "0" if failed and not half else str(len(body)))
            self.end_headers()
            if not failed or half:
                self.wfile.write(body[:len(body) // 2] if half else body)
            self.close_connection = half or self.close_connection

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.server_address[1], asked
    finally:
        server.shutdown()
        server.server_close()


class Fresh(media.Earlier):
    def setUp(self):
        image_source._dead.clear()
        self.patch("IMAGE_READ_S", WAIT_S)

    def patch(self, name, value):
        changed = mock.patch.object(image_source, name, value)
        changed.start()
        self.addCleanup(changed.stop)

    def every_failure_was_waited_for(self):
        """So a test can use links that fail at once."""
        self.patch("WAITED_S", 0.0)


class ShortFailures(media.Earlier):
    """A good link that fails once, at once: that costs no wait, so nothing is remembered. With the real limits."""
    FAILURES = 503, "closed"

    def setUp(self):
        image_source._dead.clear()

    def seen(self, post, engine, path, body, headers=None):
        status, raw, _ = self.post_logged(post, path, body, headers)
        return status if status != 200 else "NOTE" if "omitted" in self.view(Qwen, engine.requests[-1][0]) else "READ"

    def test_a_link_that_fails_once_is_read_at_the_next_message(self):
        kinds = (("a.png", image_part, PNG + b"A", "READ"), ("a.mp4", video_part, b"CLIP", "READ"),
                 ("a.txt", document_part, b"port 9473", "NOTE"))        # a document is asked once a message
        post, engine, _ = self.serve(Qwen, VideoVision)
        for name, part, body_of, second in kinds:
            for failure in self.FAILURES:
                for api, path in PATHS.items():
                    with self.subTest(kind=name, failure=failure, api=api), flaky(body_of, failure, (2,)) as (port, asked):
                        link = part(api, f"http://127.0.0.1:{port}/{name}")
                        first = chat(api, [words(api, "RA"), link])
                        later = chat(api, [words(api, "RA"), link], [words(api, "NEXT")])
                        self.assertEqual([self.seen(post, engine, path, b) for b in (first, later, later, later)],
                                         ["READ", second, "READ", "READ"])
        self.assertEqual(len(image_source._dead), 0)

    def test_the_picture_of_the_question_in_a_tool_loop(self):
        post, engine, _ = self.serve(Qwen, VideoVision)
        with flaky(PNG + b"A", 429, (2,)) as (port, asked):
            messages = [{"role": "user", "content": [words("openai", "GO"), image_part("openai", f"http://127.0.0.1:{port}/a.png")]}]
            got = []
            for n in range(5):
                got.append(self.seen(post, engine, PATHS["openai"], {**chat("openai", []), "messages": messages}))
                call = {"id": f"c{n}", "type": "function", "function": {"name": "look", "arguments": "{}"}}
                messages += [{"role": "assistant", "content": "", "tool_calls": [call]},
                             {"role": "tool", "tool_call_id": f"c{n}", "content": "found"}]
        self.assertEqual(got, ["READ"] * 5)

    def test_a_link_that_stays_dead_is_a_note_though_it_fails_at_once(self):
        post, engine, _ = self.serve(Qwen, VideoVision)
        with pictures.links({}) as port:
            body = chat("openai", [image_part("openai", f"http://127.0.0.1:{port}/a.png")], [words("openai", "NEXT")])
            self.assertEqual([self.seen(post, engine, PATHS["openai"], body) for _ in range(2)], ["NOTE", "NOTE"])

    def test_a_quick_failure_ends_what_was_remembered(self):
        """The link no longer costs a wait, so there is nothing left to save."""
        with pictures.links({}) as port:
            url = f"http://127.0.0.1:{port}/a.png"
            for waited, known in ((0.0, False), (0.0, True), (image_source.WAITED_S, False)):
                with mock.patch.object(image_source, "WAITED_S", waited), self.assertRaises(ImageRefused):
                    load_image(url, LOCAL)
                self.assertEqual(image_source.remembered(url, LOCAL, "image") is not None, known)

    def test_clients_behind_a_forwarder_share_nothing(self):
        """One on this machine that adds no header shows the server's network name as Host, or the page's Origin; one on
        another machine has that machine's address."""
        here, there = "127.0.0.1", "203.0.113.9"
        clients = ((here, *({"Host": "192.168.1.5:8000"},) * 2, "READ"),
                   (here, {"Origin": "http://localhost:3000"}, {"Origin": "http://localhost:4000"}, "READ"),
                   (there, {"X-Forwarded-For": "198.51.100.1"}, {"X-Forwarded-For": "198.51.100.2"}, "READ"),
                   (there, {}, {}, "NOTE"))                             # one client that asks twice
        with mock.patch.object(image_source, "WAITED_S", 0.0):
            for peer, one, other, second in clients:
                for api, path in PATHS.items():
                    routes = {}
                    with self.subTest(api=api, peer=peer, client=one), pictures.links(routes) as port, \
                            mock.patch("serve.security.peer_of", return_value=peer), mock.patch("serve.handler.peer_of", return_value=peer):
                        post, engine, _ = self.serve(Qwen, VideoVision)
                        self.svc.image_sources = image_source.image_sources_of((f"127.0.0.1:{port}",))
                        link = image_part(api, f"http://127.0.0.1:{port}/a.png")
                        body = chat(api, [words(api, "RA"), link], [words(api, "NEXT")])
                        self.assertEqual(self.seen(post, engine, path, body, one), "NOTE")
                        routes["/a.png"] = (200, PNG + b"A")
                        self.assertEqual(self.seen(post, engine, path, body, other), second)


class SlowFailures(ShortFailures):
    """The same after a wait: a server that answered is dead only when it fails a second time in a row."""
    FAILURES = 503, "half"
    test_a_quick_failure_ends_what_was_remembered = test_clients_behind_a_forwarder_share_nothing = None

    def setUp(self):
        super().setUp()
        self.enterContext(mock.patch.object(image_source, "WAITED_S", 0.0))

    def test_a_link_that_fails_twice_in_a_row(self):
        post, engine, _ = self.serve(Qwen, VideoVision)
        for name, part, body_of in (("a.png", image_part, PNG + b"A"), ("a.mp4", video_part, b"CLIP"),
                                    ("a.txt", document_part, b"port 9473")):
            for failure in self.FAILURES:
                for api, path in PATHS.items():
                    with self.subTest(kind=name, failure=failure, api=api), flaky(body_of, failure, (2, 3)) as (port, asked):
                        link = part(api, f"http://127.0.0.1:{port}/{name}")
                        self.assertEqual(self.seen(post, engine, path, chat(api, [words(api, "RA"), link])), "READ")
                        later = chat(api, [words(api, "RA"), link], [words(api, "NEXT")])
                        self.assertEqual([self.seen(post, engine, path, later) for _ in range(4)], ["NOTE"] * 4)
                        self.assertEqual(len(asked), 3)

    def test_a_gateway_that_always_gives_up_is_waited_for_twice(self):
        """And once when the time is over, not twice again."""
        post, engine, _ = self.serve(Qwen, VideoVision)
        for name, part in (("a.png", image_part), ("a.mp4", video_part), ("a.txt", document_part)):
            for api, path in PATHS.items():
                with self.subTest(kind=name, api=api), flaky(b"", 504, range(1, 99)) as (port, asked):
                    body = chat(api, [part(api, f"http://127.0.0.1:{port}/{name}")], [words(api, "NEXT")])
                    self.assertEqual([self.seen(post, engine, path, body) for _ in range(4)], ["NOTE"] * 4)
                    self.assertEqual(len(asked), 2)
                    with mock.patch.object(image_source, "REMEMBER_S", 0.0):    # so the next failure is over at once
                        with self.assertRaises(ImageRefused):
                            load_image(f"http://127.0.0.1:{port}/{name}", LOCAL, {"a.png": image_source.IMAGE,
                                       "a.mp4": image_source.VIDEO, "a.txt": image_source.DOCUMENT}[name])
                    self.assertEqual([self.seen(post, engine, path, body) for _ in range(3)], ["NOTE"] * 3)
                    self.assertEqual(len(asked), 4)


class Chats(Fresh):
    def test_an_earlier_dead_link_is_asked_once(self):
        post, engine, _ = self.serve(Qwen, VideoVision)
        for name, (part, note) in KINDS.items():
            for api, path in PATHS.items():
                with self.subTest(kind=name, api=api), Silent() as web:
                    body = chat(api, [words(api, "RA"), part(api, web.url(name)), words(api, "RB")], [words(api, "NEXT")])
                    prompts = []
                    for _ in range(3):
                        status, raw, log = self.post_logged(post, path, body)
                        self.assertEqual(status, 200, raw)
                        self.assertEqual(log.count("was left out of the prompt"), 1, log)
                        prompts.append(engine.requests[-1][0])
                        self.assertEqual(web.asked, 1)
                    self.assertInOrder(self.view(Qwen, prompts[0]), "RA", note, "RB", "SEEN", "NEXT")
                    self.assertEqual(prompts, prompts[:1] * 3)

    def test_two_dead_links_are_asked_once_each(self):
        with Silent() as web:
            post, _, _ = self.serve(Qwen, VideoVision)
            body = chat("openai", [image_part("openai", web.url("a.png")), video_part("openai", web.url("b.mp4")),
                                   image_part("openai", web.url("a.png"))], [words("openai", "NEXT")])
            for _ in range(2):
                status, raw, _ = self.post_logged(post, PATHS["openai"], body)
                self.assertEqual((status, web.asked), (200, 2), raw)

    def test_the_turn_being_asked_is_asked_every_time(self):
        post, engine, _ = self.serve(Qwen, VideoVision)
        for name, (part, _) in KINDS.items():
            for api, path in PATHS.items():
                with self.subTest(kind=name, api=api), Silent() as web:
                    body = chat(api, [words(api, "RA")], [words(api, "NEXT"), part(api, web.url(name))])
                    for n in (1, 2):
                        status, raw, log = self.post_logged(post, path, body)
                        self.assertEqual((status, web.asked), (400, n), raw)
                        self.assertRegex(raw, "did not answer within|timed out")
                        self.assertEqual(log.count("[server] error: "), 1, log)
                        self.assertNotIn("(remembered)", log)
                    self.assertEqual(engine.requests, [])

    def test_the_same_link_earlier_and_in_the_turn_being_asked(self):
        """The earlier one is a note at once, the asked one is asked, and once it answers it is read as if it always had."""
        self.every_failure_was_waited_for()
        post, engine, _ = self.serve(Qwen, VideoVision)
        for name, body_of, seen in (("a.png", PNG + b"A", "[1]"), ("a.txt", b"port 9473", "port 9473"),
                                    ("a.pdf", make_pdf([jpeg()]), "[1]")):
            part = image_part if name == "a.png" else document_part
            for api, path in PATHS.items():
                routes = {"/" + name: (503, b"")}
                with self.subTest(kind=name, api=api), pictures.links(routes) as port:
                    source = f"http://127.0.0.1:{port}/{name}"
                    asked = [words(api, "NEXT"), part(api, source), words(api, "END")]
                    body = chat(api, [part(api, source), words(api, "RA")], asked)
                    for _ in range(2):
                        status, raw, _ = self.post_logged(post, path, body)
                        self.assertEqual(status, 400, raw)
                        self.assertIn("HTTP 503", raw)
                    routes["/" + name] = (200, body_of)
                    status, raw, _ = self.post_logged(post, path, body)
                    self.assertEqual(status, 200, raw)
                    again = self.view(Qwen, engine.requests[-1][0])
                    self.assertInOrder(again, "omitted: it could not be read]", "RA", "SEEN", "NEXT",
                                       seen, "END")
                    status, raw, _ = self.post_logged(post, path, chat(api, [words(api, "RA")], asked))
                    self.assertEqual(status, 200, raw)
                    never = self.view(Qwen, engine.requests[-1][0])
                    self.assertEqual(again[again.index("NEXT"):], never[never.index("NEXT"):])
                    # it has answered: the earlier one is read again too
                    status, raw, log = self.post_logged(post, path, body)
                    self.assertEqual(status, 200, raw)
                    self.assertNotIn("was left out", log)

    def test_counting_tokens_does_not_wait_again(self):
        with Silent() as web:
            post, _, _ = self.serve(Qwen, VideoVision)
            body = chat("anthropic", [words("anthropic", "RA"), image_part("anthropic", web.url("a.png")),
                                      document_part("anthropic", web.url("a.pdf"))], [words("anthropic", "NEXT")])
            for path in ("/v1/messages/count_tokens", PATHS["anthropic"], "/v1/messages/count_tokens"):
                status, raw, _ = self.post_logged(post, path, body)
                self.assertEqual((status, web.asked), (200, 2), raw)

    def test_a_document_of_the_system_prompt_is_asked_every_time(self):
        with Silent() as web:
            post, _, _ = self.serve(Qwen, False)
            body = chat("openai", [words("openai", "RA")], [words("openai", "NEXT")])
            body["messages"].insert(0, {"role": "system", "content": [document_part("openai", web.url("a.pdf"))]})
            for n in (1, 2):
                status, raw, _ = self.post_logged(post, PATHS["openai"], body)
                self.assertEqual((status, web.asked), (400, n), raw)


    def test_a_picture_of_the_system_prompt_keeps_its_refusal(self):
        """Also where an earlier message holds the same dead link."""
        with Silent() as web:
            post, engine, _ = self.serve(Qwen, VideoVision)
            part = image_part("openai", web.url("a.png"))
            body = chat("openai", [part], [words("openai", "NEXT")])
            self.assertEqual(self.post_logged(post, PATHS["openai"], body)[0], 200)
            body["messages"].insert(0, {"role": "system", "content": [part]})
            status, raw, _ = self.post_logged(post, PATHS["openai"], body)
            self.assertEqual((status, web.asked), (400, 1), raw)
            self.assertIn("a system prompt cannot hold an image", raw)


class Memory(Fresh):
    def setUp(self):
        super().setUp()
        self.every_failure_was_waited_for()

    def fails(self, source, allowed=LOCAL, kind=image_source.IMAGE, times=2):
        """Twice, as a link has to whose server answers."""
        for _ in range(times):
            with self.assertRaises(ImageRefused) as e:
                load_image(source, allowed, kind)
        return e.exception

    def known(self, source, allowed=LOCAL, noun="image"):
        return image_source.remembered(source, allowed, noun)

    def test_what_is_kept(self):
        with Web() as web:
            url = web.url("/nothing")
            self.assertIsNone(self.known(url))
            first = self.fails(url)
            kept = self.known(url)
            self.assertEqual((str(kept), kept.remembered, first.remembered), (str(first), True, False))
            self.assertEqual(kept.log_line, first.log_line + " (remembered)")
            self.assertIsNot(kept, self.known(url))                         # its own error each time: threads share none
            self.assertIsNone(self.known(url, noun="document"))             # its words and its size limit are others
            self.assertIsNone(self.known(web.url("/other")))
            load_image(web.url("/a.png"), LOCAL)
            self.assertIsNone(self.known(web.url("/a.png")))

    def test_a_link_that_gives_nothing_is_dead_at_once(self):
        """No answer, a closed connection, or a body that trickles until the time is over."""
        with Silent() as silent, Web() as web, flaky(b"", "closed", (1, 2)) as (port, _):
            for url in (silent.url("a.png"), web.url("/drip"), f"http://127.0.0.1:{port}/a.png"):
                for allowed in (LOCAL, remote([url.split("/")[2]])):
                    with self.subTest(url, local=allowed.local):
                        self.fails(url, allowed, times=1)
                        self.assertIsNotNone(self.known(url, allowed))

    def test_a_server_that_answers_has_to_fail_twice_in_a_row(self):
        for failure in (429, 503, "half"):
            for local in (True, False):
                with self.subTest(failure, local=local), flaky(PNG, failure, (1, 3, 5, 6)) as (port, _):
                    url, allowed = f"http://127.0.0.1:{port}/a.png", LOCAL if local else remote([f"127.0.0.1:{port}"])
                    for _ in range(2):
                        self.fails(url, allowed, times=1)
                        self.assertIsNone(self.known(url, allowed))
                        self.assertEqual(load_image(url, allowed), PNG)     # a good read forgets the failure
                    self.fails(url, allowed, times=1)
                    self.assertIsNone(self.known(url, allowed))
                    self.fails(url, allowed, times=1)
                    self.assertIsNotNone(self.known(url, allowed))

    def test_a_quick_failure_between_two_slow_ones(self):
        with Web() as web:
            for waited in (0.0, 3.0, 0.0):
                with mock.patch.object(image_source, "WAITED_S", waited):
                    self.fails(web.url("/code/503"), times=1)
                self.assertIsNone(self.known(web.url("/code/503")))

    def test_no_answer_and_then_a_busy_server(self):
        """The server is coming back: the first failure was of the other kind."""
        with flaky(b"", "closed", (1,)) as (port, _):
            url = f"http://127.0.0.1:{port}/a.png"
            self.fails(url, times=1)
            self.assertIsNotNone(self.known(url))
            with mock.patch.object(image_source, "_read_response", side_effect=ConnectionResetError):
                self.fails(url, times=1)
            self.assertIsNone(self.known(url))

    def test_two_requests_at_the_same_moment_are_one_failure(self):
        """Two chats load the same video, and the server's one hiccup breaks both downloads."""
        both = threading.Barrier(2)

        def broken(*_):
            both.wait(10)
            raise ConnectionResetError
        with flaky(PNG, 503, ()) as (port, _):
            url = f"http://127.0.0.1:{port}/a.png"
            with mock.patch.object(image_source, "_read_response", broken):
                def load():
                    with contextlib.suppress(ImageRefused):
                        load_image(url, LOCAL)
                threads = [threading.Thread(target=load) for _ in range(2)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(20)
            self.assertEqual(len(image_source._dead), 1)
            self.assertIsNone(self.known(url))

    def test_only_web_links(self):
        with tempfile.TemporaryDirectory() as d:
            gone = os.path.join(d, "gone.png")
            self.fails(gone)
            for source in (gone, "data:image/png;base64,@@", "", None, 5, ["x"]):
                self.assertIsNone(self.known(source))
        self.assertEqual(len(image_source._dead), 0)

    def test_it_ends(self):
        with Web() as web:
            self.fails(web.url("/nothing"))
            now = image_source.time.monotonic()
            with mock.patch.object(image_source.time, "monotonic", return_value=now + image_source.REMEMBER_S - 5):
                self.assertIsNotNone(self.known(web.url("/nothing")))
            with mock.patch.object(image_source.time, "monotonic", return_value=now + image_source.REMEMBER_S + 5):
                self.assertIsNone(self.known(web.url("/nothing")))

    def test_it_holds_so_many(self):
        with Web() as web, mock.patch.object(image_source, "REMEMBERED", 3):
            for n in range(5):
                self.fails(web.url(f"/nothing?{n}"))
            self.assertEqual([self.known(web.url(f"/nothing?{n}")) is not None for n in range(5)], [False, False, True, True, True])

    def test_it_holds_no_address(self):
        """A link can carry a key of its own, and may be as long as a request."""
        with Web() as web:
            self.fails(web.url("/nothing?secret=" + "k" * 1000))
        self.assertNotIn("k" * 300, repr(image_source._dead))

    def test_a_policy_refusal_is_not_kept(self):
        with Web() as web:
            for allowed in (remote(), remote(["images.example"])):
                self.assertIn(POLICY, str(self.fails(web.url("/a.png"), allowed)))
            self.assertEqual(len(image_source._dead), 0)
            allowed = remote([f"127.0.0.1:{web.port}"])
            self.assertTrue(self.fails(web.url("/redirect"), allowed).gone)  # the policy's words, but an expired link
            self.assertTrue(self.known(web.url("/redirect"), allowed).gone)

    def test_a_machine_without_a_network_is_no_dead_link(self):
        """Every link fails so while the laptop is offline, for a moment after it wakes up too."""
        self.fails("http://no-such-host.invalid/a.png")
        self.fails("http://no-such-host.invalid/a.png", remote(["no-such-host.invalid"]))
        for code in (errno.ENETUNREACH, errno.EHOSTUNREACH):
            for allowed in (LOCAL, remote(["127.0.0.1"])):
                with mock.patch.object(image_source.socket.socket, "connect", side_effect=OSError(code, "unreachable")):
                    self.fails("http://127.0.0.1/a.png", allowed)
        self.assertEqual(len(image_source._dead), 0)

    def test_one_client_learns_nothing_of_another(self):
        with Web() as web:
            host = f"127.0.0.1:{web.port}"
            url = web.url("/nothing")
            hosts = remote([host]).url_hosts

            def client(**kw):
                return ImageSources(**{"url_hosts": hosts, "why": "peer", "peer": "203.0.113.9", **kw})
            others = {"this machine": LOCAL, "another machine": client(peer="203.0.113.10"),
                      "other rights": client(url_hosts=remote([host, "images.example"]).url_hosts), "no policy": None}
            self.fails(url, client())
            self.assertIsNotNone(self.known(url, client()))
            for who, allowed in others.items():
                self.assertIsNone(self.known(url, allowed), who)
            image_source._dead.clear()
            self.fails(url, LOCAL)
            self.assertIsNotNone(self.known(url, LOCAL))
            for who, allowed in {**others, "a machine": client()}.items():
                self.assertEqual(self.known(url, allowed) is not None, who == "this machine", who)

    def test_clients_behind_one_address_share_nothing(self):
        """Behind a proxy or a forwarder all clients have its address: nothing is remembered for them."""
        with Web() as web:
            for why, peer in (("forwarded", "127.0.0.1"), ("headers", "127.0.0.1"), ("remote-only", "127.0.0.1"), ("no-peer", ""),
                              ("host", "127.0.0.1"), ("origin", "127.0.0.1")):
                allowed = ImageSources(url_hosts=remote([f"127.0.0.1:{web.port}"]).url_hosts, why=why, peer=peer)
                self.assertIn("HTTP 404", str(self.fails(web.url("/nothing"), allowed)))
                self.assertIsNone(self.known(web.url("/nothing"), allowed), why)
        self.assertEqual(len(image_source._dead), 0)


class ByPath(Fresh):
    def read(self, path):
        with documents.sources(LOCAL):
            return anthropic_to_messages({"messages": [{"role": "user", "content": [document_part("anthropic", path)]}]})[0]

    def test_a_document_by_path_has_the_limit_of_one_in_the_request(self):
        self.assertEqual(documents.MAX_DOCUMENT_BYTES, 64 << 20)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "big.txt")
            with open(path, "wb") as f:
                f.write(b"notes 9473 " * (3 << 20))                             # 33 MiB
            self.assertEqual(self.read(path)[0]["content"].count("notes 9473"), 3 << 20)
            with open(path, "ab") as f:
                f.truncate(65 << 20)
            with self.assertRaises(ImageRefused) as e:
                self.read(path)
            self.assertIn("document 'big.txt': the document is larger than 64 MiB", str(e.exception))

    def test_the_words_name_a_document(self):
        with tempfile.TemporaryDirectory() as d, Web() as web:
            for source, words_ in ((os.path.join(d, "gone.pdf"), "the document file does not exist"),
                                   (web.url("/nothing"), "the document URL answered HTTP 404"),
                                   ("ftp://127.0.0.1/a.pdf", "a document must be a data: URL, an http(s) URL or a local file path")):
                with self.assertRaises(ValueError) as e:
                    self.read(source)
                self.assertIn(words_, str(e.exception))
                self.assertNotIn("image", str(e.exception))


class FileNumbers(Fresh):
    """A Responses request may name what it once uploaded elsewhere by its number: nothing of that is here."""
    CASES = (({"type": "input_file", "file_id": "f1", "filename": "a.pdf"}, '[document "a.pdf" omitted: it could not be read]',
              ".file_id", "file_data", "document"),
             ({"type": "input_file", "file_id": "f1"}, "[document omitted: it could not be read]", ".file_id", "file_data", "document"),
             ({"type": "input_image", "file_id": "f1", "detail": "auto"}, IMAGE_NOTE, "", "image_url", "picture"),
             ({"type": "input_video", "file_id": "f1"}, media.VIDEO_NOTE, "", "video_url", "video"))

    def test_in_an_earlier_turn_it_is_a_note(self):
        for part, note, _, _, noun in self.CASES:
            with self.subTest(part=part):
                body = chat("responses", [words("responses", "RA"), part, words("responses", "RB")], [words("responses", "NEXT")])
                log = self.good(Qwen, body, PATHS["responses"], VideoVision, "RA", note, "RB", "SEEN", "NEXT")
                self.assertIn(f"an earlier user {noun} was left out of the prompt: only ", log)

    def test_the_note_is_that_of_the_other_apis(self):
        prompts = []
        for api, part in (("responses", self.CASES[0][0]),
                          ("openai", {"type": "file", "file": {"file_id": "f1", "filename": "a.pdf"}})):
            post, engine, _ = self.serve(Qwen, False)
            body = chat(api, [words(api, "RA"), part, words(api, "RB")], [words(api, "NEXT")])
            self.assertEqual(self.post_logged(post, PATHS[api], body)[0], 200)
            prompts.append(engine.requests[-1][0])
        self.assertEqual(*prompts)

    def test_in_an_earlier_tool_result(self):
        for part, note, *_ in self.CASES:
            for output in ([words("responses", "RA"), part], part):
                with self.subTest(part=part, output=type(output).__name__):
                    call = {"type": "function_call", "call_id": "c", "name": "read", "arguments": "{}"}
                    items = [{"role": "user", "content": "go"}, call, {"type": "function_call_output", "call_id": "c", "output": output}]
                    asked = items + [{"role": "user", "content": "NEXT"}]
                    self.assertIn(note, json.dumps(input_messages({"input": asked})[2]["content"]).replace('\\"', '"'))
                    with self.assertRaises(ResponsesError) as e:
                        input_messages({"input": items})
                    self.assertTrue(e.exception.param.startswith("input[2].output[" + ("1" if output is not part else "0")))

    def test_in_the_turn_being_asked_it_keeps_its_400(self):
        for part, _, field, says, _ in self.CASES:
            with self.subTest(part=part):
                body = chat("responses", [words("responses", "RA")], [words("responses", "NEXT"), part])
                post, engine, _ = self.serve(Qwen, VideoVision)
                status, raw, _ = self.post_logged(post, PATHS["responses"], body)
                self.assertEqual(status, 400, raw)
                error = json.loads(raw)["error"]
                self.assertEqual((error["param"], error["code"]), ("input[2].content[1]" + field, "unsupported_parameter"))
                self.assertIn(says, error["message"])
                self.assertIn("this server keeps no files", error["message"])
                self.assertEqual(engine.requests, [])

    def test_in_the_instructions_it_keeps_its_400(self):
        for part, *_ in self.CASES:
            with self.subTest(part=part), self.assertRaises(ResponsesError):
                input_messages({"instructions": [part], "input": "NEXT"})


if __name__ == "__main__":
    unittest.main()
