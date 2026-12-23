"""Clients resend the whole conversation each turn: an earlier picture that no longer reads becomes a note, not a 400 on
every later turn. A picture in the turn being asked keeps its refusal. Through real handlers, on every API."""
from __future__ import annotations

import contextlib
import http.server
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.engine import image_source
from serve.engine.image_source import image_sources_of
from serve.service_prompt import OMITTED_IMAGE
from serve.tests.test_tool_result_images import (A, APIS, BAD, CASES, DIALECTS, MODEL, PNG, POLICY, Base, Policy,
                                                 RefusingVision, anthropic_part, anthropic_request, image, openai_part,
                                                 openai_request, text)


@contextlib.contextmanager
def links(routes):
    """A local web server; `routes` maps a path to (status, body), read at each request, so a link can expire."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            status, body = routes.get(self.path, (404, b""))
            self.send_response(status)
            if 300 <= status < 400:
                self.send_header("Location", "/login")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


class History(Base):
    def post_logged(self, post, path, body, headers=None):
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            status, raw = post(path, body, headers)
        return status, raw, log.getvalue()

    def assertLeftOut(self, dialect, engine, log, *pieces):
        prompt = self.view(dialect, engine.requests[-1][0])
        self.assertIn(OMITTED_IMAGE, prompt)
        self.assertInOrder(prompt, *pieces)
        self.assertEqual(sum("was left out of the prompt" in line and line.startswith("[server] warning: ")
                             for line in log.splitlines()), 1, log)
        self.assertNotIn("[server] error: ", log)

    def both_places(self, source, **kw):
        """Every API and dialect, the picture once in an earlier tool result and once in an earlier user message."""
        for dialect, api, path, build in CASES:
            yield dialect, api, path, "tool result", build({"a": [text("RA"), image(source)]}, user=[text("NEXT")])
            body = build({"a": [text("GO")]}, user=[text("RA"), image(source)])
            reply = {"role": "assistant", "content": "SEEN"}
            if api == "responses":
                body["input"] += [{"type": "message", **reply},
                                  {"type": "message", "role": "user", "content": "NEXT"}]
            else:
                body["messages"] += [reply, {"role": "user", "content": "NEXT"}]
            yield dialect, api, path, "user message", body

    def check_left_out(self, source, reason, vision=True, headers=None, sources=None):
        for dialect, api, path, place, body in self.both_places(source):
            with self.subTest(dialect=dialect.name, api=api, place=place):
                post, engine, _ = self.serve(dialect, vision)
                if sources is not None:
                    self.svc.image_sources = sources
                status, raw, log = self.post_logged(post, path, body, headers)
                self.assertEqual(status, 200, raw)
                self.assertLeftOut(dialect, engine, log, "RA", OMITTED_IMAGE, "NEXT")
                self.assertIn(reason, log)

    def test_a_picture_the_encoder_refuses(self):
        self.check_left_out(BAD, "the image could not be read: corrupt", RefusingVision)

    def test_broken_data(self):
        self.check_left_out("data:image/png;base64,@@@@", "not valid base64")
        self.check_left_out("data:image/png;base64,", "payload is empty")

    def test_a_picture_that_is_too_large(self):
        with mock.patch.object(image_source, "IMAGE_MAX_BYTES", 16):
            self.check_left_out("data:image/png;base64," + "A" * 64, "larger than")

    def test_a_deleted_local_file(self):
        with tempfile.TemporaryDirectory() as d:
            gone = str(Path(d) / "gone.png")
            self.check_left_out(gone, "the image file does not exist")

    def test_an_expired_link(self):
        with links({"/old.png": (403, b"expired")}) as port:
            self.check_left_out(f"http://127.0.0.1:{port}/old.png", "answered HTTP 403")

    def test_a_link_that_reads_and_then_expires(self):
        routes = {"/a.png": (200, PNG + b"A")}
        with links(routes) as port:
            first = openai_request({"a": [text("RA"), image(f"http://127.0.0.1:{port}/a.png")]})
            later = {**first, "messages": first["messages"] + [{"role": "assistant", "content": "SEEN"},
                                                               {"role": "user", "content": "MORE"}]}
            for dialect in DIALECTS:
                with self.subTest(dialect=dialect.name):
                    routes["/a.png"] = (200, PNG + b"A")
                    post, engine, _ = self.serve(dialect)
                    self.assertEqual(post("/v1/chat/completions", first)[0], 200)
                    self.assertEqual(post("/v1/chat/completions", later)[0], 200)
                    routes["/a.png"] = (403, b"")
                    status, raw, log = self.post_logged(post, "/v1/chat/completions", later)
                    self.assertEqual(status, 200, raw)
                    good, gone = (self.view(dialect, ids) for ids, _ in engine.requests[-2:])
                    self.assertTrue(gone.startswith(good[:good.index("RA")]), (good, gone))    # the same up to that message
                    self.assertLeftOut(dialect, engine, log, "RA", OMITTED_IMAGE, "SEEN", "MORE")

    def test_a_source_that_is_no_text(self):
        """An earlier picture with no source, or one of the wrong type, cannot be read either."""
        calls = [{"id": "a", "type": "function", "function": {"name": "read", "arguments": "{}"}}]
        for url in ("", 5, ["x"], {"url": {}}):
            body = {"model": MODEL, "max_tokens": 2, "messages": [
                {"role": "user", "content": [openai_part(text("RA")), {"type": "image_url", "image_url": {"url": url}}]},
                {"role": "assistant", "content": "", "tool_calls": calls},
                {"role": "tool", "tool_call_id": "a", "content": "done"},
                {"role": "user", "content": "NEXT"}]}
            for dialect in DIALECTS:
                with self.subTest(dialect=dialect.name, url=url):
                    post, engine, _ = self.serve(dialect)
                    status, raw, log = self.post_logged(post, "/v1/chat/completions", body)
                    self.assertEqual(status, 200, raw)
                    self.assertLeftOut(dialect, engine, log, "RA", OMITTED_IMAGE, "NEXT")
                    asked = {**body, "messages": body["messages"][:1]}
                    status, raw, log = self.post_logged(post, "/v1/chat/completions", asked)
                    self.assertEqual(status, 400, raw)
                    self.assertIn("an image must be", raw)

    def test_a_picture_the_model_replied_after(self):
        calls = [{"id": cid, "type": "function", "function": {"name": "read", "arguments": "{}"}} for cid in "ab"]
        body = {"model": MODEL, "max_tokens": 2, "messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": calls[:1]},
            {"role": "tool", "tool_call_id": "a", "content": [openai_part(text("RA")), openai_part(image(BAD))]},
            {"role": "assistant", "content": "", "tool_calls": calls[1:]},
            {"role": "tool", "tool_call_id": "b", "content": [openai_part(text("RB")), openai_part(image(A))]}]}
        for dialect in DIALECTS:
            with self.subTest(dialect=dialect.name):
                post, engine, _ = self.serve(dialect, RefusingVision)
                status, raw, log = self.post_logged(post, "/v1/chat/completions", body)
                self.assertEqual(status, 200, raw)
                self.assertLeftOut(dialect, engine, log, "RA", OMITTED_IMAGE, "RB", "[2]")

    def test_the_turn_being_asked_keeps_its_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            gone = str(Path(d) / "gone.png")
            for source, reason in ((BAD, "the image could not be read: corrupt"), (gone, "the image file does not exist")):
                for dialect, api, path, build in CASES:
                    for name, body in (("result", build({"a": [text("RA"), image(source)]})),
                                       ("user", build({"a": [text("RA"), image(A)]},
                                                      user=[text("NEXT"), image(source)]))):
                        with self.subTest(dialect=dialect.name, api=api, picture=name, reason=reason):
                            post, engine, _ = self.serve(dialect, RefusingVision)
                            status, raw, log = self.post_logged(post, path, body)
                            self.assertEqual(status, 400, raw)
                            self.assertIn(reason, raw)
                            self.assertEqual(sum(line.startswith("[server] error: ") for line in log.splitlines()), 1,
                                             log)
                            self.assertNotIn("was left out", log)
                            self.assertEqual(engine.requests, [])

    def test_a_system_message_after_the_question_does_not_make_it_an_earlier_turn(self):
        # also where the model's template takes no later system turn and the server sends the message as the user's
        for dialect in DIALECTS:
            for api in ("openai", "anthropic"):
                path, build = APIS[api]
                part = {"openai": openai_part, "anthropic": anthropic_part}[api]
                question = {"model": MODEL, "max_tokens": 2, "messages": [{"role": "user", "content": [part(text("RA")), part(image(BAD))]}]}
                for name, body in (("user", question), ("result", build({"a": [text("RA"), image(BAD)]}))):
                    body["messages"].append({"role": "system", "content": "Reply in French."})
                    with self.subTest(dialect=dialect.name, api=api, picture=name):
                        post, engine, _ = self.serve(dialect, RefusingVision)
                        status, raw, log = self.post_logged(post, path, body)
                        self.assertEqual(status, 400, raw)
                        self.assertIn("the image could not be read: corrupt", raw)
                        self.assertEqual(engine.requests, [])

    def test_a_policy_refusal_holds_in_an_earlier_turn(self):
        with tempfile.TemporaryDirectory() as d:
            secret = Path(d) / "secret.png"
            secret.write_bytes(PNG + b"A")
            for dialect, api, path, build in CASES:
                with self.subTest(dialect=dialect.name, api=api):
                    post, engine, _ = self.serve(dialect)
                    status, raw, log = self.post_logged(post, path, build({"a": [image(str(secret))]},
                                                                          user=[text("NEXT")]), Policy.REMOTE)
                    self.assertEqual(status, 400, raw)
                    self.assertIn(POLICY, raw)
                    self.assertNotIn("was left out", log)
                    self.assertEqual(engine.requests, [])

    def test_a_remote_clients_deleted_file_under_an_image_dir(self):
        """The client's error names no file, as before; in an earlier turn the missing file becomes the note."""
        with tempfile.TemporaryDirectory() as d:
            gone = str(Path(d).resolve() / "gone.png")
            sources = image_sources_of(dirs=(d,))
            self.check_left_out(gone, POLICY, headers=Policy.REMOTE, sources=sources)
            dialect = DIALECTS[0]
            post, engine, _ = self.serve(dialect)
            self.svc.image_sources = sources
            status, raw, _ = self.post_logged(post, "/v1/chat/completions",
                                              openai_request({"a": [image(gone)]}), Policy.REMOTE)
            self.assertEqual(status, 400, raw)
            self.assertIn("not a file under the directories allowed", raw)

    def test_a_remote_clients_link_that_redirects_now(self):
        with links({"/a.png": (302, b"")}) as port:
            sources = image_sources_of((f"127.0.0.1:{port}",))
            self.check_left_out(f"http://127.0.0.1:{port}/a.png", "redirect=302", headers=Policy.REMOTE,
                                sources=sources)

    def test_the_note_keeps_the_prompt_prefix(self):
        first = openai_request({"a": [text("RA"), image(BAD)]}, user=[text("NEXT")])
        later = {**first, "messages": first["messages"] + [{"role": "assistant", "content": "SEEN"},
                                                           {"role": "user", "content": "MORE"}]}
        for dialect in DIALECTS:
            with self.subTest(dialect=dialect.name):
                post, engine, _ = self.serve(dialect, RefusingVision)
                self.assertEqual(post("/v1/chat/completions", first)[0], 200)
                self.assertEqual(post("/v1/chat/completions", later)[0], 200)
                one, longer = (self.view(dialect, ids) for ids, _ in engine.requests[-2:])
                self.assertTrue(longer.startswith(one[:one.index("NEXT")]), (one, longer))

    def test_counting_tokens_leaves_it_out_too(self):
        body = anthropic_request({"a": [text("RA"), image(BAD)]}, user=[text("NEXT")])
        post, _, _ = self.serve(DIALECTS[0], RefusingVision)
        status, raw, log = self.post_logged(post, "/v1/messages/count_tokens", body)
        self.assertEqual(status, 200, raw)
        self.assertGreater(json.loads(raw)["input_tokens"], len(OMITTED_IMAGE))
        self.assertIn("was left out", log)


if __name__ == "__main__":
    unittest.main()
