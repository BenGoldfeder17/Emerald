"""The form of the server's error answers: every route answers in its own API's form, a full disk is a 507 in plain words,
and no folder of the server's computer reaches a client."""
from __future__ import annotations

import errno
import json
import pathlib
import unittest
from unittest import mock

from serve.engine.errors import EngineDied, EngineError
from serve.engine import media_file
from serve.engine.vision import EngineVision, Vision
from serve.frontend import ChatTemplate
from serve.tests import test_odd_input as odd
from serve.tests.test_image_sources import DATA, ImageServer, RecordingVision, frontends

CHAT, MESSAGES, RESPONSES, COUNT = "/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/messages/count_tokens"
FOLDER = r"C:\Users\bob\AppData\Local\Temp\basalt-vision-1a2b3c4d"


def anthropic_form(test, text, kind=None):
    body = json.loads(text)
    test.assertEqual(body.get("type"), "error", text)
    test.assertIsInstance(body["error"].get("type"), str, text)
    test.assertTrue(body["error"].get("message"), text)
    if kind:
        test.assertEqual(body["error"]["type"], kind, text)
    return body["error"]


class NestedTooDeeply(unittest.TestCase):
    def test_each_api_answers_in_its_own_form(self):
        server = odd.Server(self, "museglimmer")
        deep = '{"a":' * 600 + "1" + "}" * 600          # a tool's schema that the template cannot walk
        for path in (CHAT, MESSAGES, RESPONSES):
            with self.subTest(path=path):
                body = json.dumps({**odd.conversation(path), "tools": odd.tools(path)}).replace('{"type": "array"}', deep)
                status, text = server.post(path, body.encode())
                self.assertEqual(status, 400, text)
                body = json.loads(text)
                self.assertIn("nested too deeply", body["error"]["message"])
                self.assertEqual(body["error"]["type"], "invalid_request_error")
                self.assertEqual("param" in body["error"], path == RESPONSES, text)     # the form of /v1/responses
                self.assertEqual(body.get("type") == "error", path.startswith(MESSAGES), text)


class AnEmptyChat(unittest.TestCase):
    """A chat without a message. Cascade-3's template reads the first one: the request ended without any answer."""
    ASKS = ((CHAT, {"messages": []}), (CHAT, {"messages": [], "stream": True}), (CHAT, {}), (CHAT, {"messages": None}),
            (MESSAGES, {"messages": [], "max_tokens": 9}), (MESSAGES, {"messages": [], "max_tokens": 9, "stream": True}),
            (RESPONSES, {"input": []}), (RESPONSES, {"input": [], "stream": True}), (COUNT, {"messages": []}),
            ("/apply-template", {"messages": []}))

    def test_cascade_3_refuses_it_in_each_apis_form(self):
        server = odd.Server(self, "nemotronh")
        for path, body in self.ASKS:
            with self.subTest(path=path, body=body):
                status, text = server.post(path, {"model": "m", **body})
                self.assertEqual(status, 400, text)
                self.assertEqual("param" in json.loads(text)["error"], path == RESPONSES, text)
                if path in (MESSAGES, COUNT):
                    anthropic_form(self, text, "invalid_request_error")
                error = json.loads(text)["error"]
                self.assertEqual(error["type"], "invalid_request_error")
                self.assertIn("send at least one message", error["message"])

    def test_the_other_models_answer_it_as_before(self):
        for name in ("qwen4", "museglimmer", "mistral5"):
            server = odd.Server(self, name)
            for path, body in self.ASKS:
                with self.subTest(name=name, path=path, body=body):
                    self.assertEqual(server.post(path, {"model": "m", **body})[0], 200)

    def test_what_a_template_cannot_write_is_a_400_with_its_reason(self):
        template = ChatTemplate("{{ messages[0].content }}{{ messages[1].content.x.y }}")
        with self.assertRaises(ValueError) as cm:
            template.render([{"role": "user", "content": "a"}])
        self.assertIn("the model's chat template cannot write this chat", str(cm.exception))


class MessagesErrors(unittest.TestCase):
    """{"type": "error", "error": {"type": ..., "message": ...}}, the form Anthropic's clients read."""

    def setUp(self):
        self.server = odd.Server(self, "qwen4")

    def post(self, path, body, headers=None, method="POST"):
        import http.client
        c = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=30)
        self.addCleanup(c.close)
        c.request(method, path, body if isinstance(body, bytes) else json.dumps(body),
                  {"Content-Type": "application/json", **(headers or {})})
        r = c.getresponse()
        return r.status, r.read().decode()

    def test_a_mistake_in_the_request(self):
        for path in (MESSAGES, COUNT, "/v1/v1/messages"):
            with self.subTest(path=path):
                for body in (b"{", {"model": "m", "messages": 3}):
                    status, text = self.post(path, body)
                    self.assertEqual(status, 400, text)
                    anthropic_form(self, text, "invalid_request_error")

    def test_refusals_before_the_request_is_read(self):
        body = odd.conversation(MESSAGES)
        cases = {"host": ({"Host": "rebind.example"}, 403, "forbidden"),
                 "origin": ({"Origin": "http://evil.example"}, 403, "forbidden"),
                 "content type": ({"Origin": f"http://127.0.0.1:{self.server.port}", "Content-Type": "text/plain"}, 415,
                                  "invalid_request_error")}
        for name, (headers, code, kind) in cases.items():
            with self.subTest(name):
                status, text = self.post(MESSAGES, body, headers)
                self.assertEqual(status, code, text)
                anthropic_form(self, text, kind)

    def test_addresses_that_answer_nothing(self):
        for method in ("POST", "GET"):
            with self.subTest(method=method):
                status, text = self.post(MESSAGES + "/nothing", {"model": "m"} if method == "POST" else b"", method=method)
                self.assertEqual(status, 404, text)
                err = anthropic_form(self, text, "not_found_error")
                self.assertNotIn("param", err)
                self.assertNotIn("code", err)
        status, text = self.post(MESSAGES, b"", method="GET")
        self.assertEqual(status, 405, text)
        anthropic_form(self, text, "invalid_request_error")

    def test_request_too_large_reports_request_too_large(self):
        with mock.patch.object(self.server.svc, "max_payload", 32):
            status, text = self.post(MESSAGES, {"model": "m", "messages": [{"role": "user", "content": "x" * 100}]})
        self.assertEqual(status, 413, text)
        anthropic_form(self, text, "request_too_large")

    def test_the_engine_fails(self):
        for error, code in ((EngineError("cuda went wrong"), 500), (EngineDied("the engine ended"), 503)):
            for stream in (False, True):
                with self.subTest(code=code, stream=stream), mock.patch.object(self.server.engine, "generate", side_effect=error):
                    status, text = self.post(MESSAGES, {**odd.conversation(MESSAGES), "stream": stream})
                    if status == 200:           # the stream was open: an error event
                        text = text.split("event: error\ndata: ")[1].split("\n")[0]
                    else:
                        self.assertEqual(status, code, text)
                    anthropic_form(self, text, "api_error")

    def test_the_other_apis_keep_their_form(self):
        for path in (CHAT, RESPONSES):
            status, text = self.post(path, b"{")
            self.assertEqual(status, 400, text)
            self.assertNotIn("type", json.loads(text))


class ConfigFromAnotherDevice(unittest.TestCase):
    """The page shows its own sentence for this refusal, so it has to tell it from the other 403s."""

    def test_the_refusal_is_named(self):
        import http.client
        server = odd.Server(self, "qwen4")
        server.svc.host_names = {"localhost", "box.lan"}
        with mock.patch("serve.security._elsewhere", return_value="peer"), \
                mock.patch.object(server.svc, "config_text", object(), create=True):
            c = http.client.HTTPConnection("127.0.0.1", server.port, timeout=30)
            self.addCleanup(c.close)
            origin = f"http://127.0.0.1:{server.port}"
            c.request("POST", "/api/config/read", "{}", {"Content-Type": "application/json", "Origin": origin})
            r = c.getresponse()
            status, body = r.status, json.loads(r.read())
        self.assertEqual((status, body["error"].get("code")), (403, "edit-refused"), body)


class FullVision(RecordingVision):
    """An encoder whose scratch folder's drive is full."""

    def encode(self, images):
        raise OSError(errno.ENOSPC, "No space left on device", FOLDER + r"\x.img")

    def encode_media(self, jobs):
        return self.encode(jobs)


class FullDisk(ImageServer):
    def assert_full(self, reply, path):
        status, text = reply
        self.assertEqual(status, 507, text)
        body = json.loads(text)
        self.assertIn("disk", body["error"]["message"])
        for part in ("bob", "AppData", "basalt-vision", "Errno"):
            self.assertNotIn(part, text)
        self.assertEqual(body.get("type") == "error", path.startswith(MESSAGES), text)
        if path.startswith(MESSAGES):
            self.assertEqual(body["error"]["type"], "api_error", text)

    def test_every_api_answers_507_in_plain_words(self):
        self.vision.__class__ = FullVision
        self.start()
        for name, (path, body) in frontends(DATA).items():
            for stream in (False, True):
                if path == COUNT and stream:
                    continue
                with self.subTest(name, stream=stream):
                    self.assert_full(self.post(path, {**body, "stream": stream}), path)

    def test_a_responses_stream_that_has_begun_ends_with_its_own_event(self):
        server = odd.Server(self, "qwen4")

        def generate(*_, **__):
            yield ord("a")
            raise media_file.DiskFull(media_file.DISK_FULL)     # a picture the engine asks for again (MediaFile.supply)

        with mock.patch.object(server.engine, "generate", generate):
            status, text = server.post(RESPONSES, json.dumps({**odd.conversation(RESPONSES), "stream": True}).encode())
        self.assertEqual(status, 200, text)
        name, _, data = text.rstrip("\n").rpartition("\n\n")[2].partition("\ndata: ")
        self.assertEqual(name, "event: response.failed", text)
        self.assertEqual(json.loads(data)["response"]["error"], {"code": "server_error", "message": media_file.DISK_FULL})
        self.assertNotIn("event: error", text)

    def test_nothing_of_a_failed_write_stays_on_the_disk(self):
        def write_bytes(path, data):                            # the file is made and part of it written
            with open(path, "wb") as f:
                f.write(data[:2])
            raise OSError(errno.ENOSPC, "No space left on device", str(path))

        for v in (Vision({"vision_bin": "basalt-vision", "model": "m.basalt"}, start=False), EngineVision({})):
            self.addCleanup(v.close)
            for kind, encode in (("picture", lambda: v._encode_pinned([b"picture"], [])),
                                 ("video", lambda: v._encode_video(b"video", {}, []))):
                with self.subTest(type(v).__name__, kind=kind):
                    with mock.patch.object(pathlib.Path, "write_bytes", write_bytes), self.assertRaises(OSError):
                        encode()
                    self.assertEqual([p.name for p in v.dir.iterdir() if p.suffix in (".img", ".vid", ".part")], [])

    def test_partial_part_files_are_unlinked_on_encode_errors_and_replace_failure(self):
        errors = (
            ("DiskFull", media_file.DiskFull(media_file.DISK_FULL)),
            ("EngineDied", EngineDied("the engine ended")),
            ("ValueError", ValueError("the encoder timed out")),
        )
        # Video encoding on both Vision and EngineVision, and image encoding on Vision.
        for cls, init_args in ((Vision, ({"vision_bin": "basalt-vision", "model": "m.basalt"}, {"start": False})),
                               (EngineVision, ({}, {}))):
            v = cls(*init_args[0:1], **init_args[1])
            self.addCleanup(v.close)
            targets = [("video", "_encv", lambda data: v._encode_video(data, {}, []))]
            if cls is Vision:
                targets.append(("image", "_enc", lambda data: v._encode_pinned([data], [])))
            for kind, method, run in targets:
                for idx, (label, exc) in enumerate(errors):
                    with self.subTest(cls=cls.__name__, kind=kind, error=label):
                        def fail_after_writing(src, part, *_, err=exc):
                            part.write_bytes(b"half-written")
                            raise err

                        with mock.patch.object(v, method, side_effect=fail_after_writing), self.assertRaises(type(exc)):
                            run(f"{kind}-{label}-{idx}".encode())
                        self.assertEqual([p.name for p in v.dir.iterdir() if p.suffix in (".img", ".vid", ".part")], [])

                # Sidecar _readline timeout -> ValueError (RuntimeError inside _enc/_encv)
                if cls is Vision:
                    with self.subTest(cls=cls.__name__, kind=kind, error="timeout"):
                        v.proc = mock.MagicMock()
                        orig = getattr(v, method)

                        def write_then_call(src, part, *args, _orig=orig):
                            part.write_bytes(b"partial-before-timeout")
                            return _orig(src, part, *args)

                        with mock.patch.object(v, method, side_effect=write_then_call), \
                                mock.patch.object(v, "_readline", side_effect=RuntimeError("the encoder timed out")), \
                                self.assertRaises(ValueError):
                            run(f"{kind}-timeout".encode())
                        self.assertEqual([p.name for p in v.dir.iterdir() if p.suffix in (".img", ".vid", ".part")], [])

                # os.replace failure after encoder succeeds and writes .part
                with self.subTest(cls=cls.__name__, kind=kind, error="replace"):
                    ok_line = "OK 1 2 2 10 0.5" if kind == "video" else "OK 4 2 2 10"

                    def succeed_writing(src, part, *_):
                        part.write_bytes(b"encoded-bytes")
                        return ok_line

                    with mock.patch.object(v, method, side_effect=succeed_writing), \
                            mock.patch("serve.engine.vision.os.replace", side_effect=OSError(errno.ENOSPC, "disk full")), \
                            self.assertRaises(OSError):
                        run(f"{kind}-replace".encode())
                    self.assertEqual([p.name for p in v.dir.iterdir() if p.suffix in (".img", ".vid", ".part")], [])


class DiskFullRecognition(unittest.TestCase):
    def test_recognizes_quota_and_windows_disk_full_errors(self):
        self.assertTrue(media_file.disk_full(media_file.DiskFull("full")))
        self.assertTrue(media_file.disk_full(OSError(errno.ENOSPC, "no space")))
        if hasattr(errno, "EDQUOT"):
            self.assertTrue(media_file.disk_full(OSError(errno.EDQUOT, "quota exceeded")))
        for code in (39, 112, 1295):
            e = OSError("disk full")
            e.winerror = code
            self.assertTrue(media_file.disk_full(e), code)
        other = OSError(errno.ENOENT, "missing")
        other.winerror = 2
        self.assertFalse(media_file.disk_full(other))


class EncoderRefusals(unittest.TestCase):
    """What the two encoders say about a file they could not write or read, with the server's folders in it."""

    def test_a_write_that_failed_is_the_server_s_disk(self):
        for reason in (rf"cannot write {FOLDER}\k.part (errno 28)", rf"cannot write {FOLDER}\k.part",
                       rf"short write to {FOLDER}\k.part"):
            e = media_file.encoder_refusal("image", reason)
            self.assertIsInstance(e, media_file.DiskFull, reason)
            self.assertNotIn("bob", str(e))

    def test_any_other_refusal_stays_a_400_without_folders(self):
        e = media_file.encoder_refusal("video", rf"the video could not be encoded to {FOLDER}\k.part")
        self.assertIs(type(e), ValueError)
        self.assertNotIn("bob", str(e))
        e = media_file.encoder_refusal("image", rf"cannot read the image {FOLDER}\k-1.img")
        self.assertEqual(str(e), "the image could not be read: cannot read the image k-1.img")
        self.assertEqual(str(media_file.encoder_refusal("image", "bad PNG")), "the image could not be read: bad PNG")

    def test_the_sidecar_s_answer(self):
        v = Vision({"vision_bin": "basalt-vision", "model": "m.basalt"}, start=False)
        self.addCleanup(v.close)
        for method in ("_enc", "_encv"):
            with mock.patch.object(v, method, return_value=rf"ERR cannot write {FOLDER}\k.part (errno 28)"):
                with self.assertRaises(media_file.DiskFull):
                    v._encode_pinned([b"x"], []) if method == "_enc" else v._encode_video(b"y", {}, [])
            with mock.patch.object(v, method, return_value=rf"ERR cannot read the image {FOLDER}\k.img"):
                with self.assertRaises(ValueError) as caught:
                    v._encode_pinned([b"x2"], []) if method == "_enc" else v._encode_video(b"y2", {}, [])
                self.assertNotIn("bob", str(caught.exception))

    def test_a_full_disk_while_a_read_again_is_written(self):
        """MediaFile.supply runs during the reply, where an OSError stands for "the client left"."""
        v = EngineVision({})
        self.addCleanup(v.close)
        media = media_file.MediaFile(v, [], [])
        with mock.patch.object(v, "_gather", side_effect=OSError(errno.ENOSPC, "No space left on device")):
            with self.assertRaises(media_file.DiskFull):
                media.supply("media rows needed 0")


if __name__ == "__main__":
    unittest.main()
