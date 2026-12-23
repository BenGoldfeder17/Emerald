"""An earlier video or document that no longer reads, and an earlier picture where images cannot be read at all, become a
note, not a 400 on every later turn. The turn being asked keeps its refusal. Through real handlers, on every API
(test_earlier_pictures.py has the pictures of a model with image input)."""
from __future__ import annotations

import base64
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve.engine import image_source
from serve.engine.vision import VideoRows
from serve.tests import test_earlier_pictures as pictures, test_tool_result_images as results
from serve.tests.test_tool_result_images import (A, CASES, DIALECTS, MODEL, NO_VISION, POLICY, Qwen, RecordingVision, image,
                                                 openai_part, openai_request, text)

VIDEO_NOTE = "[video omitted: it could not be read]"
NO_IMAGES_NOTE = "[image omitted: images cannot be read here]"
NO_VIDEOS_NOTE = "[video omitted: videos cannot be read here]"


class VideoVision(RecordingVision):
    """The recording encoder, which reads videos too and refuses the bytes BAD."""

    mode, state, videos = "cpu", "on FFmpeg 8 (test)", 0

    def video_state(self):
        return self.state

    def encode_media(self, jobs):
        for kind, data, _ in jobs:
            if data == b"BAD":
                raise ValueError("FFmpeg cannot open the video: Invalid data found when processing input")
        self.got.extend(data for _, data, _ in jobs)
        out = self.dir / f"req-{len(self.got)}.sve"
        out.write_bytes(b"rows")
        return out, [2 if kind == "image" else VideoRows(1, 3, [0.5]) for kind, _, _ in jobs]


class NoFfmpeg(VideoVision):
    state = "off no FFmpeg libraries found (tried avformat-62.dll)"


def video_part(api, source, **more):
    if api == "anthropic":
        return {"type": "video", "source": {"type": "url", "url": source}, **more}
    return {"type": "input_video", "video_url": source, **more} if api == "responses" else \
        {"type": "video_url", "video_url": {"url": source}, **more}


def document_part(api, source):
    if api == "anthropic":
        return {"type": "document", "source": {"type": "url", "url": source}}
    return {"type": "input_file", "file_url": source} if api == "responses" else {"type": "file", "file": {"file_url": source}}


def words(api, t):
    return {"type": "input_text" if api == "responses" else "text", "text": t}


def chat(api, *turns):
    """A request whose user turns are lists of parts, with a reply between each two."""
    items = []
    for n, parts in enumerate(turns):
        items += [{"role": "assistant", "content": "SEEN"}] if n else []
        items.append({"role": "user", "content": parts})
    if api == "responses":
        return {"model": MODEL, "max_output_tokens": 2, "input": [{"type": "message", **i} for i in items]}
    return {"model": MODEL, "max_tokens": 2, "messages": items}


PATHS = {"openai": "/v1/chat/completions", "anthropic": "/v1/messages", "responses": "/v1/responses"}


class Earlier(results.Base):
    post_logged = pictures.History.post_logged

    def good(self, dialect, body, path, vision, *pieces, warnings=1, headers=None):
        post, engine, _ = self.serve(dialect, vision)
        status, raw, log = self.post_logged(post, path, body, headers)
        self.assertEqual(status, 200, raw)
        self.assertInOrder(self.view(dialect, engine.requests[-1][0]), *pieces)
        self.assertEqual(log.count("was left out of the prompt"), warnings, log)
        self.assertNotIn("[server] error: ", log)
        return log

    def bad(self, dialect, body, path, vision, reason, headers=None):
        post, engine, _ = self.serve(dialect, vision)
        status, raw, log = self.post_logged(post, path, body, headers)
        self.assertEqual(status, 400, raw)
        self.assertIn(reason, raw)
        self.assertNotIn("was left out", log)
        self.assertEqual(engine.requests, [])
        return log


class Videos(Earlier):
    def gone(self, d):
        return str(Path(d) / "gone.mp4")

    def test_a_deleted_file_and_one_the_encoder_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            broken = Path(d) / "broken.mp4"
            broken.write_bytes(b"BAD")
            for source, reason in ((self.gone(d), "the video file does not exist"), (str(broken), "FFmpeg cannot open the video")):
                for api, path in PATHS.items():
                    with self.subTest(api=api, reason=reason):
                        body = chat(api, [words(api, "RA"), video_part(api, source)], [words(api, "NEXT")])
                        log = self.good(Qwen, body, path, VideoVision, "RA", VIDEO_NOTE, "SEEN", "NEXT")
                        self.assertIn("an earlier user video was left out of the prompt: " + reason, log)
                        asked = chat(api, [words(api, "RA")], [words(api, "NEXT"), video_part(api, source)])
                        self.bad(Qwen, asked, path, VideoVision, reason)

    def test_a_link_that_expired_beside_media_that_reads(self):
        with pictures.links({"/old.mp4": (403, b"expired"), "/new.mp4": (200, b"CLIP")}) as port:
            url = f"http://127.0.0.1:{port}/"
            body = chat("openai", [words("openai", "RA"), video_part("openai", url + "old.mp4"), openai_part(image(A)),
                                   video_part("openai", url + "new.mp4")], [words("openai", "NEXT")])
            self.good(Qwen, body, PATHS["openai"], VideoVision, "RA", VIDEO_NOTE, "[2]", "<0.5 seconds>", "NEXT")

    def test_a_part_that_was_never_right(self):
        for part in (video_part("openai", ""), video_part("openai", "a.mp4", fps=0)):
            body = chat("openai", [words("openai", "RA"), part], [words("openai", "NEXT")])
            self.good(Qwen, body, PATHS["openai"], VideoVision, "RA", VIDEO_NOTE, "NEXT")

    def test_a_policy_refusal_holds(self):
        with tempfile.TemporaryDirectory() as d:
            clip = Path(d) / "secret.mp4"
            clip.write_bytes(b"CLIP")
            body = chat("openai", [video_part("openai", str(clip))], [words("openai", "NEXT")])
            self.bad(Qwen, body, PATHS["openai"], VideoVision, POLICY, results.Policy.REMOTE)

    def test_where_no_video_can_be_read(self):
        for vision, reason in ((False, "without image input"), (NoFfmpeg, "no FFmpeg libraries found")):
            for api, path in PATHS.items():
                with self.subTest(api=api, reason=reason):
                    body = chat(api, [words(api, "RA"), video_part(api, "a.mp4")], [words(api, "NEXT")])
                    log = self.good(Qwen, body, path, vision, "RA", NO_VIDEOS_NOTE, "SEEN", "NEXT")
                    self.assertIn(reason, log)
                    self.bad(Qwen, chat(api, [video_part(api, "a.mp4")]), path, vision, reason)


class NoImageInput(Earlier):
    def test_a_chat_with_pictures_goes_on(self):
        for dialect, api, path, build in CASES:
            with self.subTest(dialect=dialect.name, api=api):
                body = build({"a": [text("RA"), image(A)]}, user=[text("NEXT")])
                log = self.good(dialect, body, path, False, "RA", NO_IMAGES_NOTE, "NEXT")
                self.assertIn("without image input", log)
                self.bad(dialect, build({"a": [text("RA")]}, user=[text("NEXT"), image(A)]), path, False, NO_VISION)

    def test_the_prompt_is_the_one_of_a_chat_that_never_held_the_picture(self):
        for dialect in DIALECTS:
            with self.subTest(dialect=dialect.name):
                prompts = []
                for part in (image(A), text(NO_IMAGES_NOTE)):
                    post, engine, _ = self.serve(dialect, False)
                    status, raw, _ = self.post_logged(post, PATHS["openai"], openai_request({"a": [text("RA"), part]}, user=[text("Q")]))
                    self.assertEqual(status, 200, raw)
                    prompts.append(engine.requests[-1][0])
                self.assertEqual(*prompts)

    def test_a_system_prompt_with_a_picture_keeps_its_refusal(self):
        body = chat("openai", [words("openai", "RA")], [words("openai", "NEXT")])
        body["messages"].insert(0, {"role": "system", "content": [openai_part(image(A))]})
        self.bad(DIALECTS[0], body, PATHS["openai"], False, NO_VISION)

    def test_counting_tokens(self):
        post, _, _ = self.serve(DIALECTS[0], False)
        body = chat("anthropic", [words("anthropic", "RA"), {"type": "image", "source": {"type": "base64", "data": "AAAA"}}],
                    [words("anthropic", "NEXT")])
        status, raw, _ = self.post_logged(post, "/v1/messages/count_tokens", body)
        self.assertEqual(status, 200, raw)


class Documents(Earlier):
    def test_a_deleted_file_an_expired_link_and_broken_bytes(self):
        with tempfile.TemporaryDirectory() as d, pictures.links({"/old.pdf": (403, b"expired")}) as port:
            broken = Path(d) / "broken.pdf"
            broken.write_bytes(b"%PDF-1.4 x")
            for source, name, reason in ((os.path.join(d, "gone.pdf"), "gone.pdf", "does not exist"),
                                         (f"http://127.0.0.1:{port}/old.pdf", "old.pdf", "answered HTTP 403"),
                                         (str(broken), "broken.pdf", "could not be read as a PDF")):
                for dialect in DIALECTS:
                    for api, path in PATHS.items():
                        with self.subTest(dialect=dialect.name, api=api, reason=reason):
                            note = f'[document "{name}" omitted: it could not be read]'
                            part = document_part(api, source)
                            body = chat(api, [words(api, "RA"), part, words(api, "RB")], [words(api, "NEXT")])
                            log = self.good(dialect, body, path, False, "RA", note, "RB", "SEEN", "NEXT")
                            self.assertIn("an earlier user document was left out of the prompt: ", log)
                            self.bad(dialect, chat(api, [words(api, "RA")], [words(api, "NEXT"), part]), path, False, reason)

    def test_in_a_tool_result(self):
        body = openai_request({"a": [text("RA")]}, user=[text("NEXT")])
        body["messages"][2]["content"].append({"type": "file", "file": {"filename": "x.pdf", "file_data": "@@"}})
        self.good(Qwen, body, PATHS["openai"], False, Qwen.result_open, "RA", '[document "x.pdf" omitted: it could not be read]',
                  Qwen.result_close, "NEXT")
        del body["messages"][3]
        self.bad(Qwen, body, PATHS["openai"], False, "not valid base64")

    def test_beside_a_picture_that_reads(self):
        body = chat("openai", [openai_part(image(A)), {"type": "file", "file": {"file_data": "@@"}}], [words("openai", "NEXT")])
        self.good(Qwen, body, PATHS["openai"], VideoVision, "[2]", "[document omitted: it could not be read]", "NEXT")

    def test_a_policy_refusal_holds_and_says_why_in_the_log(self):
        with tempfile.TemporaryDirectory() as d:
            secret = Path(d) / "secret.txt"
            secret.write_text("x")
            for api, path in PATHS.items():
                body = chat(api, [document_part(api, str(secret))], [words(api, "NEXT")])
                log = self.bad(Qwen, body, path, False, POLICY, results.Policy.REMOTE)
                self.assertEqual(log.count("[server] error: document"), 1, log)

    def test_a_system_prompt_keeps_its_refusal(self):
        body = chat("openai", [words("openai", "RA")], [words("openai", "NEXT")])
        body["messages"].insert(0, {"role": "system", "content": [document_part("openai", "C:/no/such.txt")]})
        self.bad(Qwen, body, PATHS["openai"], False, "does not exist")

    def test_the_marker_of_a_refusal_in_a_clients_own_text_is_nothing(self):
        part = {"type": "text", "text": "RA", "_refused": "x"}
        body = chat("openai", [part, openai_part(image(A)), {"type": "file", "file": {"file_data": "@@"}}], [part])
        self.good(Qwen, body, PATHS["openai"], VideoVision, "RA", "[2]", "[document omitted", "RA")

    def test_a_document_that_reads_is_unchanged(self):
        data = "data:text/plain;base64," + base64.b64encode(b"port 9473").decode()
        body = chat("openai", [{"type": "file", "file": {"filename": "n.txt", "file_data": data}}], [words("openai", "NEXT")])
        self.good(Qwen, body, PATHS["openai"], False, '<document name="n.txt">\nport 9473\n</document>', "NEXT", warnings=0)

    def test_a_video_past_the_size_limit(self):
        with mock.patch.object(image_source, "VIDEO_MAX_BYTES", 16):
            body = chat("openai", [video_part("openai", "data:video/mp4;base64," + "A" * 64)], [words("openai", "NEXT")])
            self.good(Qwen, body, PATHS["openai"], VideoVision, VIDEO_NOTE, "NEXT")


if __name__ == "__main__":
    unittest.main()
