"""The image encoder as a program of its own: a path in its ENC and ENCV lines is quoted with the escapes it reads, and a picture
that ends it or that it does not finish costs that picture, in a later turn of the chat too."""
import base64
import io
import json
import math
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.api import documents
from serve.engine import lifeline, vision
from serve.engine.beat import Wait
from serve.engine.encode_groups import EncodeTurns
from serve.engine.errors import ClientGone, NotSent
from serve.engine.vision import EngineVision, Vision, _enc_path
from serve.models.mistral5 import ARGS, Mistral5Parser
from serve.tests.test_encode_turns import Served, picture, url
from serve.totals import _counted_for, totals_load_file
from serve.util.turn import Turn


class EncPath(unittest.TestCase):
    def test_a_simple_path_is_unchanged(self):
        self.assertEqual(_enc_path(r"C:\temp\img.png"), r"C:\temp\img.png")

    def test_a_path_with_a_space_is_quoted_and_escaped(self):
        self.assertEqual(_enc_path(r"C:\tmp space\img.png"), r'"C:\\tmp space\\img.png"')
        self.assertEqual(_enc_path(r'C:\tmp "x"\img.png'), r'"C:\\tmp \"x\"\\img.png"')

    def test_a_line_break_or_nul_is_refused(self):
        for bad in ("a\nb", "a\rb", "a\0b"):
            with self.assertRaises(ValueError):
                _enc_path(bad)

    def test_enc_writes_the_quoted_fields(self):
        v = Vision.__new__(Vision)
        v.work = Turn()
        v.proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO("OK 7 2 2 5\n"), poll=lambda: None)
        v.stopped = False
        line = v._enc(Path(r"C:\tmp space\img.png"), Path(r"C:\tmp space\out.sve"))
        self.assertEqual(line, "OK 7 2 2 5")
        self.assertEqual(v.proc.stdin.getvalue(),
                         'ENC "C:\\\\tmp space\\\\img.png" "C:\\\\tmp space\\\\out.sve"\n')

    def test_encv_writes_the_quoted_fields(self):
        for words, tail in (("", ""), ("fps=4 max_frames=16", " fps=4 max_frames=16")):
            with self.subTest(words=words):
                v = Vision.__new__(Vision)
                v.work = Turn()
                v.proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO("OK 2 4 8 8 0.5,1.5\n"), poll=lambda: None)
                v.stopped = False
                line = v._encv(Path(r"C:\tmp space\a.vid"), Path(r"C:\tmp space\a.part"), words)
                self.assertEqual(line, "OK 2 4 8 8 0.5,1.5")
                self.assertEqual(v.proc.stdin.getvalue(),
                                 'ENCV "C:\\\\tmp space\\\\a.vid" "C:\\\\tmp space\\\\a.part"' + tail + "\n")


class Wave3PythonFixes(unittest.TestCase):
    def test_encode_turns_engine_again_passes_seen(self):
        seen_args = []
        svc = SimpleNamespace(
            vision=SimpleNamespace(in_engine=True),
            load_failures=7,
            fifo=Turn(),
            encoding=False,
            engine=SimpleNamespace(batch=2),
            last_request_at=0.0,
            _vision_down=lambda: False,
            ensure_loaded=lambda seen=None: seen_args.append(seen),
        )
        calls = 0

        def fake_encode():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise NotSent("restarted")
            return "OK 4 2 2 5"

        with EncodeTurns(svc).used() as turns:
            with turns.take(frozenset({"k1"})):
                self.assertEqual(EngineVision._ask_engine(fake_encode), "OK 4 2 2 5")
        self.assertEqual(seen_args, [7, 7])

    def test_sidecar_encode_files_stops_between_pictures_on_client_gone(self):
        v = Vision.__new__(Vision)
        v.work = Turn()
        v.stopped = False
        calls = []
        cancel = threading.Event()

        def fake_enc(img, part):
            calls.append(img.name)
            cancel.set()
            return "OK 4 2 2 5"

        v._enc = fake_enc
        wait = Wait(client=lambda: cancel, send=lambda: None)
        with wait.as_current():
            lines = list(v._encode_files([(Path("a.img"), Path("a.part")), (Path("b.img"), Path("b.part"))]))
        self.assertEqual(lines, ["OK 4 2 2 5"])
        self.assertEqual(calls, ["a.img"])

    def test_mistral5_hold_bare_releases_non_json_immediately(self):
        p = Mistral5Parser(thinking=False, tools=[{"name": "get_weather", "parameters": {"required": ["city"]}}], marked=True)
        evs = p.feed("get_weather" + p._separator + " not json text")
        text = "".join(e.text for e in evs if e.kind == "content")
        self.assertIn("get_weather", text)
        self.assertIn("not json text", text)
        self.assertFalse(p._bare)
        self.assertFalse(p._bare_args)

    def test_documents_keep_drops_stale_unlucky_key_when_capped_succeeds(self):
        key = "pdf:test-stale-drop:None:True"
        capped = f"{key}:4"
        stale_hit = documents._Kept((2, None, ({"type": "text", "text": "old"},)), 0, 1.0, 1)
        good_hit = documents._Kept((2, None, ({"type": "text", "text": "new"},)), 4, math.inf, 2)
        with documents._cache_lock:
            documents._cache.pop(key, None)
            documents._cache.pop(capped, None)
        try:
            documents._keep(key, stale_hit)
            documents._keep(capped, good_hit, drop=key)
            hit = documents._kept(key, 4)
            self.assertEqual(hit, good_hit)
            with documents._cache_lock:
                self.assertNotIn(key, documents._cache)
        finally:
            with documents._cache_lock:
                documents._cache.pop(key, None)
                documents._cache.pop(capped, None)

    def test_totals_reads_utf8_with_bom(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "basalt_config.totals.json"
            payload = {"model": "Qwen4", "pack": "q4.basalt", "requests": 5}
            p.write_text(json.dumps(payload), encoding="utf-8-sig")
            self.assertEqual(totals_load_file(p), payload)
            self.assertEqual(_counted_for(str(p), "model"), "Qwen4")
            self.assertEqual(_counted_for(str(p), "pack"), "q4.basalt")


# Reads its lines as basalt-vision does; the picture's red value says what becomes of it.
ENCODER = """
import re, struct, sys
from PIL import Image
print("READY 2048", flush=True)
for line in sys.stdin:
    img, out = (p.replace(chr(92) * 2, chr(92)) for p in re.findall('"(.*?)"', line) or line.split()[1:3])
    with Image.open(img) as opened:
        red = opened.convert("RGB").getpixel((0, 0))[0]
    if red == 200:
        sys.exit(3)
    if red == 201:
        sys.stdin.read()
    if red == 202:
        print("ERR bad PNG", flush=True)
        continue
    with open(out, "wb") as f:
        f.write(struct.pack("<I", 400) + b"%08d" % red * 50)
    print("OK 4 2 2 5 fit=64x64", flush=True)
"""


class InAChat(Served):
    """The server over HTTP, a scripted engine for the text and an encoder of its own for the pictures."""
    CRASH, SILENT, REFUSED = 200, 201, 202

    def begin(self):
        self.start()
        self.encoders = []

        def popen(args, **options):
            if args[0] != "an-encoder":
                return self.world.popen(args, **options)
            self.encoders.append(self.popen([sys.executable, "-c", ENCODER], **options))
            return self.encoders[-1]
        self.enterContext(mock.patch.object(lifeline, "popen", popen))
        self.vision = self.svc.vision = vision.Vision({"vision_bin": "an-encoder", "model": "x"})
        self.addCleanup(self.vision.close)

    def setUp(self):
        self.popen = lifeline.popen                     # before start() puts the scripted engine in its place

    @staticmethod
    def later(red: int, turns: int) -> list:
        """A chat whose first message has the picture, as its client sends it at its `turns`th message."""
        first = [{"type": "image_url", "image_url": {"url": url(picture(red))}}, {"type": "text", "text": "<<1>>"}]
        messages = [{"role": "user", "content": first}]
        for n in range(2, turns + 1):
            messages += [{"role": "assistant", "content": "red"}, {"role": "user", "content": f"<<{n}>>"}]
        return messages

    def say(self, messages: list, stream: bool) -> tuple[int, str]:
        return self.text_of(self.finish(self.open({"model": "basalt", "max_tokens": 50, "stream": stream, "reasoning_effort": "none",
                                                   "messages": messages})))

    def test_a_chat_goes_on_after_a_picture_that_cannot_be_read(self):
        """The message that asks for it is refused, and the ones after it get a note in its place."""
        for red, why, limit in ((self.CRASH, "the vision encoder stopped", 60), (self.SILENT, "it said nothing for 1 s", 0.6), (self.REFUSED, "bad PNG", 60)):
            for stream in (False, True):
                with self.subTest(why, stream=stream), mock.patch.object(vision, "VISION_ENCODE_S", limit):
                    self.begin()
                    status, said = self.say(self.later(red, 1), stream)
                    self.assertIn(status, (400, 500) if stream else (400,))     # a stream may have begun: an error event
                    self.assertIn("the image could not be read: " + why, said)
                    self.assertIn("[server] error: the image could not be read: " + why, self.said.getvalue())
                    for turns in (2, 3):
                        self.assertEqual(self.say(self.later(red, turns), stream), (200, f"r{turns}:."))
                    self.assertIn("an earlier user picture was left out of the prompt: the image could not be read: " + why, self.said.getvalue())
                    self.assertEqual(self.world.faults, [])

    def test_the_other_apis_too(self):
        self.begin()
        data = base64.b64encode(picture(self.CRASH)).decode()
        messages = [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}]},
                    {"role": "assistant", "content": "red"}, {"role": "user", "content": "<<2>>"}]
        inputs = [{"role": "user", "content": [{"type": "input_image", "image_url": url(picture(self.CRASH))}]},
                  {"role": "assistant", "content": [{"type": "output_text", "text": "red"}]}, {"role": "user", "content": "<<2>>"}]
        for path, body, want in (("/v1/messages", {"max_tokens": 50, "messages": messages}, b"r2:."),
                                 ("/v1/messages/count_tokens", {"messages": messages}, b'"input_tokens"'),
                                 ("/v1/responses", {"max_output_tokens": 50, "input": inputs}, b"r2:.")):
            for _ in range(2):
                with self.subTest(path):
                    raw = self.finish(self.open({"model": "basalt", **body}, path))
                    self.assertIn(b" 200 ", raw.split(b"\r\n")[0], raw)
                    self.assertIn(want, raw)
        self.assertEqual(self.text_of(self.finish(self.open(self.body(3, [picture(9)])))), (200, "r3:00000009."))      # the next picture has a new encoder

    def test_a_client_that_leaves_while_its_picture_is_read_ends_that(self):
        self.begin()
        s = self.open({"model": "basalt", "max_tokens": 50, "stream": True, "messages": self.later(self.SILENT, 1)})
        self.until(self.vision.work.locked)
        time.sleep(0.2)
        s.close()
        self.until(lambda: self.encoders[0].poll() is not None)         # the limit for a picture is five minutes
        self.assertEqual(self.ask(2, [picture(9)]), (200, "r2:00000009."))


if __name__ == "__main__":
    unittest.main()
