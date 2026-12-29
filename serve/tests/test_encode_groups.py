"""A request with many pictures: encoded a group at a time, refused as soon as it cannot fit, with others' turns in between."""
from __future__ import annotations

import contextlib
import io
import json
import queue
import shlex
import socket
import subprocess
import sys
import threading
import time
import tracemalloc
import unittest
from base64 import b64decode, b64encode
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image

from serve import service as service_module
from serve.engine import encode_groups
from serve.engine.errors import EngineDied
from serve.engine.media_file import ReadMedia
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.engine.vision import EngineVision, Vision
from serve.frontend import ChatTemplate, media_of
from serve.handler import Server, make_handler
from serve.models import Dialect, dialect_for
from serve.prompt import CTX_SLACK, ContextOverflow
from serve.service import Service
from serve.util.text import ByteTokenizer
from serve.util.turn import Turn

ROOT = Path(__file__).resolve().parents[2]
GROUP = encode_groups.FIRST_GROUP


def picture(n: int, size=(64, 64), fmt="PNG") -> bytes:
    """A picture of its own for every `n`."""
    out = io.BytesIO()
    Image.new("RGB", size, (n % 256, n // 256, 7)).save(out, fmt, lossless=True)
    return out.getvalue()


def rows_of(data: bytes) -> int:
    with Image.open(io.BytesIO(data)) as im:
        im.load()                                       # a cut-off picture is refused, as the decoder does
        return (im.size[0] // 32) * (im.size[1] // 32)


def pictures_of(arch):
    """The default dialect with what the server knows of `arch`'s image encoder."""
    base, model = type(dialect_for(None)), dialect_for(arch)
    return type("Pictures", (base,), {k: getattr(model, k) for k in ("picture_rows", "picture_s") if hasattr(model, k)})()


class Encoder:
    """The engine's side of ENC: `each_s` a picture, and like the engine it answers when the whole command is done. `counted`:
    the time is only counted, so the test does not depend on the computer: a command within the limit is answered at once, a
    longer one fails and stands in `killed`."""

    def __init__(self, each_s=0.0, limit_s=300.0, row_bytes=1, counted=False):
        self.commands, self.each_s, self.killed, self.row_bytes, self.counted = [], each_s, [], row_bytes, counted
        eng = self.engine = ProcessEngine.__new__(ProcessEngine)
        eng.lines, eng.ended, eng.unloaded, eng.silent_note, eng.batch = queue.Queue(), False, False, None, 0
        eng.wlock = threading.Lock()
        eng.ENC_TIMEOUT_S = limit_s
        eng.proc = SimpleNamespace(poll=lambda: None, kill=lambda: self.killed.append(1), wait=lambda timeout=None: 0,
                                   stdin=SimpleNamespace(write=self.command, flush=lambda: None))
        self.on_command, self.stops = None, 0

    def command(self, text):
        if text == "STOP\n":                               # an engine without the look reads on
            self.stops += 1
            return
        words = shlex.split(text.replace("\\", "/"))
        assert words[0] == "ENC", text
        jobs = list(zip(words[1::2], words[2::2]))
        self.commands.append(len(jobs))
        if self.on_command is not None:
            self.on_command(len(self.commands))
        threading.Thread(target=self.work, args=(jobs,), daemon=True).start()

    def work(self, jobs):
        out = []
        if self.counted and len(jobs) * self.each_s > self.engine.ENC_TIMEOUT_S:
            self.killed.append(f"{len(jobs)} pictures in one command")
            self.engine.lines.put("ENC ERR past the limit\n")
            return
        for img, part in jobs:
            time.sleep(0 if self.counted else self.each_s)
            try:
                data = Path(img).read_bytes()
                if data[:4] == b"RIFF":
                    raise ValueError("the decoder reads no WebP")
                n = rows_of(data)
            except (OSError, ValueError, SyntaxError) as e:
                self.engine.lines.put(f"ENC ERR {type(e).__name__}\n")
                return
            Path(part).write_bytes(b"r" * n * self.row_bytes)
            out.append(f"ENC OK {n} 2 2 5 fit=64x64\n")
        for line in out:
            self.engine.lines.put(line)


class Pictures(unittest.TestCase):
    def service(self, context=100_000, vision=None, arch=None, **encoder):
        """`arch`: a model whose encoder's limits hold, with the prompts of the test tokenizer."""
        tok = ByteTokenizer()
        self.enc = Encoder(**encoder)
        if vision is None:
            vision = EngineVision({})
            vision.attach(self.enc.engine)
        self.addCleanup(vision._close_workdir)
        svc = Service(MockEngine(tok, "</think>\n\nok", max_context=context), tok,
                      ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), vision=vision, dialect=pictures_of(arch))
        self.pictures = {}
        patch = mock.patch("serve.engine.vision.load_image", side_effect=lambda source, *_: self.pictures[source])
        patch.start()
        self.addCleanup(patch.stop)
        return svc

    def turns(self, *turns):
        """A conversation with these pictures in its user turns."""
        messages = []
        for k, pictures in enumerate(turns):
            parts = []
            for data in pictures:
                name = f"p{len(self.pictures)}"
                self.pictures[name] = data
                parts.append({"type": "image", "source": name})
            if k:
                messages.append({"role": "assistant", "content": "yes"})
            messages.append({"role": "user", "content": [*parts, {"type": "text", "text": "look"}]})
        return messages

    def prepare(self, svc, messages, max_new=None):
        with contextlib.redirect_stdout(io.StringIO()) as self.out:
            return svc.prepare(messages, None, {}, max_new)

    def assertClean(self, svc):
        """Nothing of the request is left behind."""
        self.assertEqual(svc.vision.pinned, {})
        self.assertEqual(svc.images_waiting, 0)
        self.assertTrue(svc.fifo.acquire(blocking=False))
        svc.fifo.release()
        self.assertEqual(list(svc.vision.dir.glob("*.img")) + list(svc.vision.dir.glob("*.part")), [])


class ManyPictures(Pictures):
    """Here every picture is an eighth of a group's work."""

    def setUp(self):
        for name, value in (("encode_seconds", lambda rows, least: 1.0), ("GROUP_S", float(GROUP))):
            patch = mock.patch.object(encode_groups, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    # ---- the time limit

    def test_forty_pictures_outlast_the_limit_of_one_command(self):
        svc = self.service(each_s=10.0, counted=True)               # 400 s of work in all, the limit is 300
        pictures = [picture(n, (32 * (1 + n % 5), 32)) for n in range(40)]
        ids, _, _ = self.prepare(svc, self.turns(pictures))
        self.assertEqual(self.enc.killed, [])
        self.assertEqual(self.enc.commands, [GROUP] * 5)
        pad = svc.tok.encode(svc.dialect.image_pad, parse_special=True)[0]
        self.assertEqual(ids.count(pad), sum(1 + n % 5 for n in range(40)))
        # in the request's file every picture has its rows, in order
        self.assertEqual([m.rows for m in svc.embeddings.path.media], [1 + n % 5 for n in range(40)])
        svc.drop_embeddings()
        self.assertClean(svc)

    def test_a_silent_engine_is_still_ended(self):
        svc = self.service(each_s=1.0, limit_s=0.05)
        with self.assertRaises(EngineDied):
            self.prepare(svc, self.turns([picture(n) for n in range(20)]))
        self.assertEqual(self.enc.commands, [GROUP])
        self.assertEqual(self.enc.killed, [1])
        self.assertClean(svc)

    def test_pictures_read_again_for_the_engine_go_in_groups_too(self):
        # MediaFile.supply: the engine has lost the conversation and asks for the rows of pictures it had read
        svc = self.service(each_s=10.0, counted=True)
        self.prepare(svc, self.turns([picture(n) for n in range(40)]))
        file = svc.embeddings.path
        file.read()
        self.prepare(svc, self.turns([picture(n) for n in range(40)]))
        again = svc.embeddings.path
        self.assertEqual(again.with_rows, set())
        for key in list(svc.vision.cache):
            svc.vision._forget(key)
        self.enc.commands.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(again.supply("media rows needed " + ",".join(map(str, range(40)))))
        self.assertEqual(self.enc.commands, [GROUP] * 5)
        self.assertEqual(self.enc.killed, [])
        svc.drop_embeddings()

    def test_up_to_eight_pictures_are_one_command_as_before(self):
        svc = self.service()
        self.prepare(svc, self.turns([picture(n) for n in range(GROUP)]))
        self.assertEqual(self.enc.commands, [GROUP])
        self.prepare(svc, self.turns([picture(n) for n in range(GROUP + 3)]))     # eight of them are encoded already
        self.assertEqual(self.enc.commands, [GROUP, 3])

    def test_a_picture_sent_twice_is_encoded_once(self):
        svc = self.service()
        self.prepare(svc, self.turns([picture(n % 10) for n in range(30)]))
        self.assertEqual(self.enc.commands, [GROUP, 2])

    def test_a_small_cache_drops_none_of_the_request(self):
        svc = self.service()
        svc.vision.cache_limit = 1
        self.prepare(svc, self.turns([picture(n) for n in range(30)]))
        self.assertEqual(sum(self.enc.commands), 30)
        svc.drop_embeddings()
        self.assertClean(svc)

    def test_the_encoder_process_beside_the_engine(self):
        # --vision cpu: one picture a command as ever, but others get their turn and a long request ends early
        v = Vision.__new__(Vision)
        v._init_workdir("basalt-vision")
        v.work, v.lock, v.cache, v.cache_bytes, v.pinned, v.videos, v.raw_keys = Turn(), threading.Lock(), {}, 0, {}, {}, {}
        v.seen, done = ReadMedia(), []

        def enc(img, out):
            done.append(1)
            out.write_bytes(b"rows")
            return f"OK {rows_of(img.read_bytes())} 2 2 5"
        v._enc, v.alive = enc, lambda: True
        svc = self.service(context=400, vision=v)
        with self.assertRaises(ContextOverflow):
            self.prepare(svc, self.turns([picture(n, (320, 320)) for n in range(40)]))
        self.assertEqual(len(done), GROUP)
        self.assertClean(svc)

    # ---- what cannot fit

    def test_equal_pages_that_cannot_fit_end_after_the_first_group(self):
        svc = self.service(context=3000)
        # in earlier turns: a refused picture there is tried alone and left out, a request that is too long is not
        with self.assertRaises(ContextOverflow) as caught:
            self.prepare(svc, self.turns([picture(n, (320, 320)) for n in range(40)], []))
        self.assertEqual(self.enc.commands, [GROUP])
        e = caught.exception
        self.assertEqual((e.prompt, e.context), (3000, 3000))                    # 30 pages of 100: the least that is too much
        self.assertIn("at least 3000 tokens", str(e))
        self.assertIn("prompt is too long: 3000 tokens > 2991 maximum", e.anthropic_text())
        self.assertClean(svc)

    def test_different_pages_end_after_the_group_that_passes_the_limit(self):
        svc = self.service(context=3000)
        pages = [picture(n, (320, 320 + n)) for n in range(20)] + [picture(n, (320, 640 + n)) for n in range(20)]
        with self.assertRaises(ContextOverflow) as caught:
            self.prepare(svc, self.turns(pages, []))
        self.assertEqual(self.enc.commands, [GROUP] * 4)                      # 20 x 100 + 12 x 200 rows
        self.assertEqual(caught.exception.prompt, 20 * 100 + 12 * 200)

    def test_the_sum_starts_with_the_pictures_already_encoded(self):
        for engine_has_read in (False, True):
            with self.subTest(engine_has_read=engine_has_read):
                svc = self.service(context=100_000)
                first = [picture(n, (320, 320 + n)) for n in range(20)]
                self.prepare(svc, self.turns(first))
                if engine_has_read:                                          # known by name from here on, their rows forgotten
                    svc.embeddings.path.read()
                    for key in list(svc.vision.cache):
                        svc.vision._forget(key)
                new = [picture(100 + n, (321 + n, 320)) for n in range(20)]
                self.enc.commands.clear()
                svc.engine.max_context = 1500
                with self.assertRaises(ContextOverflow) as caught:
                    self.prepare(svc, self.turns(first, new))
                self.assertEqual(self.enc.commands, [])                     # nothing to encode to know that
                self.assertEqual(caught.exception.prompt, 2000)
                svc.engine.max_context = 2700
                with self.assertRaises(ContextOverflow) as caught:
                    self.prepare(svc, self.turns(first, new))
                self.assertEqual(self.enc.commands, [GROUP])
                self.assertEqual(caught.exception.prompt, 2800)
                self.assertClean(svc)

    def test_the_early_count_refuses_nothing_that_fits(self):
        for fmt in ("PNG", "JPEG"):
            with self.subTest(fmt):
                svc = self.service()
                pages = [picture(n, (64 + 32 * (n % 3), 64), fmt) for n in range(30)]
                ids, _, _ = self.prepare(svc, self.turns(pages))
                svc.engine.max_context = len(ids) + CTX_SLACK + 1            # room for one token of an answer
                svc.vision = EngineVision({})
                svc.vision.attach(self.enc.engine)
                self.addCleanup(svc.vision._close_workdir)
                self.assertEqual(self.prepare(svc, self.turns(pages))[2], 1)
                svc.engine.max_context -= 1
                with self.assertRaises(ContextOverflow) as caught:
                    self.prepare(svc, self.turns(pages))
                self.assertEqual(caught.exception.prompt, len(ids))          # the exact count, at the end as ever
                self.assertNotIn("at least", str(caught.exception))

    def test_a_page_that_does_not_read_is_not_counted_ahead(self):
        # its header gives a size, but it is left out of the prompt in the end: such a chat goes on
        svc = self.service(context=2500)
        good = [picture(n, (320, 320)) for n in range(12)]
        cut = [picture(100 + n, (320, 320))[:-30] for n in range(20)]
        ids, _, _ = self.prepare(svc, self.turns(good, cut, []))
        pad = svc.tok.encode(svc.dialect.image_pad, parse_special=True)[0]
        self.assertEqual(ids.count(pad), 1200)

    def test_counting_tokens_counts_what_does_not_fit(self):
        svc = self.service(context=3000, each_s=10.0, counted=True)
        messages = self.turns([picture(n, (320, 320)) for n in range(40)])
        with contextlib.redirect_stdout(io.StringIO()):
            n = svc.count_media_tokens(messages, None, {}, None, None, media_of(messages))
        self.assertGreater(n, 4000)
        self.assertEqual(self.enc.commands, [GROUP] * 5)

    def count(self, svc, messages):
        with contextlib.redirect_stdout(io.StringIO()) as self.out:
            return svc.count_media_tokens(messages, None, {}, None, None, media_of(messages))

    def test_counting_tokens_holds_one_group_at_a_time(self):
        # 600 scanned pages are 10 GB of rows on Qwen4 and 16 GB on Muse Glimmer and Mistral 5
        svc = self.service(row_bytes=2000)
        svc.vision.cache_limit = 1_000_000
        messages, on_disk = self.turns([picture(n, (320, 320)) for n in range(80)]), []       # 200,000 bytes each
        self.enc.on_command = lambda n: on_disk.append(sum(f.stat().st_size for f in svc.vision.dir.glob("*.sve")))
        self.count(svc, self.turns([picture(999)]))                                              # what the first run imports
        tracemalloc.start()
        try:
            n = self.count(svc, messages)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertGreater(n, 8000)
        self.assertLess(peak, 3 * GROUP * 200_000)
        self.assertLessEqual(max(on_disk), 1_000_000)
        self.assertClean(svc)

    def test_a_count_in_groups_is_the_prompt_the_request_would_have(self):
        # some known already, some twice, converted ones, one in an earlier turn that does not read, and a video
        svc = self.service()
        pictures = [picture(n, (64 + 32 * (n % 3), 64), "WEBP" if n % 5 == 0 else "PNG") for n in range(24)]
        self.prepare(svc, self.turns(pictures[3:6]))
        for clip in (False, True):
            with self.subTest(clip=clip):
                messages = self.turns([*pictures, picture(500)[:-30]], [pictures[1], picture(600)])
                if clip:
                    svc.vision.engine.video = "on FFmpeg 8"
                    svc.vision.read_video = lambda *_: b"clip"
                    svc.vision._encv = lambda vid, out, words: out.write_bytes(b"v" * 6) and "OK 2 3 1 5 0.25,1.375"
                    messages[0]["content"].insert(4, {"type": "video", "source": "a.mp4"})
                count = self.count(svc, messages)
                self.assertClean(svc)
                self.assertEqual(count, len(self.prepare(svc, messages)[0]))
                svc.drop_embeddings()

    def test_debug_lines_of_a_count(self):
        svc = self.service()
        with mock.patch.object(service_module, "DEBUG", True):
            self.prepare(svc, self.turns([picture(n) for n in range(3)]))
            self.count(svc, self.turns([picture(n) for n in range(20)]))
        lines = [s for s in self.out.getvalue().splitlines() if s.startswith("[server] image ")]
        self.assertEqual(len(lines), 20)
        for n, line in enumerate(lines):
            self.assertIn("canvas=64x64 tokens=4 ", line)
            self.assertEqual("cache=hit" in line, n < 3, line)

    # ---- others' turns

    def test_a_text_request_gets_the_turn_after_the_running_group(self):
        svc = self.service(each_s=0.02)
        got, started = [], threading.Event()

        def text_request():
            started.wait(10)
            with svc.fifo:
                # the encoder's own lock is free as well: an engine start takes it while it holds the turn
                free = svc.vision.lock.acquire(timeout=1)
                got.append((len(self.enc.commands), free))
                if free:
                    svc.vision.lock.release()
                time.sleep(0.2)
                got.append((len(self.enc.commands), free))
        self.enc.on_command = lambda n: started.set()
        other = threading.Thread(target=text_request)
        other.start()
        self.prepare(svc, self.turns([picture(n) for n in range(40)]))
        other.join(10)
        self.assertEqual(got, [(1, True), (1, True)])                       # after the first group, and none ran beside it
        self.assertEqual(self.enc.commands, [GROUP] * 5)

    def test_an_idle_unload_does_not_come_between_the_groups(self):
        svc = self.service()
        svc.last_request_at = 1.0                                           # long ago
        seen = []
        self.enc.on_command = lambda n: seen.append(svc.last_request_at)
        self.prepare(svc, self.turns([picture(n) for n in range(20)]))
        self.assertEqual(seen[0], 1.0)
        self.assertGreater(seen[1], 1.0)

    def test_converted_pictures_survive_a_full_map(self):
        # pictures the decoder does not read are known by the bytes they came as; that map is short and shared
        svc = self.service()
        pictures = [picture(n, fmt="WEBP") for n in range(30)]
        self.prepare(svc, self.turns(pictures))
        for key in list(svc.vision.cache)[:20]:
            svc.vision._forget(key)
        real_read = svc.vision.read

        def read(*a):                                                       # as sent: they were known when it looked
            real_read(*a)
            return list(pictures)
        svc.vision.read = read
        self.enc.on_command = lambda n: svc.vision.raw_keys.clear()
        self.prepare(svc, self.turns(pictures))
        self.assertEqual(sum(self.enc.commands), 50)

    def test_a_client_that_leaves_ends_its_request_at_the_next_group(self):
        svc = self.service(context=50)                                       # nothing would fit: a count goes on all the same
        httpd = Server(("127.0.0.1", 0), make_handler(svc))
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 10)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        parts = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64encode(picture(n)).decode()}}
                 for n in range(40)]
        # the loader is the test's own: a source is the picture's bytes
        for path, fits in (("/v1/messages/count_tokens", False), ("/v1/messages", True)):
            with self.subTest(path), mock.patch("serve.engine.vision.load_image", lambda source, *_: b64decode(source.split(",")[-1])), \
                    contextlib.redirect_stdout(io.StringIO()):
                svc.engine.max_context = 100_000 if fits else 50
                for key in list(svc.vision.cache):
                    svc.vision._forget(key)
                self.enc.commands.clear()
                body = json.dumps({"model": "basalt", "max_tokens": 5, "messages": [{"role": "user", "content": parts}]}).encode()
                with socket.create_connection(httpd.server_address, timeout=10) as s:
                    self.enc.on_command = lambda n, s=s: s.shutdown(socket.SHUT_RDWR) if n == 2 else None
                    s.sendall(b"POST %s HTTP/1.0\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n"
                              % (path.encode(), len(body)) + body)
                    end = time.monotonic() + 10
                    while (svc.images_waiting or not self.enc.commands) and time.monotonic() < end:
                        time.sleep(0.01)
                self.assertEqual(self.enc.commands, [GROUP] * 2)
                self.assertClean(svc)

    # ---- --debug

    def test_debug_lines_keep_their_pictures(self):
        svc = self.service()
        self.prepare(svc, self.turns([picture(n) for n in range(3)]))
        with mock.patch.object(service_module, "DEBUG", True):
            self.prepare(svc, self.turns([picture(n, (64, 64) if n < 3 else (64, 32 * n)) for n in range(20)]))
        lines = [s for s in self.out.getvalue().splitlines() if s.startswith("[server] image ")]
        self.assertEqual(len(lines), 20)
        for n, line in enumerate(lines):
            self.assertIn(f"image {n + 1} size=64x{64 if n < 3 else 32 * n} ", line)
            self.assertIn(f"tokens={4 if n < 3 else 2 * n} ", line)
            self.assertEqual("cache=hit" in line, n < 3, line)
            self.assertIn("ms=0.0" if n < 3 else "ms=5.0", line)

    def test_debug_names_the_refused_group(self):
        svc = self.service()
        pictures = [picture(n) for n in range(20)]
        pictures[10] = pictures[10][:-30]
        with mock.patch.object(service_module, "DEBUG", True), self.assertRaises(ValueError):
            self.prepare(svc, self.turns(pictures))
        lines = [s for s in self.out.getvalue().splitlines() if s.startswith("[server] image ")]
        self.assertEqual([k for k, s in enumerate(lines) if "status=refused" in s], list(range(8, 16)))
        self.assertTrue(all("tokens=4 " in s for s in lines[:8]), lines)


class GroupSize(Pictures):
    """How much goes into one command."""
    A4 = (1240, 1754)                                                        # 150 dpi: 2,052 of the scripted encoder's rows

    def test_a_long_scan_goes_in_commands_of_half_a_minute(self):
        # between two of them a new request gets in; another command cost 0.05 s on Muse Glimmer and 0.15 s on Qwen4
        svc = self.service(context=1_000_000)
        self.prepare(svc, self.turns([picture(n, self.A4) for n in range(160)]))
        self.assertEqual(sum(self.enc.commands), 160)
        self.assertGreaterEqual(min(self.enc.commands[:-1]), 13)
        # Mistral 5 took 1.9 s for such a page
        self.assertLess(max(self.enc.commands) * 1.9, 45)

    def test_a_dozen_pages_stay_one_command(self):
        svc = self.service(context=262_144)
        self.prepare(svc, self.turns([picture(n, self.A4) for n in range(12)]))
        self.assertEqual(self.enc.commands, [12])

    def test_a_book_past_the_context_starts_with_a_few_pages(self):
        svc = self.service(context=262_144)
        book = self.turns([picture(n, self.A4) for n in range(160)])
        with self.assertRaises(ContextOverflow):
            self.prepare(svc, book)
        self.assertEqual(self.enc.commands, [GROUP])
        other = self.turns([picture(1000 + n, self.A4) for n in range(160)])
        with self.assertRaises(ContextOverflow):                              # by now the server knows the rows of such a page
            self.prepare(svc, other)
        self.assertEqual(self.enc.commands, [GROUP])

    def test_many_small_pages_whose_weights_come_from_the_file(self):
        # measured with too little free RAM for the encoder's weights: a page of 595 x 842 took 1.06 s on Mistral 5 (713 rows)
        # and 1.17 s on Muse Glimmer (682 rows)
        for arch, rows, each_s in (("mistral5", 713, 1.06), ("museglimmer", 682, 1.17)):
            with self.subTest(arch), mock.patch(f"{__name__}.rows_of", lambda data, rows=rows: rows):
                svc = self.service(context=262_144, arch=arch, each_s=each_s, counted=True)
                self.prepare(svc, self.turns([picture(n, (32, 32)) for n in range(350)]))
                self.assertEqual(self.enc.killed, [])
                self.assertEqual(sum(self.enc.commands), 350)
                self.assertLess(max(self.enc.commands) * each_s, 60)
                svc.drop_embeddings()

    def test_qwen4_small_pictures_stay_one_command(self):
        # its smaller weights cost little to read again: 0.1 s for each of 40 pictures of 560 x 560
        svc = self.service(context=262_144, arch="qwen4exp")
        self.prepare(svc, self.turns([picture(n) for n in range(300)]))
        self.assertEqual(self.enc.commands, [300])

    def test_large_plans_go_one_at_a_time(self):
        # Qwen4 took 31.6 s for one A1 plan: ten in one command passed the limit although they fit the context
        out = io.BytesIO()
        Image.new("1", (7016, 9933)).save(out, "PNG")
        plans, vision = [out.getvalue()] * 10, SimpleNamespace()
        self.assertEqual(encode_groups.next_group(vision, plans), 1)
        encode_groups.learn(vision, plans[0], 3080)                          # a model that scales them down
        self.assertEqual(encode_groups.next_group(vision, plans), 10)

    def test_eight_phone_photos_on_models_that_scale_them_down(self):
        # 12 megapixels and a size the server has not seen: 4,070 rows on Muse Glimmer, 2,352 on Mistral 5
        photos = [picture(n, (4000 + 16 * n, 3000), "JPEG") for n in range(8)]
        for arch, commands in (("museglimmer", [7, 1]), ("mistral5", [8])):
            with self.subTest(arch):
                svc = self.service(context=262_144, arch=arch)
                self.prepare(svc, self.turns(photos))
                self.assertEqual(self.enc.commands, commands)

    def test_a_picture_of_unknown_size_counts_as_a_page(self):
        self.assertEqual(encode_groups.next_group(SimpleNamespace(), [b"no picture"] * 100),
                         int(encode_groups.GROUP_S / encode_groups.encode_seconds(encode_groups.PAGE_ROWS)))


class Imports(unittest.TestCase):
    """basalt.exe checks a configuration, and basalt-bench reads one, with any Python: serve.config and what it imports, this
    module among them, need none of the server's packages. And no module may depend on which one is imported first."""

    def test_the_config_needs_no_package(self):
        for first in ("serve.config", "serve.engine.vision", "serve.engine.encode_groups"):
            code = f"import sys\nfor m in ('jinja2', 'numpy', 'PIL', 'pypdf', 'regex', 'tokenizers'): sys.modules[m] = None\nimport {first}"
            with self.subTest(first):
                r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
                self.assertEqual((r.returncode, r.stderr), (0, ""))

    def test_every_order(self):
        for first in ("serve.models", "serve.frontend", "serve.api.documents", "serve.api.pdf_scans", "serve.service", "serve.server"):
            with self.subTest(first):
                r = subprocess.run([sys.executable, "-c", f"import {first}"], cwd=ROOT, capture_output=True, text=True)
                self.assertEqual((r.returncode, r.stderr), (0, ""))

    def test_the_limit_without_a_model_is_the_dialects(self):
        self.assertEqual(encode_groups.MOST_ROWS, Dialect.picture_rows)


if __name__ == "__main__":
    unittest.main()
