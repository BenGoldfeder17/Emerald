"""The sidecar's ENC and ENCV lines: a path the encoder would split is quoted with the escapes it reads."""
import io
import json
import math
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.api import documents
from serve.engine.beat import Wait
from serve.engine.encode_groups import EncodeTurns
from serve.engine.errors import ClientGone, EngineDied, NotSent
from serve.engine.vision import EngineVision, Vision, _enc_path
from serve.models.mistral5 import ARGS, Mistral5Parser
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

    def test_sidecar_crash_raises_engine_died_and_err_raises_value_error(self):
        v = Vision.__new__(Vision)
        v.work = Turn()
        v.stopped = False
        v.proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(""), poll=lambda: 1, kill=lambda: None)
        v._cleanup_proc = lambda proc=None: setattr(v, "proc", None)
        with self.assertRaises(EngineDied):
            v._enc(Path("a.img"), Path("a.part"))
        self.assertTrue(v.stopped)

        v2 = Vision.__new__(Vision)
        v2.work = Turn()
        v2.stopped = False
        v2.proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO("ERR bad image\n"), poll=lambda: None)
        with self.assertRaises(ValueError):
            list(v2._encode_files([(Path("a.img"), Path("a.part"))]))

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


if __name__ == "__main__":
    unittest.main()
