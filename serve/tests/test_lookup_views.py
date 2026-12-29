"""Prompt lookup's second source: the text built from a request (serve/api/lookup_views.py) and its hand-off to the
engine as a held prompt named `aux=<handle>` on the request's lines (serve/engine/process_batch.py)."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

from serve.api import lookup_views
from serve.api.lookup_views import views_of
from serve.engine.process import ProcessEngine
from serve.prompt import PromptText
from serve.util.text import ByteTokenizer

FILE = "\n".join(f'line {i}: print("value", {i})  # a comment long enough to matter' for i in range(12))


class Views(unittest.TestCase):
    def test_a_json_tool_result_gives_the_raw_text_it_spells(self):
        result = json.dumps({"path": "a.py", "total_lines": 12, "from": 1, "text": FILE, "truncated": False},
                            separators=(",", ":"))
        self.assertNotIn(FILE, result)                         # the JSON holds it escaped
        messages = [{"role": "user", "content": "edit a.py"}, {"role": "tool", "tool_call_id": "c1", "content": result}]
        self.assertEqual(views_of(messages), FILE)

    def test_raw_text_and_short_strings_give_nothing(self):
        messages = [{"role": "user", "content": FILE}, {"role": "tool", "content": '{"ok":true,"note":"short"}'}]
        self.assertEqual(views_of(messages), "")

    def test_a_prediction_is_taken_as_given(self):
        self.assertEqual(views_of([], {"type": "content", "content": FILE}), FILE)
        self.assertEqual(views_of([], {"type": "content", "content": [{"type": "text", "text": FILE}]}), FILE)
        self.assertEqual(views_of(None, None), "")

    def test_the_three_apis_shapes(self):
        result = json.dumps({"text": FILE})
        anthropic = [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
                                                   "content": [{"type": "text", "text": result}]}]}]
        responses = [{"type": "function_call_output", "call_id": "c1", "output": result}]
        parts = [{"role": "tool", "content": [{"type": "text", "text": result}]}]
        for shape in (anthropic, responses, parts):
            self.assertEqual(views_of(shape), FILE, shape)

    def test_a_picture_is_no_text_and_text_is_not_repeated(self):
        result = json.dumps({"text": FILE})
        messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 4000}},
                                                 {"type": "text", "text": "data:" + "B" * 400}]},
                    {"role": "tool", "content": result}, {"role": "tool", "content": result}]
        self.assertEqual(views_of(messages), FILE)

    def test_the_switch(self):
        result = json.dumps({"text": FILE})
        self.assertEqual(views_of([{"role": "tool", "content": result}], {"type": "content", "content": FILE}, "off"), "")
        self.assertEqual(views_of([{"role": "tool", "content": result}], None, "json"), FILE)
        got = views_of([{"role": "tool", "content": FILE}], None, "all")      # also the JSON spelling of raw text
        self.assertEqual(got, json.dumps(FILE)[1:-1])
        self.assertIn("\\n", got)
        self.assertEqual(views_of([{"role": "tool", "content": FILE}], None, "json"), "")

    def test_the_setting_reaches_the_service(self):
        from pathlib import Path
        from serve.engine.mock import MockEngine
        from serve.flag_table import load
        from serve.frontend import ChatTemplate
        from serve.service import Service
        flag = load()["server"]["lookup-views"]["flag"]
        self.assertEqual((flag["default"], flag["choices"]), ("json", ["off", "json", "all"]))
        tok = ByteTokenizer()
        root = Path(__file__).resolve().parents[2]
        svc = Service(MockEngine(tok, "ok", max_context=4096), tok, ChatTemplate.from_file(root / "serve/chat_template.jinja"))
        self.assertEqual(svc.lookup_views, "json")           # the default a server without the flag runs with

    def test_the_cap_keeps_the_newest_texts(self):
        cap = lookup_views.MAX_CHARS
        old, mid, new = "a" * (cap // 2), "b" * (cap // 2), "c" * (cap // 2)
        messages = [{"role": "tool", "content": json.dumps({"text": t})} for t in (old, mid, new)]
        got = views_of(messages)
        self.assertEqual(got, mid + "\n\n" + new)              # the oldest gives way; the order is the conversation's
        # a prediction comes first and is kept before any of the conversation's texts
        got = views_of(messages, {"type": "content", "content": "p" * (cap // 2)})
        self.assertEqual(got, "p" * (cap // 2) + "\n\n" + new)
        # one text longer than the cap: its start
        self.assertEqual(views_of([{"role": "tool", "content": json.dumps({"text": "z" * (cap + 5000)})}]), "z" * cap)

    def test_numbered_line_listings_are_stripped(self):
        numbered = "\n".join(f"{i + 1:>6}\t{ln}" for i, ln in enumerate(FILE.splitlines()))
        # raw numbered tool output (e.g., cat -n) yields the unnumbered file in `json` mode
        self.assertEqual(views_of([{"role": "tool", "content": numbered}], None, "json"), FILE)
        # in `all` mode it also yields the JSON-escaped unnumbered file (for JSON tool-call args)
        got_all = views_of([{"role": "tool", "content": numbered}], None, "all")
        self.assertIn(FILE, got_all)
        self.assertIn(json.dumps(FILE)[1:-1], got_all)
        # an arrow behind the number, as some clients' read tools print it; the line's own indentation stays
        arrow = "\n".join(f"{i + 1:>6}\u2192{ln}" for i, ln in enumerate(FILE.splitlines()))
        self.assertEqual(views_of([{"role": "tool", "content": arrow}], None, "json"), FILE)
        # numbered lines inside a JSON tool result yield both raw and unnumbered text
        got_json = views_of([{"role": "tool", "content": json.dumps({"text": numbered})}], None, "json")
        self.assertIn(FILE, got_json)
        # non-monotonic or sparse numbers are left alone
        not_numbered = "\n".join(f"{i}: x" if i % 3 == 0 else f"plain text line {i} padding" for i in range(15))
        self.assertEqual(views_of([{"role": "tool", "content": not_numbered}], None, "json"), "")

    def test_mistral5_tools_upgrade_json_mode_to_all(self):
        from types import SimpleNamespace
        from serve.handler_chat import ChatRoutes
        r = ChatRoutes()
        r.svc = SimpleNamespace(lookup_views="json", dialect=SimpleNamespace(name="mistral5"))
        self.assertEqual(r._lookup_mode([{"name": "write_file"}]), "all")
        self.assertEqual(r._lookup_mode(None), "json")
        r.svc.lookup_views = "off"
        self.assertEqual(r._lookup_mode([{"name": "write_file"}]), "off")
        r.svc = SimpleNamespace(lookup_views="json", dialect=SimpleNamespace(name="museglimmer"))
        self.assertEqual(r._lookup_mode([{"name": "write_file"}]), "json")


class HandOff(unittest.TestCase):
    def engine(self):
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.alive = lambda: True
        e.gen = 1
        e.max_context = 4096
        self.held, self.sent, self.runs = [], [], []
        def hold(ids, emb, expected_gen=None):
            self.held.append(ids)
            return len(self.held), 7, e.gen
        e._hold_prompt = hold
        e._send = lambda text, target=None: self.sent.append(text)
        def run(ids, held, n, max_new, sampling, *rest, **kw):
            self.runs.append(dict(held))
            yield 5
        e._generate_batched = run
        return e

    def test_views_are_held_named_and_freed(self):
        e = self.engine()
        prompt = PromptText(ByteTokenizer(), "hello")
        out = [t for t in e.generate_batched(prompt, 4, {"_lookup_views": FILE}, threading.Event()) if t is not None]
        self.assertEqual(out, [5])
        self.assertEqual(len(self.held), 2)                              # the prompt, then the views
        self.assertIs(self.held[0], prompt)
        self.assertEqual(self.held[1].text, FILE)
        self.assertEqual(self.held[1].header_words(), f" plain=0:{len(FILE.encode())}")   # all of it text: no control tokens
        self.assertEqual((self.runs[0]["aux"], self.runs[0]["aux_gen"]), (2, 1))
        self.assertEqual(self.sent, ["PFREE 1", "PFREE 2"])
        self.assertEqual(e.lookup_source()[0], 7)                        # what the response's timings report

    def test_no_views_no_second_prompt(self):
        e = self.engine()
        list(e.generate_batched(PromptText(ByteTokenizer(), "hello"), 4, {"_lookup_views": ""}, threading.Event()))
        list(e.generate_batched([1, 2, 3], 4, {"_lookup_views": FILE}, threading.Event()))   # ids: no tokenizer at hand
        self.assertEqual(len(self.held), 2)
        self.assertNotIn("aux", self.runs[0])
        self.assertNotIn("aux", self.runs[1])
        self.assertEqual(e.lookup_source(), (0, 0.0))

    def test_a_later_pass_of_a_reply_keeps_the_source(self):
        # its prompt is the ids of all that was read and written; the tokenizer comes beside the texts
        e, tok = self.engine(), ByteTokenizer()
        later = {"_lookup_views": FILE, "_lookup_tokenizer": tok}
        list(e.generate_batched([1, 2, 3], 4, later, threading.Event()))
        self.assertEqual(self.held[1].text, FILE)
        self.assertEqual(self.runs[0]["aux"], 2)
        self.assertEqual(self.sent, ["PFREE 1", "PFREE 2"])
        # a request with pictures has none in any pass
        with tempfile.TemporaryDirectory(prefix="lookup-views-") as d:
            media = Path(d) / "pictures.txt"
            media.write_text("SVM1\n", encoding="utf-8")
            list(e.generate_batched([1, 2, 3], 4, later, threading.Event(), embeddings=str(media)))
        self.assertEqual(len(self.held), 3)
        self.assertNotIn("aux", self.runs[1])

    def test_a_refused_second_prompt_leaves_the_request_as_it_was(self):
        e = self.engine()
        first = e._hold_prompt
        def hold(ids, emb, expected_gen=None):
            if self.held:
                raise ValueError("the engine refused it")
            return first(ids, emb)
        e._hold_prompt = hold
        out = [t for t in e.generate_batched(PromptText(ByteTokenizer(), "hello"), 4, {"_lookup_views": FILE}, threading.Event())
               if t is not None]
        self.assertEqual(out, [5])
        self.assertNotIn("aux", self.runs[0])
        self.assertEqual(self.sent, ["PFREE 1"])
        self.assertEqual(e.prompt_permits, {})

    def test_the_second_source_takes_no_place_a_prompt_needs(self):
        # the engine keeps 64 + 4 a slot of held prompts and drops the oldest past that
        e = self.engine()
        e.prompt_permits = {object(): 1 for _ in range(63)}
        list(e.generate_batched(PromptText(ByteTokenizer(), "hello"), 4, {"_lookup_views": FILE}, threading.Event()))
        self.assertEqual(len(self.held), 1)
        self.assertNotIn("aux", self.runs[0])
        self.assertEqual(len(e.prompt_permits), 63)


if __name__ == "__main__":
    unittest.main()
