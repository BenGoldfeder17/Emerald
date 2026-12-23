"""Unit tests for the Nemotron-H (Cascade-3) chat dialect, Jinja template rendering, thinking toggle, history
preservation, and Qwen3-Coder XML tool-call parsing."""
from __future__ import annotations

import contextlib
import io
import json
import unittest
import urllib.request
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.handler import serve
from serve.models import dialect_for
from serve.models.nemotronh import NemotronH
from serve.router import Router
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "serve/tests/fixtures/nemotronh_chat_template.jinja"

HISTORY = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "first"},
    {"role": "assistant", "content": "answer one", "reasoning_content": "THOUGHT-ONE"},
    {"role": "user", "content": "second"},
]


def make_service(reply: str = "plan</think>hello"):
    tok = ByteTokenizer()
    dialect = NemotronH()
    tpl = dialect.template(TEMPLATE.read_text(encoding="utf-8"))
    return Service(MockEngine(tok, reply, max_context=4096), tok, tpl, model_name="cascade3", dialect=dialect)


class NemotronHDialectTest(unittest.TestCase):
    def test_dialect_lookup(self):
        d = dialect_for("nemotronh")
        self.assertIsInstance(d, NemotronH)
        self.assertEqual(d.stop_texts, ("<|im_end|>", "</s>"))
        self.assertFalse(d.caps["supports_reasoning_effort"])
        self.assertTrue(d.caps["supports_tool_calls"])
        self.assertTrue(d.caps["supports_preserve_reasoning"])

    def test_thinking_switch_and_preserve_reasoning(self):
        svc = make_service()
        p_on = svc.render_prompt(HISTORY, None, {"enable_thinking": True, "preserve_reasoning": True})
        self.assertTrue(p_on.endswith("<|im_start|>assistant\n<think>"))
        self.assertIn("THOUGHT-ONE", p_on)

        p_drop = svc.render_prompt(HISTORY, None, {"enable_thinking": True, "preserve_reasoning": False})
        self.assertNotIn("THOUGHT-ONE", p_drop)
        self.assertIn("answer one", p_drop)

        p_off = svc.render_prompt(HISTORY, None, {"enable_thinking": False})
        self.assertTrue(p_off.endswith("<|im_start|>assistant\n<think></think>"))

    def test_reasoning_and_xml_tool_call_parsing(self):
        d = NemotronH()
        tools = [{
            "name": "get_weather",
            "description": "Look up weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name"}},
                "required": ["city"],
            },
        }]
        rendered = d.template(TEMPLATE.read_text(encoding="utf-8")).render(
            [{"role": "user", "content": "Weather in NYC?"}], tools=tools, add_generation_prompt=True
        )
        self.assertIn("<name>get_weather</name>", rendered)
        self.assertIn("<tool_call>", rendered)

        p = d.parser(thinking=True, tools=tools, stream_tools=False)
        events = p.feed("Let me check.</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call>")
        events += p.finish()
        reasoning = "".join(e.text for e in events if e.kind == "reasoning")
        calls = [e.call for e in events if e.kind == "tool_call" and e.call is not None]
        self.assertEqual(reasoning.strip(), "Let me check.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].arguments, {"city": "NYC"})

    def test_thinking_off_parser_treats_plain_output_as_content(self):
        d = NemotronH()
        p = d.parser(thinking=False, tools=None)
        events = p.feed("Direct answer without think tags.") + p.finish()
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "")
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), "Direct answer without think tags.")

    WEATHER = [{"name": "get_weather", "description": "Current weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
    ASK = [{"role": "user", "content": "Weather in Paris?"}]
    OFF = "<|im_start|>assistant\n<think></think>"
    ON = "<|im_start|>assistant\n<think>"

    def prompt(self, svc, tools, kwargs, force=None, messages=None, max_new=400):
        ids, thinking, _ = svc.prepare(messages or self.ASK, tools, kwargs, max_new, force=force)
        return svc.tok.decode(ids), thinking

    def test_thinking_off_differs_from_on_by_the_closing_tag_alone(self):
        tpl = make_service().template
        on, off = (tpl.render(self.ASK, tools=self.WEATHER, enable_thinking=v) for v in (True, False))
        self.assertEqual(off, on + "</think>")

    def test_a_request_with_tools_keeps_its_thinking_on_and_says_so_once(self):
        svc = make_service()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            for kwargs in ({"enable_thinking": False}, {"reasoning_effort": "minimal"}, {}):
                text, thinking = self.prompt(svc, self.WEATHER, kwargs)
                self.assertTrue(text.endswith(self.ON), text[-60:])
                self.assertTrue(thinking)
            svc.reasoning_effort = "none"                    # the server's own default is no reason to make results up
            self.assertTrue(self.prompt(svc, self.WEATHER, {})[0].endswith(self.ON))
        self.assertEqual(out.getvalue().count("thinking stays on for such requests"), 1)
        # the count of the prompt is the count of the prompt that is generated from
        self.assertEqual(svc.encode_prompt(self.ASK, self.WEATHER, {"enable_thinking": False}),
                         svc.prepare(self.ASK, self.WEATHER, {"enable_thinking": False}, 400)[0])

    def test_a_short_limit_leaves_no_room_for_a_thinking_of_its_own(self):
        """A stock thought, closed, stands in the prompt: the whole limit is the call's or the answer's."""
        from serve.models.nemotronh import OFF_THOUGHT, OWN_THOUGHT_ROOM
        svc = make_service()
        off = {"enable_thinking": False}
        for cap in (1, 40, OWN_THOUGHT_ROOM - 1):
            text, thinking = self.prompt(svc, self.WEATHER, off, max_new=cap)
            self.assertTrue(text.endswith(self.ON + OFF_THOUGHT + "</think>"), text[-60:])
            self.assertFalse(thinking)
            self.assertTrue(self.prompt(svc, None, off, max_new=cap)[0].endswith(self.OFF))         # no tools: the template's own
            self.assertTrue(self.prompt(svc, self.WEATHER, {}, max_new=cap)[0].endswith(self.ON))   # thinking on: as asked
        for cap in (OWN_THOUGHT_ROOM, None, 0):
            text, thinking = self.prompt(svc, self.WEATHER, off, max_new=cap)
            self.assertTrue(text.endswith(self.ON))
            self.assertTrue(thinking)

    def test_thinking_stays_off_without_tools_for_a_forced_call_and_for_a_begun_reply(self):
        svc = make_service()
        off = {"enable_thinking": False}
        text, thinking = self.prompt(svc, None, off)
        self.assertTrue(text.endswith(self.OFF))
        self.assertFalse(thinking)
        force = svc.dialect.forced_opening("get_weather")
        text, thinking = self.prompt(svc, self.WEATHER, off, force=force)
        self.assertTrue(text.endswith(self.OFF + svc.dialect.nothink_lead + force))
        self.assertFalse(thinking)
        text, thinking = self.prompt(svc, self.WEATHER, off, messages=self.ASK + [{"role": "assistant", "content": "It is"}])
        self.assertTrue(text.endswith(self.OFF + "It is"))
        self.assertFalse(thinking)

    def test_no_other_dialect_changes_a_request_that_turns_thinking_off(self):
        from serve.models import Dialect
        from serve.models.mistral5 import Mistral5
        from serve.models.qwen import Qwen
        from serve.models.qwen4 import Qwen4
        for dialect in (Dialect, Qwen, Qwen4, Mistral5):         # Muse ends its prompt past the thinking: test_museglimmer_dialect
            self.assertFalse(dialect.tools_need_thinking)
            svc = make_service()
            svc.dialect = dialect()
            self.assertEqual(svc.request_kwargs(self.ASK, self.WEATHER, {"enable_thinking": False}),
                             {"enable_thinking": False})

    def test_effort_tiers_switch_only(self):
        svc = make_service()
        self.assertEqual(svc.supported_efforts(), ["none"])
        self.assertIsNone(svc.default_effort())


class KeptThinkingBudget(unittest.TestCase):
    """A request with tools that turns thinking off keeps it on (Cascade-3): a budget of 0 in it is no "no limit"."""
    TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}]
    ASK = [{"role": "user", "content": "2+2?"}]

    def setUp(self):
        tok, dialect = ByteTokenizer(), NemotronH()
        reply = "I think about it. " * 400 + "</think>Four."                     # thinks past every cap below
        template = dialect.template(TEMPLATE.read_text(encoding="utf-8"))
        self.svc = Service(MockEngine(tok, reply, max_context=16384), tok, template, model_name="C", dialect=dialect)
        out = contextlib.redirect_stdout(io.StringIO())
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)
        self.httpd = serve(Router([self.svc]), port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, path, **body):
        url = f"http://127.0.0.1:{self.httpd.server_address[1]}{path}"
        q = urllib.request.Request(url, json.dumps({"model": "C", "max_tokens": 1000, "messages": self.ASK, **body}).encode(),
                                   {"Content-Type": "application/json"})
        with urllib.request.urlopen(q, timeout=60) as r:
            return json.loads(r.read())

    def thought(self, **body) -> int:
        """The characters thought before the answer, which has to be there."""
        m = self.post("/v1/chat/completions", **body)["choices"][0]["message"]
        self.assertTrue(m["content"], body)
        return len(m["reasoning_content"])

    def test_a_zero_budget_beside_no_thinking_keeps_the_answers_room(self):
        plain = self.thought(tools=self.TOOLS, enable_thinking=False)
        self.assertLess(plain, 1000)
        for fields in ({"reasoning_budget": 0}, {"enable_thinking": False, "reasoning_budget_tokens": 0},
                       {"enable_thinking": False, "thinking_budget_tokens": 0}):
            self.assertEqual(self.thought(tools=self.TOOLS, **fields), plain, fields)
        r = self.post("/v1/messages", thinking={"type": "disabled", "budget_tokens": 0},
                      tools=[{"name": "w", "input_schema": {"type": "object"}}])
        self.assertIn("text", [c["type"] for c in r["content"]])

    def test_a_thinking_cut_before_a_call_gets_no_word_about_an_answer(self):
        """The wrap-up sentence ("time to give my answer") made the model answer in place of calling."""
        for tools, sentence in ({"tools": self.TOOLS, "enable_thinking": False}, False), ({}, True), ({"tools": self.TOOLS}, True):
            m = self.post("/v1/chat/completions", **tools)["choices"][0]["message"]
            self.assertEqual("time to give my answer" in m["reasoning_content"], sentence, tools)
            self.assertTrue(m["content"], tools)

    def test_the_servers_budget_holds_and_a_requests_own_limit_too(self):
        self.svc.reasoning_budget_tokens = 100
        want = self.thought(tools=self.TOOLS, enable_thinking=False)
        self.assertLess(want, 400)
        self.assertEqual(self.thought(tools=self.TOOLS, reasoning_budget=0), want)
        self.assertLess(self.thought(tools=self.TOOLS, enable_thinking=False, reasoning_budget_tokens=50), want)

    def test_no_limit_asked_with_thinking_on_is_no_limit(self):
        for fields in ({"reasoning_budget": -1}, {"reasoning_budget_tokens": 0}):
            m = self.post("/v1/chat/completions", tools=self.TOOLS, **fields)["choices"][0]
            self.assertEqual((m["finish_reason"], len(m["message"]["reasoning_content"])), ("length", 1000), fields)


if __name__ == "__main__":
    unittest.main()
