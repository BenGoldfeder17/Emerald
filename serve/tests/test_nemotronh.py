"""Unit tests for the Nemotron-H (Cascade-3) chat dialect, Jinja template rendering, thinking toggle, history
preservation, and Qwen3-Coder XML tool-call parsing."""
from __future__ import annotations

import contextlib
import io
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.models import dialect_for
from serve.models.nemotronh import NemotronH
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

    def prompt(self, svc, tools, kwargs, force=None, messages=None):
        ids, thinking, _ = svc.prepare(messages or self.ASK, tools, kwargs, 64, force=force)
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
                         svc.prepare(self.ASK, self.WEATHER, {"enable_thinking": False}, 64)[0])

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
        from serve.models.museglimmer import MuseGlimmer
        from serve.models.qwen import Qwen
        from serve.models.qwen4 import Qwen4
        for dialect in (Dialect, Qwen, Qwen4, MuseGlimmer, Mistral5):
            self.assertFalse(dialect.tools_need_thinking)
            svc = make_service()
            svc.dialect = dialect()
            self.assertEqual(svc.request_kwargs(self.ASK, self.WEATHER, {"enable_thinking": False}),
                             {"enable_thinking": False})

    def test_effort_tiers_switch_only(self):
        svc = make_service()
        self.assertEqual(svc.supported_efforts(), ["none"])
        self.assertIsNone(svc.default_effort())


if __name__ == "__main__":
    unittest.main()
