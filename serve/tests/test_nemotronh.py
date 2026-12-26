"""Unit tests for the Nemotron-H (Cascade-3) chat dialect, Jinja template rendering, thinking toggle, history
preservation, and Qwen3-Coder XML tool-call parsing."""
from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
import urllib.request
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.handler import serve
from serve.models import dialect_for
from serve.models.nemotronh import NemotronH
from serve.router import Router
from serve.service import Service
from serve.tests.test_cut_tool_calls import Tok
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


WRITE = [{"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                                          "required": ["path", "content"]}},
         {"name": "light", "parameters": {"type": "object", "properties": {"level": {"type": "integer"}}}}]
WHOLE_CLOSE = "\n</parameter>\n</function>\n</tool_call>"


def write(content, path="a.md"):
    return (f"<tool_call>\n<function=write>\n<parameter=path>\n{path}\n</parameter>\n<parameter=content>\n{content}{WHOLE_CLOSE}")


def light(level):
    """A call whose values are no text: its end is known the moment it arrives."""
    return f"<tool_call>\n<function=light>\n<parameter=level>\n{level}{WHOLE_CLOSE}"


def tagged_service(script):
    """make_service with the model's own tokens for its tags: byte by byte `</s>` would make every `<` a stop token."""
    dialect, tok = NemotronH(), Tok(["<think>", "</think>", "<tool_call>", "</tool_call>", "</s>"])
    return Service(MockEngine(tok, script, max_context=8192), tok, dialect.template(TEMPLATE.read_text(encoding="utf-8")),
                   model_name="cascade3", dialect=dialect)


class CallsInTheThinking(unittest.TestCase):
    """A call Cascade-3 writes while it thinks is a call when the thinking ends on it. One it goes on thinking after is
    one it only considered: thinking text."""
    WIDTHS = (1, 2, 3, 7, 23, 10**6)

    def check(self, text, calls, answer="", thought=None, capped=False):
        """`calls`: (path, content) of each write and the level of each light; `thought`: the whole thinking, if given."""
        for stream in (True, False):
            for width in self.WIDTHS:
                with self.subTest(stream=stream, width=width):
                    parser = NemotronH().parser(True, WRITE, stream_tools=stream)
                    events = [e for i in range(0, len(text), width) for e in parser.feed(text[i:i + width])]
                    events += parser.finish(capped=capped)
                    done = [e.call for e in events if e.kind == "tool_call"]
                    self.assertEqual([c.arguments["level"] if c.name == "light" else (c.arguments["path"], c.arguments["content"])
                                      for c in done], calls)
                    self.assertEqual("".join(e.text for e in events if e.kind == "content").strip(), answer)
                    if thought is not None:
                        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), thought)
                    if not capped:                  # nothing is announced that does not arrive
                        self.assertEqual(sum(e.kind == "tool_start" for e in events), len(calls) if stream else 0)
                    for call in done if stream else ():
                        self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args" and e.call.id == call.id)),
                                         call.arguments)

    def test_a_call_the_thinking_drops_is_no_call(self):
        for call in (write("x = 1"), light(3)):
            thought = "ok\n" + call + "\nno, I ask first."
            self.check(thought + "</think>\n\nShall I?", [], "Shall I?", thought)
            self.check(thought, [], "", thought)
            self.check(thought, [], "", thought, capped=True)

    def test_a_call_the_thinking_ends_on_is_a_call(self):
        for text in ("ok\n" + write("x = 1"), "ok\n" + write("x = 1") + "\n", "ok\n" + write("x = 1") + "\n\n</think>\n"):
            self.check(text, [("a.md", "x = 1")], thought="ok\n")
        self.check("ok\n" + light(3) + "\n</think>\nDone.", [3], "Done.", "ok\n")
        self.check("\n" + light(3) + "\n", [3], thought="\n")       # the form the real model writes: no thinking, no end

    def test_the_token_cap_says_nothing_about_what_would_have_followed(self):
        thought = "ok\n" + write("x = 1")
        self.check(thought, [], "", thought, capped=True)
        self.check(thought[:-30], [], "", capped=True)              # cut inside the call: dropped, as after the thinking
        self.check(thought + "\n</think>", [("a.md", "x = 1")], thought="ok\n", capped=True)

    def test_calls_in_a_row(self):
        two = "ok\n" + write("x = 1") + "\n" + write("y", "b.md")
        self.check(two, [("a.md", "x = 1"), ("b.md", "y")], thought="ok\n")
        self.check(two + "\n</think>\n", [("a.md", "x = 1"), ("b.md", "y")], thought="ok\n")
        self.check("ok\n" + light(1) + light(2) + "\n</think>", [1, 2], thought="ok\n")
        self.check(two + "\nno, neither.</think>So?", [], "So?", two + "\nno, neither.")

    def test_the_real_call_after_a_dropped_one(self):
        for first in (write("x = 1"), write("```python\nx = 1"), light(3)):        # a fence the dropped file left open quotes nothing
            thought = "ok\n" + first + "\nno, b instead.\n"
            self.check(thought + write("y", "b.md"), [("b.md", "y")], thought=thought)
            self.check(thought + write("y", "b.md") + "\n</think>\n", [("b.md", "y")], thought=thought)
            self.check(thought + "</think>\n\n" + write("y", "b.md"), [("b.md", "y")], thought=thought)

    def test_a_file_that_holds_the_tags_arrives_whole(self):
        for content in ("ends with </tool_call> and text", "doc:" + WHOLE_CLOSE + "\nmore", "doc:" + WHOLE_CLOSE + "\nmore </think>\nend",
                        "doc:\n" + write("q") + "\nmore"):
            for end in ("", "\n</think>\n"):
                self.check("ok\n" + write(content) + end, [("a.md", content)], thought="ok\n")

    def test_a_call_in_a_fence_and_a_tag_named_after_a_call_are_text(self):
        thought = "ok\n```\n" + write("x = 1") + "\n```\nso."
        self.check(thought + "</think>\nShall I?", [], "Shall I?", thought)
        for call in (write("x = 1"), light(3)):
            thought = "ok\n" + call + "\n<tool_call> is how it starts, but I ask first."
            self.check(thought + "</think>\nShall I?", [], "Shall I?", thought)

    def test_a_dropped_call_is_shown_as_soon_as_it_is_known(self):
        parser = NemotronH().parser(True, WRITE)
        parser.feed("ok\n" + light(3))
        self.assertEqual(parser.state, "call")
        self.assertEqual([(e.kind, e.text) for e in parser.feed(" no")], [("reasoning", light(3)), ("reasoning", " no")])
        self.assertEqual(parser.state, "reasoning")                 # its budget and its end count again

    def test_a_call_after_the_thinking_is_streamed_while_it_is_written(self):
        parser = NemotronH().parser(True, WRITE)
        parser.feed("ok</think>\n" + write("x = 1")[:-len(WHOLE_CLOSE)])
        self.assertIn("x = 2", "".join(e.text for e in parser.feed("\nx = 2, y")))

    def run_service(self, script):
        return self.read_service(tagged_service(script))

    def read_service(self, svc, budget=-1):
        events = list(svc.run(svc.tok.encode("hi"), True, WRITE, 3000, {"reasoning_budget_tokens": budget}, threading.Event()))
        text = {k: "".join(e.text for kind, e in events if kind == "event" and e.kind == k) for k in ("reasoning", "content")}
        calls = [e.call.arguments for kind, e in events if kind == "event" and e.kind == "tool_call"]
        return svc, text, calls, next(d for kind, d in events if kind == "done")

    def test_a_turn_that_ends_after_a_dropped_call_still_gets_its_answer(self):
        """As after any other thinking that ends without an answer: the server closes it and the model answers."""
        for call in (write("x = 1"), light(3)):
            thought = "ok\n" + call + "\nno, I ask first."
            svc, text, calls, done = self.run_service([thought, "Shall I?"])
            self.assertEqual((text, calls, done["finish"]), ({"reasoning": thought, "content": "Shall I?"}, [], "stop"))
            self.assertEqual(len(svc.engine.requests), 2)

    def test_a_turn_that_ends_in_its_call_is_one_pass(self):
        svc, text, calls, done = self.run_service("ok\n" + write("x = 1"))
        self.assertEqual((text, calls, done["finish"]), ({"reasoning": "ok\n", "content": ""}, [{"path": "a.md", "content": "x = 1"}], "stop"))
        self.assertEqual(len(svc.engine.requests), 1)

    def test_a_long_call_in_the_thinking_does_not_use_the_thinkings_budget_up(self):
        """The budget ends in the call: the reply goes on in one more pass, not in one for every token, and the call arrives."""
        file = "x = 1\n" * 200 + "y"
        svc = tagged_service("")
        ids = svc.tok.encode("ok\n" + write(file), parse_special=True)
        svc.engine = MockEngine(svc.tok, [svc.tok.decode(ids), svc.tok.decode(ids[50:])], max_context=8192)
        _, text, calls, done = self.read_service(svc, budget=50)
        self.assertEqual((text, calls, done["finish"]), ({"reasoning": "ok\n", "content": ""}, [{"path": "a.md", "content": file}], "stop"))
        self.assertEqual(len(svc.engine.requests), 2)

    def test_a_dropped_call_past_the_budget_ends_the_thinking(self):
        thought = "ok\n" + light(3) + "\nno, "
        svc = tagged_service("")
        ids = svc.tok.encode(thought, parse_special=True)
        svc.engine = MockEngine(svc.tok, [svc.tok.decode(ids), svc.tok.decode(ids[50:]) + "I go on and on. " * 90, "Shall I?"], max_context=8192)
        _, text, calls, done = self.read_service(svc, budget=50)
        self.assertEqual((text["content"], calls, done["finish"]), ("Shall I?", [], "stop"))
        self.assertTrue(text["reasoning"].startswith(thought), text["reasoning"])
        self.assertLess(len(text["reasoning"]), len(thought) + 400)
        self.assertEqual(len(svc.engine.requests), 3)


class DroppedCallOverHttp(unittest.TestCase):
    """The three chat APIs, streamed and whole: no call, the question as the answer, a finish that asks for no tool."""

    def test_the_program_gets_the_question_and_no_call(self):
        svc = tagged_service("ok\n" + write("x = 1") + "\nno, I ask first.</think>Shall I?")
        with contextlib.redirect_stdout(io.StringIO()):
            httpd = serve(Router([svc]), port=0)
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)
            tool, ask = WRITE[0], [{"role": "user", "content": "go"}]
            shapes = {
                "/v1/chat/completions": ({"messages": ask, "tools": [{"type": "function", "function": tool}]}, '"finish_reason": "stop"', "tool_calls"),
                "/v1/messages": ({"messages": ask, "tools": [{"name": "write", "input_schema": tool["parameters"]}]},
                                 '"stop_reason": "end_turn"', "tool_use"),
                "/v1/responses": ({"input": "go", "tools": [{"type": "function", **tool}]}, '"status": "completed"', "function_call"),
            }
            for path, (body, finish, call) in shapes.items():
                for stream in (True, False):
                    with self.subTest(path=path, stream=stream):
                        body = {**body, "model": "cascade3", "max_tokens": 2000, "stream": stream, "reasoning_budget_tokens": -1}
                        request = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}{path}", json.dumps(body).encode(),
                                                         {"Content-Type": "application/json"})
                        with urllib.request.urlopen(request, timeout=20) as r:
                            raw = r.read().decode()
                        self.assertIn("Shall I?", raw)
                        self.assertIn(finish.replace(" ", ""), raw.replace(" ", ""))
                        self.assertNotIn(f'"{call}"', raw)


if __name__ == "__main__":
    unittest.main()
