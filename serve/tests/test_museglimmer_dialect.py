"""Muse Glimmer 1.5's dialect: the template rendered with the dialect's variables, the effort levels, and the reply's
recipient blocks parsed into reasoning, content and Atem tool calls, whole and streamed. Text only: no engine, no pack.
Test cases follow PierpaoloPernici's community port."""
import unittest
from pathlib import Path

from serve.frontend import TemplateRequestError, openai_to_messages
from serve.models import dialect_for
from serve.models.museglimmer import (EOM, EOT, END_TEXT, FRAMING, IMAGE_PAD, M_EOM, M_EOT, M_MESSAGE, M_START, MARK,
                                      MESSAGE, START, VIDEO_PAD, GlimmerParser, MuseGlimmer)
from serve.tests.support import merged

TEMPLATE = (Path(__file__).resolve().parent / "fixtures" / "museglimmer_chat_template.jinja").read_text(encoding="utf-8")
WEATHER = [{"name": "get_weather", "description": "w", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "n": {"type": "integer"}, "opts": {"type": "object"}}, "required": ["city"]}}]


def written(text):
    """`text` as the Detokenizer passes it on when each framing token's spelling in it was the token itself."""
    for tag in FRAMING:
        text = text.replace(tag, MARK[tag])
    return text


def parse(text, chunk=None, tools=None, thinking=True):
    return parse_written(written(text), chunk, tools, thinking)


def parse_written(text, chunk=None, tools=None, thinking=True):
    p = GlimmerParser(thinking, tools)
    events = []
    if chunk is None:
        events += p.feed(text)
    else:
        for i in range(0, len(text), chunk):
            events += p.feed(text[i:i + chunk])
    return events + p.finish()


class Template(unittest.TestCase):
    def render(self, messages, tools=None, **kwargs):
        d = MuseGlimmer()
        kw = d.template_kwargs({"current_date": "2026-01-02", **kwargs})
        return d.template(TEMPLATE).render(messages, tools=tools, add_generation_prompt=True, **kw)

    def test_effort_levels(self):
        msgs = [{"role": "user", "content": "hi"}]
        text = self.render(msgs)
        self.assertTrue(text.startswith("<|begin_of_text|><|start|>system<|message|>"))
        self.assertIn("<|start|>user<|message|>hi<|eot|><|start|>assistant", text)
        for level, strength in (("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)):
            self.assertIn(f"Reasoning strength: {strength}.", self.render(msgs, reasoning_effort=level), level)
        self.assertIn("Reasoning strength: 512.", text)
        self.assertIn("Reasoning strength: 8.", self.render(msgs, enable_thinking=False))
        with self.assertRaises(TemplateRequestError):
            self.render(msgs, reasoning_effort="none")

    def test_reasoning_and_tool_round(self):
        msgs = [{"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "reasoning_content": "think",
                 "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": {"city": "Paris", "n": 3}}}]},
                {"role": "tool", "content": "sunny", "tool_call_id": "c1"}]
        text = self.render(msgs, tools=WEATHER)
        self.assertIn("<|start|>assistant to=self<|message|>think<|eom|>", text)
        self.assertIn('<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n'
                      '<atem:parameter name="city">Paris</atem:parameter>\n<atem:parameter name="n">3</atem:parameter>\n'
                      '</atem:invoke>\n</atem:function_calls><|eot|>', text)
        self.assertIn('<|start|>tool get_weather<|message|><tool_output name="get_weather">\nsunny\n</tool_output><|eot|>'
                      "<|start|>assistant", text)

    def test_openai_messages_render_the_tool_round(self):
        body = {"messages": [{"role": "user", "content": "hi"},
                             {"role": "assistant", "content": "",
                              "tool_calls": [{"id": "c1", "type": "function",
                                              "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
                             {"role": "tool", "tool_call_id": "c1", "content": "sunny"}],
                "tools": [{"type": "function", "function": WEATHER[0]}]}
        msgs, tools, kwargs = openai_to_messages(body)
        text = self.render(msgs, tools=tools, **kwargs)
        self.assertIn('<atem:parameter name="city">Paris</atem:parameter>', text)
        self.assertIn('<|start|>tool get_weather<|message|><tool_output name="get_weather">\nsunny\n</tool_output>', text)

    def test_openai_unmatched_tool_result_uses_fallback_name(self):
        body = {"messages": [{"role": "user", "content": "turn on the desk lamp"},
                             {"role": "assistant", "content": "I checked the room state."},
                             {"role": "tool", "tool_call_id": "ctx-1", "content": "light.desk_lamp: off"},
                             {"role": "user", "content": "what about now?"}]}
        msgs, tools, kwargs = openai_to_messages(body)
        text = self.render(msgs, tools=tools, **kwargs)
        self.assertIn("turn on the desk lamp", text)
        self.assertIn("I checked the room state.", text)
        self.assertIn('<|start|>tool tool<|message|><tool_output name="tool">\nlight.desk_lamp: off\n</tool_output>', text)
        self.assertIn("what about now?", text)


class Controls(unittest.TestCase):
    def test_forced_opening_parses_as_a_call(self):
        d = MuseGlimmer()
        opening = d.forced_opening("get_weather")
        self.assertTrue(opening.startswith(" to=get_weather" + MESSAGE + "<atem:function_calls>"))
        events = parse(opening + '<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>' + EOT,
                       tools=WEATHER)
        self.assertEqual(merged(events)[-1], ("call", "get_weather", {"city": "Paris"}))

    def test_registry_and_vision_placeholders(self):
        d = dialect_for("museglimmer")
        self.assertIsInstance(d, MuseGlimmer)
        self.assertEqual((d.image_pad, d.video_pad), (IMAGE_PAD, VIDEO_PAD))
        self.assertEqual(d.stop_texts, (EOT, END_TEXT))


class Parse(unittest.TestCase):
    def test_reasoning_then_content(self):
        reply = " to=self" + MESSAGE + "Let me see." + EOM + START + "assistant to=user" + MESSAGE + "Four." + EOT
        for chunk in (None, 1, 2, 5, 11):
            self.assertEqual(merged(parse(reply, chunk)), [("reasoning", "Let me see."), ("content", "Four.")], chunk)

    def test_typed_tool_values_and_chunks(self):
        reply = (" to=get_weather" + MESSAGE + "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                 "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                 "<atem:parameter name=\"n\">3</atem:parameter>\n"
                 "<atem:parameter name=\"opts\">{\"a\": 1}</atem:parameter>\n"
                 "</atem:invoke>\n</atem:function_calls>" + EOT)
        for chunk in (None, 1, 3, 7, 13):
            events = parse(reply, chunk, WEATHER)
            self.assertEqual(merged(events)[-1], ("call", "get_weather", {"city": "Paris", "n": 3, "opts": {"a": 1}}), chunk)

    def test_tool_call_flushed_without_the_turn_end(self):
        reply = (" to=get_weather" + MESSAGE + "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                 "<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>")
        self.assertEqual(merged(parse(reply, tools=WEATHER))[-1], ("call", "get_weather", {"city": "Paris"}))

    def test_plain_text_and_cut_off(self):
        self.assertEqual(merged(parse("plain words")), [("content", "plain words")])
        self.assertEqual(merged(parse(" to=user" + MESSAGE + "cut off")), [("content", "cut off")])

    def test_without_tools_the_call_body_is_content(self):
        events = parse(" to=get_weather" + MESSAGE + "<atem:function_calls>" + EOT, tools=None)
        self.assertFalse([e for e in events if e.kind in ("tool_start", "tool_call")])
        self.assertEqual(merged(events), [("content", "<atem:function_calls>")])

    def test_tool_parameters_stream_incrementally_before_eom(self):
        p = GlimmerParser(True, WEATHER, stream_tools=True)
        e1 = p.feed(written(' to=get_weather' + MESSAGE + '<atem:function_calls>\n<atem:invoke name="get_weather">\n'))
        self.assertTrue(any(e.kind == "tool_start" and e.call.name == "get_weather" for e in e1))
        self.assertEqual("".join(e.text for e in e1 if e.kind == "tool_args"), "{")
        e2 = p.feed(written('<atem:parameter name="city">San '))
        self.assertIn('"city":"San ', "".join(e.text for e in e2 if e.kind == "tool_args"))
        e3 = p.feed(written('Francisco'))
        self.assertEqual("".join(e.text for e in e3 if e.kind == "tool_args"), "Francisco")
        e4 = p.feed(written('</atem:parameter>\n<atem:parameter name="n">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>' + EOM))
        self.assertTrue(any(e.kind == "tool_call" and e.call.arguments == {"city": "San Francisco", "n": 3} for e in e4))
        streamed = "".join(e.text for e in e1 + e2 + e3 + e4 if e.kind == "tool_args")
        import json
        self.assertEqual(json.loads(streamed), {"city": "San Francisco", "n": 3})

    def test_truncated_tool_call_is_not_synthetically_closed(self):
        import json
        reply = ' to=get_weather' + MESSAGE + '<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">San Fran'
        # Streamed: leaves JSON open and emits no tool_call event so clients detect truncation.
        p = GlimmerParser(True, WEATHER, stream_tools=True)
        ev = p.feed(written(reply)) + p.finish()
        self.assertFalse([e for e in ev if e.kind == "tool_call"])
        streamed = "".join(e.text for e in ev if e.kind == "tool_args")
        self.assertIn('"city":"San Fran', streamed)
        with self.assertRaises(json.JSONDecodeError):
            json.loads(streamed)
        # Non-streamed, and the model itself ended here: the raw body as content rather than nothing.
        p2 = GlimmerParser(True, WEATHER, stream_tools=False)
        ev2 = p2.feed(written(reply)) + p2.finish()
        self.assertFalse([e for e in ev2 if e.kind == "tool_call"])
        self.assertEqual(merged(ev2), [("content", '<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">San Fran')])


class CutByTheTokenCap(unittest.TestCase):
    def test_a_call_cut_in_the_middle_is_not_text(self):
        whole = ('<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Paris'
                 "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>")
        head = " to=commentary" + MESSAGE + "Looking." + EOM + START + "assistant to=get_weather" + MESSAGE
        for end in (0, 10, whole.index("Paris") + 2, whole.index("</atem:invoke>")):
            for chunk in (1, 7, len(head + whole)):
                for stream_tools in (True, False):
                    text = written(head + whole[:end])
                    p = GlimmerParser(True, WEATHER, stream_tools=stream_tools)
                    events = [e for i in range(0, len(text), chunk) for e in p.feed(text[i:i + chunk])]
                    events += p.finish(capped=True)
                    self.assertEqual("".join(e.text for e in events if e.kind == "content"), "Looking.", (end, chunk))
                    self.assertFalse([e for e in events if e.kind == "tool_call"], (end, chunk))


class JsonAnswer(unittest.TestCase):
    """Under a JSON format the content is the value alone: an update before it is shown with the thinking."""

    def test_an_update_is_not_part_of_a_json_answer(self):
        reply = (" to=self" + MESSAGE + "Add them." + EOM + START + "assistant to=commentary" + MESSAGE + "Adding." + EOM
                 + START + "assistant to=user" + MESSAGE + '{"n": 5}' + EOT)
        for grammar, want in (({"kind": "json_schema", "schema": {}}, [("reasoning", "Add them.Adding."), ("content", '{"n": 5}')]),
                              ({"kind": "tools"}, [("reasoning", "Add them."), ("content", 'Adding.{"n": 5}')]),
                              (None, [("reasoning", "Add them."), ("content", 'Adding.{"n": 5}')])):
            parser = MuseGlimmer().parser_for_prompt([], None, True, None, grammar=grammar)
            self.assertEqual(merged(parser.feed(written(reply)) + parser.finish()), want, grammar)


class ForcedCall(unittest.TestCase):
    """A forced call (tool_choice required) after the model opened a commentary message: the message ends first, so
    the call is a message of its own and the parser reads it."""

    class Tok:
        def encode(self, text, parse_special=False):
            return [text]

    def test_an_open_commentary_message_is_closed_before_the_forced_call(self):
        from serve.service_think import ServiceThink
        svc = ServiceThink.__new__(ServiceThink)
        svc.dialect, svc.tok = MuseGlimmer(), self.Tok()
        force = MuseGlimmer().forced_opening("get_weather")
        parser = GlimmerParser(True, WEATHER)
        parser.feed(written(" to=commentary" + MESSAGE + "Checking."))
        self.assertEqual(parser.state, "content")
        extra, close_n, left, stop = svc._continuation(
            ended_thinking=False, wrap=False, resumed=False, quoted=False, force=force, room_left=100, parser=parser,
            tail="", n=0, thought=0, thinking_n=0, looped=False, asked=False, reopened=False, loop_reason="", run_n=0,
            marker="")
        self.assertEqual(extra, [EOM + START + "assistant", force])
        self.assertEqual((close_n, left, stop), (1, None, None))
        events = parser.feed(written(EOM + START + "assistant" + force + "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                                     "</atem:invoke>\n</atem:function_calls>" + EOT)) + parser.finish()
        self.assertEqual(merged(events)[-1], ("call", "get_weather", {"city": "Paris"}))


class ThinkingOff(unittest.TestCase):
    """The template has no switch that turns the reasoning off, and at its lowest strength the model still writes a reasoning
    message first. So the prompt of a request with thinking off ends past it: with the header of the answer's message, or,
    where tools are offered, with an empty reasoning message after which the model names the recipient."""
    ASK = [{"role": "user", "content": "Weather in Paris?"}]
    OFF = {"enable_thinking": False}
    HEAD = EOT + START + "assistant"

    def setUp(self):
        from serve.engine.mock import MockEngine
        from serve.service import Service
        from serve.util.text import ByteTokenizer

        class Tok(ByteTokenizer):
            SPECIALS = ByteTokenizer.SPECIALS + ["<|begin_of_text|>", START, MESSAGE, EOM, EOT, END_TEXT]
        d = MuseGlimmer()
        self.svc = Service(MockEngine(Tok(), "x", max_context=32768), Tok(), d.template(TEMPLATE), dialect=d)

    def prepared(self, messages=None, tools=None, kwargs=None, max_new=64, force=None):
        ids, thinking, _ = self.svc.prepare(messages or self.ASK, tools, self.OFF if kwargs is None else kwargs, max_new, force=force)
        return self.svc.tok.decode(ids), thinking, self.svc.dialect.parser_for_prompt(ids, self.svc.tok, thinking, tools)

    def test_off_is_the_lowest_level_and_not_a_listed_tier_of_its_own(self):
        d = MuseGlimmer()
        self.assertEqual(d.template_kwargs(self.OFF).get("reasoning_effort"), "low")
        self.assertTrue(d.off_still_thinks)
        self.assertFalse(d.none_effort)   # the listed tiers keep `none`

    def test_the_prompt_opens_the_answer(self):
        for kwargs in (self.OFF, {"reasoning_effort": "minimal"}):
            text, thinking, parser = self.prepared(kwargs=kwargs)
            self.assertTrue(text.endswith("Weather in Paris?" + self.HEAD + " to=user" + MESSAGE), text[-90:])
            self.assertFalse(thinking)
            self.assertEqual(merged(parser.feed("Sunny." + M_EOT) + parser.finish()), [("content", "Sunny.")])
        self.svc.reasoning_effort = "none"                  # the server's own default turns it off as well
        self.assertTrue(self.prepared(kwargs={})[0].endswith(" to=user" + MESSAGE))

    def test_with_tools_the_model_still_names_the_recipient(self):
        text, thinking, parser = self.prepared(tools=WEATHER)
        self.assertTrue(text.endswith(self.HEAD + " to=self" + MESSAGE + EOM), text[-90:])
        self.assertTrue(thinking)                           # nothing forbids it a reasoning message: then the answer's room holds
        call = ('assistant to=get_weather' + M_MESSAGE + '<atem:function_calls>\n<atem:invoke name="get_weather">\n'
                '<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>' + M_EOT)
        self.assertEqual(merged(parser.feed(M_START + call) + parser.finish())[-1], ("call", "get_weather", {"city": "Paris"}))
        # a limit too short for any call, and for much more than the headers: the answer at once
        self.assertTrue(self.prepared(tools=WEATHER, max_new=4)[0].endswith(self.HEAD + " to=user" + MESSAGE))

    def test_thinking_on_and_a_forced_call_are_as_before(self):
        for kwargs in ({}, {"reasoning_effort": "low"}, {"enable_thinking": True}):
            text, thinking, parser = self.prepared(kwargs=kwargs)
            self.assertTrue(text.endswith("Paris?" + self.HEAD))
            self.assertTrue(thinking)
            self.assertEqual(parser.state, "header")
        force = self.svc.dialect.forced_opening("get_weather")
        text, thinking, parser = self.prepared(tools=WEATHER, force=force)
        self.assertTrue(text.endswith("Paris?" + self.HEAD + force), text[-120:])
        self.assertFalse(thinking)
        self.assertEqual(parser.state, "header")

    def test_the_next_turn_finds_the_reply_where_it_was_written(self):
        first = self.prepared()[0]
        talk = self.ASK + [{"role": "assistant", "content": "Sunny."}, {"role": "user", "content": "And Rome?"}]
        self.assertTrue(self.prepared(talk)[0].startswith(first + "Sunny." + EOT))
        # one reply header at the prompt's end, where the engine keeps the conversation for the next turn
        text = self.prepared(tools=WEATHER)[0]
        self.assertEqual(text[text.rindex(EOT):].count(START), 1)

    def test_a_begun_reply_goes_on(self):
        marker = "It ends with " + START + "assistant to=x"
        for begun in ("It is", marker):
            text, thinking, parser = self.prepared(self.ASK + [{"role": "assistant", "content": begun}], tools=WEATHER)
            self.assertTrue(text.endswith("Paris?" + self.HEAD + " to=user" + MESSAGE + begun), text[-120:])
            self.assertFalse(thinking)
            self.assertEqual(parser.state, "content")

    def test_the_count_is_the_count_of_the_prompt_read(self):
        for tools in (None, WEATHER):
            self.assertEqual(self.svc.encode_prompt(self.ASK, tools, self.OFF), list(self.svc.prepare(self.ASK, tools, self.OFF, 64)[0]))

    def test_the_parser_knows_a_prompt_the_engine_tokenizes(self):
        from serve.prompt import PromptText
        d, tok = self.svc.dialect, self.svc.tok
        head = "x" + self.HEAD
        for text, plain, state in ((head + " to=user" + MESSAGE, (), "content"), (head + " to=user" + MESSAGE + "It is", [(len(head) + 8 + len(MESSAGE), len(head) + 13 + len(MESSAGE))], "content"),
                                   (head + " to=get_weather" + MESSAGE, (), "header"), (head, (), "header")):
            self.assertEqual(d.parser_for_prompt(PromptText(tok, text, plain), tok, False, None).state, state, text)

    def test_a_json_answer_is_held_from_its_first_token(self):
        """The prompt opened the answer's message, so the grammar must not wait for its header."""
        from serve.api.grammar import REQUEST_KEY
        seen = []

        class Engine:
            max_context = 32768

            def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
                seen.append(sampling)
                yield from ()
        import threading
        self.svc.engine = Engine()
        ids, thinking, _ = self.svc.prepare(self.ASK, None, self.OFF, 64)
        spec = {"kind": "json_schema", "schema": {"type": "object"}}
        list(self.svc.run(ids, thinking, None, 64, {REQUEST_KEY: spec}, threading.Event()))
        self.assertIs(seen[0][REQUEST_KEY].get("think"), False)


class QuotedMarkers(unittest.TestCase):
    """The parser reads the framing tokens by id (the Detokenizer's marks). A message that writes a marker's characters
    as text, most often reasoning about the reply format, keeps them in its body, whole and in any chunk size."""

    CHUNKS = (None, 1, 2, 5, 11)

    def text_of(self, events):
        return {kind: "".join(e.text for e in events if e.kind == kind) for kind in ("reasoning", "content")}

    def test_quoted_markers_stay_in_the_reasoning(self):
        quoted = "format: `<|eom|><|start|>assistant` suffix"
        reply = " to=self" + M_MESSAGE + quoted + M_EOM + M_START + "assistant to=user" + M_MESSAGE + "OK" + M_EOT
        for chunk in self.CHUNKS:
            self.assertEqual(self.text_of(parse_written(reply, chunk)), {"reasoning": quoted, "content": "OK"}, chunk)

    def test_a_quoted_message_marker_stays_in_the_reasoning(self):
        quoted = "the header ends at `<|message|>`"
        reply = " to=self" + M_MESSAGE + quoted + M_EOM + M_START + "assistant to=user" + M_MESSAGE + "OK" + M_EOT
        for chunk in self.CHUNKS:
            self.assertEqual(self.text_of(parse_written(reply, chunk)), {"reasoning": quoted, "content": "OK"}, chunk)

    def test_reasoning_that_quotes_markers_before_a_call(self):
        quoted = "Key: reasoning_close = EOM + START + ROLE  i.e. `<|eom|><|start|>assistant` . That should work?"
        call = ('<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Paris'
                '</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
        reply = (" to=self" + M_MESSAGE + quoted + M_EOM + M_START + "assistant to=get_weather" + M_MESSAGE + call
                 + M_EOT)
        for chunk in self.CHUNKS:
            events = parse_written(reply, chunk, WEATHER)
            self.assertEqual(self.text_of(events), {"reasoning": quoted, "content": ""}, chunk)
            self.assertEqual(merged(events)[-1], ("call", "get_weather", {"city": "Paris"}), chunk)

    def test_quoted_markers_stay_in_the_answer_and_in_a_call(self):
        answer = "End the turn with `<|eot|>`, not `<|eom|>`."
        call = ('<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">a<|eom|>'
                '<|start|>b</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
        reply = (" to=user" + M_MESSAGE + answer + M_EOM + M_START + "assistant to=get_weather" + M_MESSAGE + call
                 + M_EOT)
        for chunk in self.CHUNKS:
            events = parse_written(reply, chunk, WEATHER)
            self.assertEqual(self.text_of(events), {"reasoning": "", "content": answer}, chunk)
            self.assertEqual(merged(events)[-1], ("call", "get_weather", {"city": "a<|eom|><|start|>b"}), chunk)


if __name__ == "__main__":
    unittest.main()
