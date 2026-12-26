"""A reply's log probabilities line up with its text, for each model Emerald serves: the entries of `content` spell the answer
and those of `reasoning_content` the thinking, wherever the token limit cuts the reply. A client that finds a value's token by
its place in the answer reads the right entry. The real Service over an engine that plays a scripted reply."""
from __future__ import annotations

import contextlib
import io
import threading
import unittest

from serve.api.logprobs import REQUEST_KEY, Token
from serve.api.openai import openai_chunks, openai_collect
from serve.models.mistral5 import Mistral5
from serve.models.museglimmer import END_TEXT, EOM, EOT, FRAMING, MESSAGE, START, MuseGlimmer
from serve.models.nemotronh import NemotronH
from serve.models.qwen import Qwen
from serve.models.qwen4 import Qwen4
from serve.service import Service
from serve.util.text import ByteTokenizer

TOOLS = [{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
XML = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
CALL = '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
ATEM = ('<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n'
        '</atem:function_calls>')
THOUGHT = " to=self" + MESSAGE + "ok" + EOM + START + "assistant"
TAGS = ["<think>", "</think>", "<tool_call>", "</tool_call>", "</s>"]
# dialect, special tokens, a reply of text, a reply with text and two calls (the text as the client gets it), its call's markup
FAMILIES = {
    "museglimmer": (MuseGlimmer, [*FRAMING, END_TEXT], THOUGHT + " to=user" + MESSAGE + "Look." + EOT,
                    THOUGHT + " to=user" + MESSAGE + "Look." + EOM + START + "assistant to=get_weather" + MESSAGE + ATEM + EOT, ATEM[:ATEM.index("\n</atem:function")]),
    "mistral5": (Mistral5, ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"], "[THINK]ok[/THINK]Look.</s>",
                 "[THINK]ok[/THINK]Look." + CALL + CALL + "</s>", CALL),
    "qwen4": (Qwen4, TAGS, "ok</think>Look.<|im_end|>", "ok</think>Look.\n" + XML + "\n" + XML + "<|im_end|>", XML),
    "nemotronh": (NemotronH, TAGS, "ok</think>Look.<|im_end|>", "ok</think>Look.\n" + XML + "\n" + XML + "<|im_end|>", XML),
    "qwen35": (Qwen, TAGS, "ok\n</think>\n\nLook.<|im_end|>", "ok\n</think>\n\nLook.\n\n" + XML + "\n" + XML + "<|im_end|>", XML),
}


class Tok(ByteTokenizer):
    def __init__(self, specials):
        self.SPECIALS = [*ByteTokenizer.SPECIALS, *specials]


class Scripted:
    max_context = 100000

    def __init__(self, ids):
        self.ids = ids

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, **more):
        for t in self.ids[:max_new]:
            t = Token(t)
            t.lp = (-0.1, [])
            yield t


class Text(unittest.TestCase):
    def service(self, name, reply):
        dialect, specials, *_ = FAMILIES[name]
        tok = Tok(specials)
        ids = tok.encode(reply, parse_special=True)
        return Service(Scripted(ids), tok, None, dialect=dialect()), tok, len(ids)

    def texts(self, name, reply, tools, limit, stop=None):
        """({channel: the events' text}, {channel: the entries' text}) of the reply cut at `limit` tokens."""
        svc, tok, _ = self.service(name, reply)
        said, listed = {"content": "", "reasoning": ""}, {"content": "", "reasoning": "", "tool": ""}
        request = {"reasoning_budget_tokens": -1, REQUEST_KEY: 0, **({"stop": [stop]} if stop else {})}
        with contextlib.redirect_stdout(io.StringIO()):
            for kind, x in svc.run(tok.encode("hi"), True, tools, limit, request, threading.Event()):
                if kind == "event" and x.kind in said:
                    said[x.kind] += x.text or ""
                elif kind == "logprobs":
                    listed[x[0]] += x[1]["token"]
        return said, listed

    def test_the_entries_spell_the_text_at_every_limit(self):
        for name, (_, _, plain, calls, _) in FAMILIES.items():
            for reply, tools in ((plain, None), (calls, TOOLS)):
                # a stop string that never comes, but whose start ends the answer, holds the answer's last character
                for stop in (None, ".never"):
                    for limit in range(1, self.service(name, reply)[2] + 2):
                        with self.subTest(model=name, tools=bool(tools), stop=stop, limit=limit):
                            said, listed = self.texts(name, reply, tools, limit, stop)
                            self.assertEqual({k: listed[k] for k in said}, said)

    def test_text_behind_a_call(self):
        """The line breaks between a call and the answer's next text are in no text: they are listed with the call."""
        for name, reply in (("qwen4", XML + "\nHello."), ("qwen4", XML + "\n\n Hello."), ("nemotronh", XML + "\n<tool_call> opens one."),
                            ("nemotronh", "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>\n<tool_call> opens one."),
                            ("mistral5", CALL + "\nHello.")):
            with self.subTest(model=name, reply=reply):
                lead, end = ("[THINK]ok[/THINK]", "</s>") if name == "mistral5" else ("ok</think>", "<|im_end|>")
                said, listed = self.texts(name, lead + "Look." + reply + end, TOOLS, 500)
                self.assertEqual({k: listed[k] for k in said}, said)

    def test_the_whole_reply(self):
        for name, (_, _, plain, calls, markup) in FAMILIES.items():
            with self.subTest(model=name):
                self.assertEqual(self.texts(name, plain, None, 500)[1]["content"], "Look.")
                listed = self.texts(name, calls, TOOLS, 500)[1]
                self.assertEqual(listed["content"].strip(), "Look.")
                self.assertTrue(listed["tool"].strip().startswith(markup), listed["tool"])

    def test_a_call_the_thinking_dropped_is_listed_whole(self):
        thought = "hm\n" + XML.replace("\n</tool_call>", "") + "\nno, I ask."
        for name in ("qwen4", "nemotronh"):
            with self.subTest(model=name):
                said, listed = self.texts(name, thought + "</think>Look.<|im_end|>", TOOLS, 500)
                self.assertEqual(said, {"reasoning": thought, "content": "Look."})
                self.assertEqual({k: listed[k] for k in said}, said)

    def test_a_call_the_thinking_ends_on_is_listed_whole(self):
        for name, end, answer in (("nemotronh", "", ""), ("qwen4", "", ""), ("qwen4", "</think>", ""), ("qwen4", "\n</think>Look.", "Look.")):
            with self.subTest(model=name, end=end):
                said, listed = self.texts(name, "hm\n" + XML + end + "<|im_end|>", TOOLS, 500)
                self.assertEqual(said, {"reasoning": "hm\n", "content": answer})
                self.assertEqual({k: listed[k] for k in said}, said)
                self.assertEqual(listed["tool"].strip(), XML)
        # Cascade-3 knows the end of a text value only at the next call: the answer between the two is still its own
        said, listed = self.texts("nemotronh", "hm\n" + XML + "</think>Look." + XML + "<|im_end|>", TOOLS, 500)
        self.assertEqual(said, {"reasoning": "hm\n", "content": "Look."})
        self.assertEqual({k: listed[k] for k in said}, said)

    def test_a_json_answer_after_the_thinking(self):
        value = '{"kind": "spam"}'
        for reply in (value + EOT, THOUGHT + " to=user" + MESSAGE + value + EOT):
            svc, tok, _ = self.service("museglimmer", reply)
            request = {"reasoning_budget_tokens": -1, REQUEST_KEY: 0, "_grammar": {"kind": "json_schema", "schema": {}}}
            with contextlib.redirect_stdout(io.StringIO()):
                choice = openai_collect(openai_chunks(svc, request, tok.encode("hi"), True, None, 500, threading.Event()))["choices"][0]
            self.assertEqual(choice["message"]["content"], value)
            self.assertEqual("".join(e["token"] for e in choice["logprobs"]["content"]), value)


if __name__ == "__main__":
    unittest.main()
