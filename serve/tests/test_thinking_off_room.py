"""Thinking turned off on a model that thinks all the same (Muse Glimmer: no switch in its template; Cascade-3: with tools)
must never cost the reply its answer: whatever max_tokens is, the client gets answer text, and the finish reason and the
usage say what happened. The real templates and dialects behind the real handlers; the reply is scripted."""
from __future__ import annotations

import contextlib
import io
import json
import unittest
import urllib.request
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.handler import serve
from serve.models import museglimmer as muse
from serve.models.mistral5 import Mistral5
from serve.models.nemotronh import NemotronH
from serve.router import Router
from serve.service import Service
from serve.util.text import ByteTokenizer

FIXTURES = Path(__file__).resolve().parent / "fixtures"
ANSWER = "The capital is Canberra."
THOUGHT = "The user asks for a capital, so I think about it a little. " * 3
CAPS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 31, 32, 33, 40, 64, 120, 400)
CALL = "<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>"
TOOL = {"name": "lookup", "description": "looks a thing up", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}
CHAT_TOOL = {"type": "function", "function": TOOL}
ASK = [{"role": "user", "content": "What is the capital of Australia?"}]


class Tok(ByteTokenizer):
    def __init__(self, specials):
        self.SPECIALS = ByteTokenizer.SPECIALS + list(specials)


class Muse:
    """Muse's whole turn, continued from wherever the prompt leaves it; a header's " to=NAME" is one token (two in the model)."""
    tok = Tok([muse.BOS, muse.START, muse.MESSAGE, muse.EOM, muse.EOT, muse.END_TEXT, "assistant", " to=self", " to=user"])
    dialect = muse.MuseGlimmer
    fixture = "museglimmer_chat_template.jinja"
    think, open_answer = " to=self" + muse.MESSAGE, " to=user" + muse.MESSAGE
    next_message = muse.EOM + muse.START + "assistant"

    def rest(self, prompt: str, reply: str) -> str:
        turn = prompt[prompt.rindex(muse.EOT + muse.START + "assistant") + len(muse.EOT + muse.START + "assistant"):]
        script = self.think + THOUGHT + self.next_message + self.open_answer + reply + muse.EOT
        if self.open_answer in turn:
            return reply[len(turn.split(self.open_answer)[1]):] + muse.EOT
        if turn == self.think + muse.EOM:
            return muse.START + "assistant" + self.open_answer + reply + muse.EOT
        if turn.endswith(self.next_message):
            return self.open_answer + reply + muse.EOT
        return script[len(turn):]


class Cascade:
    tok = Tok(["<think>", "</think>", "<tool_call>", "</tool_call>", "</s>"])
    dialect = NemotronH
    fixture = "nemotronh_chat_template.jinja"

    def rest(self, prompt: str, reply: str) -> str:
        turn = prompt[prompt.rindex("<|im_start|>assistant\n") + len("<|im_start|>assistant\n<think>"):]
        if "</think>" in turn:
            return reply[len(turn.split("</think>")[1]):] + "<|im_end|>"
        return (THOUGHT + "</think>" + reply + "<|im_end|>")[len(turn):]


class Mistral:
    """Opens its thinking itself, whatever the prompt says."""
    tok = Tok(["<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"])
    dialect = Mistral5
    fixture = None

    def rest(self, prompt: str, reply: str) -> str:
        turn = prompt.rsplit("[/INST]", 1)[1]
        if "[/THINK]" in turn:
            return reply[len(turn.split("[/THINK]")[1]):] + "</s>"
        return ("[THINK]" + THOUGHT + "[/THINK]" + reply + "</s>")[len(turn):]


class Engine(MockEngine):
    def __init__(self, model, reply):
        super().__init__(model.tok, "x", max_context=32768)
        self.model, self.reply, self.prompts = model, reply, []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        self.prompts.append(self.tok.decode(list(ids)))
        yield from self.tok.encode(self.model.rest(self.prompts[-1], self.reply), parse_special=True)[:max_new]


class Case(unittest.TestCase):
    def start(self, model, reply=ANSWER):
        dialect = model.dialect()
        template = dialect.template((FIXTURES / model.fixture).read_text(encoding="utf-8") if model.fixture else "")
        self.engine = Engine(model, reply)
        self.svc = Service(self.engine, model.tok, template, model_name="M", dialect=dialect)
        out = contextlib.redirect_stdout(io.StringIO())
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)
        self.httpd = serve(Router([self.svc]), port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, path, **body):
        self.engine.prompts.clear()
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}",
                                     json.dumps({"model": "M", **body}).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read().decode()
        if not body.get("stream"):
            return json.loads(raw)
        return [json.loads(x[6:]) for x in raw.splitlines() if x.startswith("data: {")]

    def replies(self, cap, tools=False):
        """(api, answer text, thinking tokens, all tokens, whether the limit ended it) of each API, thinking off."""
        chat = {"messages": ASK, "max_tokens": cap, "chat_template_kwargs": {"enable_thinking": False},
                **({"tools": [CHAT_TOOL]} if tools else {})}
        b = self.post("/v1/chat/completions", **chat)
        c, u = b["choices"][0], b["usage"]
        yield ("chat", c["message"]["content"] or "", u["completion_tokens_details"]["reasoning_tokens"], u["completion_tokens"],
               c["finish_reason"] == "length")
        chunks = [x for x in self.post("/v1/chat/completions", stream=True, **chat) if x.get("choices")]
        text = "".join(x["choices"][0]["delta"].get("content") or "" for x in chunks)
        u = next(x["usage"] for x in reversed(chunks) if x.get("usage"))
        yield ("chat, streamed", text, u["completion_tokens_details"]["reasoning_tokens"], u["completion_tokens"],
               chunks[-1]["choices"][0]["finish_reason"] == "length")
        b = self.post("/v1/messages", messages=ASK, max_tokens=cap, thinking={"type": "disabled"},
                      **({"tools": [{"name": "lookup", "input_schema": TOOL["parameters"]}]} if tools else {}))
        yield ("messages", "".join(x["text"] for x in b["content"] if x["type"] == "text"), 0, b["usage"]["output_tokens"],
               b["stop_reason"] == "max_tokens")
        b = self.post("/v1/responses", input=ASK[0]["content"], max_output_tokens=cap, reasoning={"effort": "none"},
                      **({"tools": [{"type": "function", **TOOL}]} if tools else {}))
        text = "".join(p.get("text", "") for i in b["output"] if i["type"] == "message" for p in i["content"])
        yield ("responses", text, b["usage"]["output_tokens_details"]["reasoning_tokens"], b["usage"]["output_tokens"],
               b["status"] == "incomplete")

    def check_every_cap(self, tools, least=1):
        for cap in [c for c in CAPS if c >= least]:
            for api, text, thought, n, cut in self.replies(cap, tools):
                with self.subTest(cap=cap, api=api, tools=tools):
                    self.assertTrue(text, "an empty answer")
                    self.assertTrue(ANSWER.startswith(text), text)
                    self.assertLessEqual(n, cap)
                    self.assertLess(thought, n)
                    if text != ANSWER:                         # the finish reason tells the truth
                        self.assertTrue(cut)
                    if cut:                                    # also when only the end of the turn found no room
                        self.assertEqual(n, cap)
                    if cap >= 2 * len(ANSWER) + 16:            # half the limit holds the answer: it is whole
                        self.assertEqual(text, ANSWER)


class EveryLimit(Case):
    def test_muse_answers_at_every_limit(self):
        self.start(Muse())
        self.check_every_cap(tools=False)

    def test_muse_answers_at_every_limit_with_tools_offered(self):
        self.start(Muse())
        self.check_every_cap(tools=True)

    def test_cascade3_answers_at_every_limit_with_tools_offered(self):
        self.start(Cascade())
        self.check_every_cap(tools=True)

    def test_cascade3_has_room_for_a_whole_call(self):
        """The call is whole wherever the limit holds it beside the thinking's share: below 128 it has the whole limit."""
        self.start(Cascade(), CALL)
        size = len(Cascade.tok.encode(CALL, parse_special=True))
        self.assertLess(size, 110)
        for cap in (size + 1, 127, 2 * size + 1, 400):
            b = self.post("/v1/chat/completions", messages=ASK, max_tokens=cap, enable_thinking=False, tools=[CHAT_TOOL])
            c = b["choices"][0]
            self.assertEqual(c["finish_reason"], "tool_calls", cap)
            self.assertEqual(json.loads(c["message"]["tool_calls"][0]["function"]["arguments"]), {"q": "x"})
            self.assertLessEqual(b["usage"]["completion_tokens"], cap)

    def test_mistral5_answers_when_the_limit_holds_its_thinking_marks(self):
        self.start(Mistral())                                  # it opens and closes a block, two tokens, at any setting
        self.check_every_cap(tools=False, least=3)


if __name__ == "__main__":
    unittest.main()
