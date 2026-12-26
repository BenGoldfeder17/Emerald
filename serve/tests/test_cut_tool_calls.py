"""A tool call that the token limit cuts, for each model family Emerald serves, through the three chat APIs, streamed
and not: at every possible limit the client gets no markup as answer text, no call that looks whole and is not, and is
told that the limit ended the reply. No engine, no pack: the reply is scripted, one token per byte, with the marker
that is one token in the model's tokenizer as one token here."""
from __future__ import annotations

import json
import threading
import unittest
from pathlib import Path

from serve.api.anthropic import anthropic_collect, anthropic_events
from serve.api.openai import openai_chunks, openai_collect
from serve.api.responses import Assembler, collect
from serve.frontend import ChatTemplate
from serve.models import museglimmer as muse
from serve.models.mistral5 import Mistral5
from serve.models.nemotronh import NemotronH
from serve.models.qwen4 import Qwen4
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TOOLS = [{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
ARGS = {"city": "Paris"}
ANSWER = "Looking."
TEMPLATE = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")     # read by no dialect here: built once


class Tok(ByteTokenizer):
    def __init__(self, specials):
        self.SPECIALS = ByteTokenizer.SPECIALS + list(specials)

    def token_bytes(self, tid):
        return self.decode([tid]).encode("utf-8")


class Engine:
    max_context = 200000

    def __init__(self, ids, after=()):
        self.ids, self.after = ids, list(after)         # `after`: what the model writes in the passes behind the first

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, **more):
        now = self.ids[:max_new]
        if self.after:
            self.ids = self.after.pop(0)
        yield from now


def qwen_call():
    return "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>", "\n</tool_call>"


def family(name):
    """(dialect, tokenizer, the reply up to where its call is whole, the rest of it, a second whole call's text)"""
    if name == "mistral5":
        call = '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
        tok = Tok(["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"])
        return Mistral5(), tok, "[THINK]ok[/THINK]" + ANSWER + call, "</s>", call
    if name == "museglimmer":
        start, message, eom, eot, end = muse.START, muse.MESSAGE, muse.EOM, muse.EOT, muse.END_TEXT
        invoke = ('<atem:invoke name="get_weather">\n<atem:parameter name="city">Paris</atem:parameter>\n'
                  "</atem:invoke>")
        head = (" to=user" + message + ANSWER + eom + start + "assistant to=get_weather" + message
                + "<atem:function_calls>\n" + invoke)
        return (muse.MuseGlimmer(), Tok([start, message, eom, eot, end]), head, "\n</atem:function_calls>" + eot,
                "\n" + invoke)
    body, close = qwen_call()
    tok = Tok(["<think>", "</think>", "<tool_call>", "</tool_call>", "</s>"])     # Cascade-3 also stops at </s>
    dialect = Qwen4() if name == "qwen4" else NemotronH()
    return dialect, tok, "ok</think>" + ANSWER + "\n" + body, close + "<|im_end|>", close + "\n" + body


def reply(name, api, stream, script, cap, after=()):
    """What a client of `api` gets: (answer text, [(arguments text, marked whole)], finish reason, everything)."""
    dialect, tok = family(name)[:2]
    svc = Service(Engine(tok.encode(script, parse_special=True), [tok.encode(s, parse_special=True) for s in after]), tok, TEMPLATE, dialect=dialect)
    # no thinking budget: it closes the thinking with a second engine pass, which a scripted engine cannot continue
    req, ids, cancel = {"stream": stream, "reasoning_budget_tokens": -1}, tok.encode("hi"), threading.Event()
    if api == "chat":
        chunks = openai_chunks(svc, req, ids, True, TOOLS, cap, cancel)
        if not stream:
            out = openai_collect(chunks)
            choice = out["choices"][0]
            message = choice["message"]
            return (message.get("content") or "", [(c["function"]["arguments"], True)
                    for c in message.get("tool_calls") or []], choice["finish_reason"], out)
        chunks = [c for c in chunks if c is not None]
        content, calls, finish = "", {}, None
        for c in chunks:
            choice = c["choices"][0]
            content += choice["delta"].get("content") or ""
            for t in choice["delta"].get("tool_calls") or []:
                calls[t["index"]] = calls.get(t["index"], "") + t["function"].get("arguments", "")
            finish = choice.get("finish_reason") or finish
        # a streamed call's arguments are whole when they parse
        return content, [(a, False) for _, a in sorted(calls.items())], finish, chunks
    if api == "anthropic":
        events = anthropic_events(svc, req, ids, True, TOOLS, cap, cancel)
        if not stream:
            out = anthropic_collect(events)
            content = "".join(b["text"] for b in out["content"] if b["type"] == "text")
            calls = [(json.dumps(b["input"]), True) for b in out["content"] if b["type"] == "tool_use"]
            return content, calls, out["stop_reason"], out
        events = [e for e in events if e is not None]
        content, calls, finish = "", {}, None
        for kind, e in events:
            if kind == "content_block_start" and e["content_block"]["type"] == "tool_use":
                calls[e["index"]] = ""
            elif kind == "content_block_delta":
                content += e["delta"].get("text", "")
                if e["delta"]["type"] == "input_json_delta":
                    calls[e["index"]] += e["delta"]["partial_json"]
            elif kind == "message_delta":
                finish = e["delta"]["stop_reason"]
        return content, [(a, False) for _, a in sorted(calls.items())], finish, events
    asm = Assembler(req, "m", len(ids), {}, False)

    def events():
        yield from asm.start()
        for kind, x in svc.run(ids, True, TOOLS, cap, req, cancel):
            if kind == "event":
                yield from asm.feed(x)
            elif kind == "done":
                yield from asm.finish(x)

    events = list(events())
    response = collect(events)
    content = "".join(p["text"] for o in response["output"] if o["type"] == "message" for p in o["content"])
    calls = [(o["arguments"], o["status"] == "completed") for o in response["output"] if o["type"] == "function_call"]
    finish = response["status"] + ":" + (response["incomplete_details"] or {}).get("reason", "")
    if stream:
        content = "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
    return content, calls, finish, events


CUT = {"chat": "length", "anthropic": "max_tokens", "responses": "incomplete:max_output_tokens"}


class CutToolCalls(unittest.TestCase):
    def check(self, name, script, whole, caps):
        """`whole`: the token counts at which each call of `script` is complete."""
        for api in ("chat", "anthropic", "responses"):
            for stream in (False, True):
                bad = []
                for cap in caps:
                    content, calls, finish, _ = reply(name, api, stream, script, cap)
                    done = sum(cap >= w for w in whole)
                    why = []
                    if not ANSWER.startswith(content.rstrip("\n")):
                        why.append(f"text {content!r}")
                    if finish != CUT[api]:
                        why.append(f"finish {finish!r}")
                    for i, (args, marked) in enumerate(calls):
                        try:
                            parsed = json.loads(args)
                        except ValueError:
                            parsed = None
                        if i >= done and (marked or parsed is not None):
                            why.append(f"call {i} passes for whole with {args!r}")
                        elif i < done and parsed is not None and parsed != ARGS:
                            why.append(f"call {i} has {args!r}")
                    if why:
                        bad.append((cap, why))
                with self.subTest(family=name, api=api, stream=stream):
                    self.assertEqual(bad[:4], [], f"{len(bad)} of {len(caps)} limits")

    def one(self, name):
        _, tok, head, tail, _ = family(name)
        n = len(tok.encode(head, parse_special=True))
        self.check(name, head + tail, [n], range(1, n))

    def two(self, name):
        _, tok, head, tail, second = family(name)
        first = len(tok.encode(head, parse_special=True))
        both = len(tok.encode(head + second, parse_special=True))
        self.check(name, head + second + tail, [first, both], range(first + 1, both))

    def test_mistral5(self):
        self.one("mistral5")

    def test_museglimmer(self):
        self.one("museglimmer")

    def test_qwen4(self):
        self.one("qwen4")

    def test_cascade3(self):
        self.one("nemotronh")

    def test_mistral5_second_call(self):
        self.two("mistral5")

    def test_museglimmer_second_call(self):
        self.two("museglimmer")

    def test_qwen4_second_call(self):
        self.two("qwen4")

    def test_cascade3_second_call(self):
        self.two("nemotronh")

    def test_whole_replies_still_carry_their_call(self):
        """The script itself, read to its end: the harness sees the call where there is one."""
        for name in ("mistral5", "museglimmer", "qwen4", "nemotronh"):
            _, tok, head, tail, _ = family(name)
            for api in CUT:
                for stream in (False, True):
                    with self.subTest(family=name, api=api, stream=stream):
                        content, calls, _, out = reply(name, api, stream, head + tail, 10000)
                        self.assertEqual(content.strip(), ANSWER, out)
                        self.assertEqual([json.loads(a) for a, _ in calls], [ARGS], out)


if __name__ == "__main__":
    unittest.main()
