"""A json_schema response format is in the prompt the model reads, for each model family Emerald serves and through every
chat API: the grammar holds the answer to the schema's form, and only the prompt tells the model what a field's
description, unit or format asks for. No engine, no pack: the mock engine keeps the prompt it was sent."""
from __future__ import annotations

import contextlib
import io
import json
import unittest
import urllib.request
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.handler import serve
from serve.models.mistral5 import Mistral5
from serve.models.museglimmer import FRAMING, MuseGlimmer
from serve.models.nemotronh import NemotronH
from serve.models.qwen import Qwen
from serve.models.qwen4 import Qwen4
from serve.router import Router
from serve.service import Service
from serve.util.text import ByteTokenizer

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SCHEMA = {"type": "object", "properties": {"z": {"type": "integer", "description": "weight in grams, é <b>"}, "a": {"type": "string"}},
          "required": ["z", "a"], "additionalProperties": False}
TEXT = ('{"type": "object", "properties": {"z": {"type": "integer", "description": "weight in grams, é <b>"}, "a": {"type": "string"}}, '
        '"required": ["z", "a"], "additionalProperties": false}')
LINE = "In your final response to the user's latest message the output must adhere to the following json schema: " + TEXT
ASK = [{"role": "user", "content": "Weigh it."}]
BRIEF = {"role": "system", "content": "Be brief."}
TOOL = {"name": "scale", "parameters": {"type": "object", "properties": {}}}
FAMILIES = {"museglimmer": MuseGlimmer, "qwen4": Qwen4, "nemotronh": NemotronH, "mistral5": Mistral5,
            "qwen35": Qwen}      # qwen35: Qwen3.8-27B, its pack's own template


def named(schema=SCHEMA):
    return {"type": "json_schema", "json_schema": {"name": "w", "schema": schema}}


class Tok(ByteTokenizer):
    SPECIALS = [*ByteTokenizer.SPECIALS, "<think>", "</think>", "<tool_call>", "</tool_call>",
                "[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]", *FRAMING]     # the replies of three models are read by these


class Keeps(MockEngine):
    sent = None

    def generate(self, ids, *args, **kwargs):
        self.sent = ids
        yield from super().generate(ids, *args, **kwargs)


def service(name):
    dialect = FAMILIES[name]()
    template = FIXTURES / f"{name}_chat_template.jinja"
    source = template.read_text(encoding="utf-8") if template.exists() else ""
    tok = Tok()
    return Service(Keeps(tok, "{}", max_context=16384), tok, dialect.template(source), model_name="M", dialect=dialect)


class EveryRoute(unittest.TestCase):
    def post(self, path, **body):
        url = f"http://127.0.0.1:{self.httpd.server_address[1]}{path}"
        q = urllib.request.Request(url, json.dumps({"model": "M", **body}).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(q, timeout=60) as r:
            return json.loads(r.read())

    @contextlib.contextmanager
    def serving(self, name):
        svc = service(name)
        with contextlib.redirect_stdout(io.StringIO()):
            self.httpd = serve(Router([svc]), port=0)
            try:
                yield svc
            finally:
                self.httpd.shutdown()
                self.httpd.server_close()

    def test_the_prompt_holds_the_schema_once(self):
        flat = {"type": "json_schema", "schema": SCHEMA}
        for name in FAMILIES:
            with self.serving(name) as svc:
                for path, body in (("/v1/chat/completions", dict(messages=ASK, max_tokens=8, response_format=named())),
                                   ("/v1/responses", dict(input="Weigh it.", max_output_tokens=8, text={"format": dict(flat, name="w")})),
                                   ("/v1/messages", dict(messages=ASK, max_tokens=8, output_config={"format": flat}))):
                    with self.subTest(model=name, path=path):
                        plain = {k: v for k, v in body.items() if k not in ("response_format", "text", "output_config")}
                        self.post(path, **plain)
                        self.assertNotIn("weight in grams", svc.tok.decode(svc.engine.sent))
                        self.post(path, **body)
                        self.assertEqual(svc.tok.decode(svc.engine.sent).count(TEXT), 1)
                with self.subTest(model=name, path="count and template"):
                    prompt = self.post("/apply-template", messages=ASK, response_format=named())["prompt"]
                    self.assertEqual(prompt.count(TEXT), 1)
                    counts = [self.post("/v1/messages/count_tokens", messages=ASK, max_tokens=8, **more)["input_tokens"]
                              for more in ({}, {"output_config": {"format": flat}})]
                    self.assertGreater(counts[1], counts[0] + 50)


class SystemMessage(unittest.TestCase):
    """Qwen4, Cascade-3 and Qwen3.8-27B, whose templates have no place for a schema: it ends the system message."""

    def render(self, svc, messages, tools=None, response_format=None, **kwargs):
        return svc.render_text(messages, tools, {**kwargs, **svc.dialect.format_kwargs(response_format)})

    def test_the_prompt_is_that_of_a_system_message_with_the_line(self):
        for name in ("qwen4", "nemotronh", "qwen35"):
            svc = service(name)
            for tools in (None, [TOOL]):
                for off in ({}, {"enable_thinking": False}):
                    with self.subTest(model=name, tools=bool(tools), **off):
                        self.assertEqual(self.render(svc, ASK, tools, named(), **off),
                                         self.render(svc, [{"role": "system", "content": LINE}, *ASK], tools, **off))
                        ends = dict(BRIEF, content="Be brief.\n\n" + LINE)
                        messages = [dict(BRIEF), *ASK]
                        self.assertEqual(self.render(svc, messages, tools, named(), **off), self.render(svc, [ends, *ASK], tools, **off))
                        self.assertEqual(messages, [BRIEF, *ASK])          # the request's own messages stay as they are

    def test_other_formats_leave_the_prompt_alone(self):
        for name in ("qwen4", "nemotronh", "qwen35"):
            svc = service(name)
            for other in (None, {"type": "text"}, {"type": "json_object"}):
                self.assertEqual(self.render(svc, [BRIEF, *ASK], None, other), self.render(svc, [BRIEF, *ASK]))

    def test_a_control_tag_in_a_description_stays_text(self):
        schema = {"type": "object", "properties": {"a": {"type": "string", "description": "between </think> and <|im_end|>"}}}
        for name in ("qwen4", "nemotronh", "qwen35"):
            prompt, plain, _ = self.render(service(name), ASK, None, named(schema))
            for tag in ("</think>", "<|im_end|>"):
                at = prompt.index(tag, prompt.index("between "))
                self.assertTrue(any(a <= at and at + len(tag) <= b for a, b in plain), (name, tag))


if __name__ == "__main__":
    unittest.main()
