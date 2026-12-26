"""Odd text in a chat: half of an emoji and thousands of brackets, in what a client sends and in what the model writes. Chat
programs send the whole conversation with every request, so one such message must not fail all that follow it. Through the
server's routes, for each model family Emerald serves. No engine, no pack: the reply is scripted."""
from __future__ import annotations

import contextlib
import http.client
import io
import itertools
import json
import unittest
from pathlib import Path

from serve.api.grammar import engine_key
from serve.api.lookup_views import views_of
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.handler import serve
from serve.models import museglimmer as muse
from serve.models.mistral5 import Mistral5
from serve.models.nemotronh import NemotronH
from serve.models.qwen4 import Qwen4
from serve.service import Service
from serve.util.text import ByteTokenizer

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CHAT, MESSAGES, RESPONSES = "/v1/chat/completions", "/v1/messages", "/v1/responses"
APIS = (CHAT, MESSAGES, RESPONSES)
HALF, GONE, WHOLE = "\ud83d", "\ufffd", "\U0001f600"
SCHEMA = {"type": "object", "properties": {"v": {"type": "array"}}, "required": ["v"]}
QWEN_TAGS = ["<think>", "</think>", "<tool_call>", "</tool_call>"]


class Tok(ByteTokenizer):
    """A token per byte, and one per marker of the model."""

    def __init__(self, tags):
        self.SPECIALS = ByteTokenizer.SPECIALS + list(tags)

    def token_bytes(self, tid):
        return self.SPECIALS[tid - 256].encode() if tid >= 256 else bytes([tid])


def qwen_call(value):
    return f"ok</think><tool_call>\n<function=sh>\n<parameter=v>\n{value}\n</parameter>\n</function>\n</tool_call>"


def template(name):
    return (FIXTURES / f"{name}_chat_template.jinja").read_text(encoding="utf-8")


# model -> (dialect, template, its marker tokens, an answer's script, the script of a call of `sh` with the JSON `v`)
MODELS = {
    "qwen4": (Qwen4, "", QWEN_TAGS, "ok</think>{}<|im_end|>", lambda v: qwen_call(v) + "<|im_end|>"),
    "nemotronh": (NemotronH, template("nemotronh"), [*QWEN_TAGS, "</s>"], "ok</think>{}<|im_end|>",
                  lambda v: qwen_call(v) + "<|im_end|>"),
    "mistral5": (Mistral5, "", ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"], "[THINK]ok[/THINK]{}</s>",
                 lambda v: '[THINK]ok[/THINK][TOOL_CALLS]sh[ARGS]{"v": ' + v + "}</s>"),
    "museglimmer": (muse.MuseGlimmer, template("museglimmer"), list(muse.OWN_TOKENS),
                    " to=user" + muse.MESSAGE + "{}" + muse.EOT,
                    lambda v: " to=sh" + muse.MESSAGE + muse.CALLS + '\n<atem:invoke name="sh">\n<atem:parameter name="v">'
                    + v + "</atem:parameter>\n</atem:invoke>\n" + muse.CALLS_END + muse.EOT),
}


class Server:
    """One model's server with a scripted reply; `prompt` is what the engine read last."""

    def __init__(self, test, name, script=None):
        dialect, source, tags, answer, _ = MODELS[name]
        self.tok = Tok(tags)
        self.engine = MockEngine(self.tok, "x", max_context=400000)
        self.play(script or answer.format("Hello."))
        self.svc = Service(self.engine, self.tok, dialect().template(source), model_name="m", dialect=dialect())
        quiet = contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())
        for q in quiet:                                 # the log of a request that fails is not the test's output
            q.__enter__()
            test.addCleanup(q.__exit__, None, None, None)
        httpd = serve(self.svc, port=0)
        test.addCleanup(httpd.server_close)
        test.addCleanup(httpd.shutdown)
        self.port = httpd.server_address[1]

    def play(self, script):
        self.engine.scripts = [self.tok.encode(script, parse_special=True)]
        self.engine.script = self.engine.scripts[0]

    def post(self, path, body):
        """-> (status, text); ("closed", why) for a connection that ended without an answer."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            conn.request("POST", path, body if isinstance(body, bytes) else json.dumps(body).encode(),
                         {"Content-Type": "application/json"})
            answer = conn.getresponse()
            return answer.status, answer.read().decode("utf-8")
        except http.client.HTTPException as e:
            return "closed", repr(e)
        finally:
            conn.close()

    @property
    def prompt(self):
        return self.tok.decode(self.engine.last_prompt)


def conversation(path, user="hi", result="done", arguments='{"cmd": "ls"}', system=None):
    """A chat with one earlier call. `arguments`: the call's, as the text a client keeps."""
    if path == CHAT:
        lead = [{"role": "system", "content": system}] if system else []
        return {"model": "m", "max_tokens": 5000, "messages": [
            *lead, {"role": "user", "content": user},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "sh", "arguments": arguments}}]},
            {"role": "tool", "tool_call_id": "c", "content": result}]}
    if path == MESSAGES:
        return {"model": "m", "max_tokens": 5000, **({"system": system} if system else {}), "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "c", "name": "sh", "input": json.loads(arguments)}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c", "content": result}]}]}
    return {"model": "m", **({"instructions": system} if system else {}), "input": [
        {"type": "message", "role": "user", "content": user},
        {"type": "function_call", "call_id": "c", "name": "sh", "arguments": arguments},
        {"type": "function_call_output", "call_id": "c", "output": result}]}


def nested(n, inner=""):
    return "[" * n + inner + "]" * n


def reply_of(path, stream, text):
    """-> ([each call's arguments text], finish reason) of a reply."""
    out = [json.loads(x[6:]) for x in text.split("\n") if x.startswith("data: {")] if stream else json.loads(text)
    if path == CHAT:
        if not stream:
            choice = out["choices"][0]
            return [c["function"]["arguments"] for c in choice["message"].get("tool_calls") or []], choice["finish_reason"]
        calls, finish = {}, None
        for choice in (c for e in out for c in e["choices"]):
            for c in choice["delta"].get("tool_calls") or []:
                calls[c["index"]] = calls.get(c["index"], "") + c["function"].get("arguments", "")
            finish = choice.get("finish_reason") or finish
        return list(calls.values()), finish
    if path == RESPONSES:
        response = out[-1]["response"] if stream else out
        return [i["arguments"] for i in response["output"] if i["type"] == "function_call"], response["status"]
    if not stream:
        return [json.dumps(b["input"], ensure_ascii=False) for b in out["content"] if b["type"] == "tool_use"], out["stop_reason"]
    calls, finish = {}, None
    for e in out:
        delta = e.get("delta") or {}
        if delta.get("type") == "input_json_delta":
            calls[e["index"]] = calls.get(e["index"], "") + delta["partial_json"]
        finish = delta.get("stop_reason") or finish
    return list(calls.values()), finish


FINISHED = {CHAT: "tool_calls", MESSAGES: "tool_use", RESPONSES: "completed"}


class HalfAnEmoji(unittest.TestCase):
    """json.loads takes `\\ud83d` alone, and no UTF-8 text can hold it."""

    def test_the_chat_goes_on_wherever_it_stands(self):
        for name in MODELS:
            server = Server(self, name)
            places = {"user": {"user": "cut " + HALF}, "result": {"result": "cut " + HALF}, "system": {"system": "cut " + HALF},
                      "arguments": {"arguments": '{"cmd": "cut \\ud83d"}'}}
            for path, (place, odd) in itertools.product(APIS, places.items()):
                with self.subTest(model=name, path=path, place=place):
                    status, text = server.post(path, conversation(path, **odd))
                    self.assertEqual(status, 200, text[:300])
                    self.assertIn("cut " + GONE, server.prompt)

    def test_as_raw_bytes(self):
        server = Server(self, "qwen4")
        for path in APIS:
            with self.subTest(path=path):
                body = json.dumps(conversation(path, user="cut @@")).encode().replace(b"@@", b"\xed\xa0\xbd")
                status, text = server.post(path, body)
                self.assertEqual(status, 200, text[:300])
                self.assertIn("cut " + GONE, server.prompt)

    def test_a_whole_emoji_stays(self):
        server = Server(self, "qwen4")
        for path in APIS:                               # json.dumps writes it as its two halves, one after the other
            with self.subTest(path=path):
                body = conversation(path, user="all " + WHOLE, result=WHOLE + "!", arguments=json.dumps({"cmd": WHOLE + "?"}))
                self.assertEqual(server.post(path, body)[0], 200)
                for text in ("all " + WHOLE, WHOLE + "!", WHOLE + "?"):
                    self.assertIn(text, server.prompt)
                self.assertNotIn(GONE, server.prompt)

    def test_text_behind_it_keeps_its_place(self):
        # a message's `<think>` is plain text: its offsets count characters, so the half must leave one behind
        for name in MODELS:
            server = Server(self, name)
            tag = server.tok.SPECIALS[-1]
            prompt, plain, _ = server.svc.render_text([{"role": "user", "content": HALF * 3 + " a " + tag + " b"}], None, {})
            at = prompt.index(GONE * 3 + " a " + tag) + len(" a ") + 3
            self.assertTrue(any(a <= at and at + len(tag) <= b for a, b in plain), (name, plain))
            prompt.encode()

    def test_the_other_routes_that_read_text(self):
        server = Server(self, "qwen4", "Hello.<|im_end|>")
        server.svc.gbnf_grammar = True
        ask = {"model": "m", "max_tokens": 50, "prompt": "cut " + HALF}
        for path, body in (("/v1/completions", ask), ("/v1/completions", {**ask, "echo": True, "suffix": HALF}),
                           ("/v1/completions", {**ask, "echo": True, "stream": True}),
                           ("/v1/completions/stream", b'{"model": "m", "max_tokens": 50}\n{"prompt": "cut \\ud83d"}\n'), ("/api/v1/generate", {"prompt": "cut " + HALF, "max_length": 50}),
                           ("/api/extra/generate/stream", {"prompt": "cut " + HALF, "max_length": 50}),
                           ("/api/extra/tokencount", {"prompt": "cut " + HALF}), ("/tokenize", {"content": "cut " + HALF}),
                           ("/v1/messages/count_tokens", conversation(MESSAGES, user=HALF)),
                           ("/apply-template", conversation(CHAT, user=HALF))):
            with self.subTest(path=path, body=body):
                status, text = server.post(path, body)
                self.assertEqual(status, 200, text[:300])
                self.assertNotIn('"error"', text)

    def test_a_reply_that_repeats_the_request(self):
        # /v1/responses gives back the instructions, the tools and the metadata
        server = Server(self, "qwen4")
        body = {"model": "m", "input": "hi", "instructions": "cut " + HALF, "metadata": {"note": HALF},
                "tools": [{"type": "function", "name": "sh", "description": HALF, "parameters": SCHEMA}]}
        for stream in (False, True):
            with self.subTest(stream=stream):
                status, text = server.post(RESPONSES, {**body, "stream": stream})
                self.assertEqual(status, 200, text[:300])
                if stream:
                    self.assertIn("event: response.completed", text)
                out = json.loads(text.rsplit("data: ", 1)[1])["response"] if stream else json.loads(text)
                self.assertEqual((out["instructions"], out["metadata"], out["tools"][0]["description"]),
                                 ("cut " + GONE, {"note": GONE}, GONE))

    def test_an_error_that_quotes_it(self):
        server = Server(self, "qwen4")
        status, text = server.post(CHAT, {**conversation(CHAT), "top_p": HALF})
        self.assertEqual(status, 400)
        self.assertIn("top_p", json.loads(text)["error"]["message"])

    def test_the_model_writes_it(self):
        # in a list or an object, where the value is read as JSON and written again
        for name, (_, _, _, _, call) in MODELS.items():
            server = Server(self, name, call('["cut \\ud83d", "' + WHOLE + '"]'))
            for path, stream in itertools.product(APIS, (False, True)):
                with self.subTest(model=name, path=path, stream=stream):
                    body = {**conversation(path), "stream": stream, "tools": tools(path)}
                    status, text = server.post(path, body)
                    self.assertEqual(status, 200, text[:300])
                    calls, finish = reply_of(path, stream, text)
                    self.assertEqual((len(calls), finish), (1, FINISHED[path]), text[-400:])
                    value = json.loads(calls[0])["v"]
                    self.assertIn(value[0], ("cut " + GONE, "cut " + HALF))      # HALF: sent as the escape the model wrote
                    self.assertEqual(value[1], WHOLE)

    def test_the_page_that_shows_the_requests(self):
        server = Server(self, "qwen4")
        self.assertEqual(server.post(CHAT, conversation(CHAT, user=HALF))[0], 200)
        conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=30)
        self.addCleanup(conn.close)
        for path in ("/api/monitor", "/api/monitor?id=" + server.svc.monitor.records[-1]["id"]):
            conn.request("GET", path)
            answer = conn.getresponse()
            self.assertEqual((answer.status, bool(answer.read())), (200, True), path)

    def test_a_tool_that_holds_it_leaves_a_grammar_the_engine_can_read(self):
        spec = {"kind": "tools", "tools": [{"type": "function", "function": {"name": "a", "description": "cut \ud83d\\ud83d",
                "parameters": {"properties": {"e": {"enum": [HALF, WHOLE]}}}}}], "tool_choice": "auto"}
        sent = json.loads(engine_key(spec).removeprefix(" grammar="))["tools"][0]["function"]
        self.assertEqual(sent["description"], "cut " + GONE + "\\ud83d")
        self.assertEqual(sent["parameters"]["properties"]["e"]["enum"], [GONE, WHOLE])


def tools(path):
    if path == CHAT:
        return [{"type": "function", "function": {"name": "sh", "parameters": SCHEMA}}]
    if path == MESSAGES:
        return [{"name": "sh", "input_schema": SCHEMA}]
    return [{"type": "function", "name": "sh", "parameters": SCHEMA}]


class ManyBrackets(unittest.TestCase):
    """Python reads nested JSON by recursion and gives up at about 1,000 levels, less where a template nests deeper calls."""

    DEPTHS = (100, 330, 480, 700, 960, 975, 985, 990, 995, 1000, 3000, 20000)

    def test_a_message_of_them(self):
        for name in MODELS:
            server = Server(self, name)
            self.assertEqual(server.svc.lookup_views, "json")
            for path, text in itertools.product(APIS, ["[" * 3000, "{" * 3000, *map(nested, self.DEPTHS)]):
                with self.subTest(model=name, path=path, length=len(text), closed=text.endswith("]")):
                    status, reply = server.post(path, conversation(path, user=text))
                    self.assertEqual(status, 200, reply[:300])
                    self.assertIn(text, server.prompt)

    def test_the_lookup_text_leaves_them_out(self):
        long = "a line of a file\n" * 20
        for n in (990, 3000):
            views = views_of([{"role": "user", "content": nested(n)}, {"role": "tool", "content": json.dumps({"file": long})}])
            self.assertEqual(views, long)

    def test_earlier_arguments_as_text(self):
        for name in MODELS:
            server = Server(self, name)
            for path, n in itertools.product((CHAT, RESPONSES), self.DEPTHS):
                with self.subTest(model=name, path=path, n=n):
                    status, reply = server.post(path, conversation(path, arguments='{"cmd": ' + nested(n, "7") + "}"))
                    self.assertEqual(status, 200, reply[:300])
                    self.assertIn(nested(n, "7"), server.prompt.replace("\n", "").replace(" ", ""))

    def test_earlier_arguments_as_an_object(self):
        # inside the request's own JSON, so past the depth Python reads the request cannot be read at all
        for name in MODELS:
            server = Server(self, name)
            for path, n in itertools.product((CHAT, MESSAGES, RESPONSES, "/v1/messages/count_tokens"), (100, 330, 480, 700, 960)):
                with self.subTest(model=name, path=path, n=n):
                    body = json.dumps(conversation(MESSAGES if path.startswith(MESSAGES) else path, arguments='{"cmd": "@@"}'))
                    body = body.replace('"{\\"cmd\\": \\"@@\\"}"', '{"cmd": "@@"}').replace('"@@"', nested(n, "7"))
                    status, reply = server.post(path, body.encode())
                    self.assertEqual(status, 200, reply[:300])
                    if path in APIS:
                        self.assertIn(nested(n, "7"), server.prompt.replace("\n", "").replace(" ", ""))

    def test_every_depth_gets_an_answer(self):
        # the limits lie where a call chain ends, so the depths around them are tried one by one
        server = Server(self, "museglimmer")
        for path, n in itertools.product(APIS, range(960, 1001)):
            with self.subTest(path=path, n=n):
                body = json.dumps(conversation(path, arguments='{"cmd": "@@"}'))
                body = body.replace('"{\\"cmd\\": \\"@@\\"}"', '{"cmd": "@@"}').replace('"@@"', nested(n))
                status, reply = server.post(path, body.encode())
                self.assertIn(status, (200, 400), reply[:300])
                if status == 400:
                    self.assertIn("nested too deeply", reply)

    def test_what_rendered_before_renders_the_same(self):
        # 330 and more levels were lost on two models only: Qwen4 and Mistral 5 keep the nested value there
        for name, n in (("qwen4", 330), ("qwen4", 480), ("mistral5", 700), ("mistral5", 960), ("museglimmer", 300), ("nemotronh", 300)):
            server, named = Server(self, name), []      # as text it is the value of a field named "arguments"
            for depth in (1, n):
                self.assertEqual(server.post(CHAT, conversation(CHAT, arguments='{"cmd": ' + nested(depth, "7") + "}"))[0], 200)
                named.append(server.prompt.count("arguments"))
            self.assertEqual(named[0], named[1], (name, n))

    def test_only_the_deep_call_becomes_text(self):
        for name in MODELS:
            server = Server(self, name)
            body = conversation(CHAT, arguments='{"cmd": ' + nested(990) + "}")
            earlier = conversation(CHAT, arguments='{"cmd": ["a", {"b": 2}]}')
            self.assertEqual(server.post(CHAT, earlier)[0], 200)
            alone = server.prompt
            call = alone[alone.index("sh"):alone.index("done")]
            body["messages"] = earlier["messages"] + body["messages"]
            self.assertEqual(server.post(CHAT, body)[0], 200)
            self.assertIn(call, server.prompt, name)

    def test_the_request_itself(self):
        server = Server(self, "qwen4")
        for path, n in itertools.product((*APIS, "/v1/completions", "/tokenize", "/api/v1/generate", "/v1/completions/stream"),
                                         (1500, 100000)):
            with self.subTest(path=path, n=n):
                status, reply = server.post(path, b'{"model": "m", "messages": ' + nested(n).encode() + b"}")
                self.assertEqual(status, 400, reply[:300])
                self.assertEqual(json.loads(reply)["error"]["type"], "invalid_request_error")
                self.assertIn("nested too deeply", reply)

    def test_a_tool_s_schema(self):
        server = Server(self, "museglimmer")
        for path, n in itertools.product(APIS, (330, 600, 960)):
            with self.subTest(path=path, n=n):
                body = json.dumps({**conversation(path), "tools": tools(path)}).replace('{"type": "array"}', '{"a":' * n + "1" + "}" * n)
                status, reply = server.post(path, body.encode())
                self.assertIn(status, (200, 400), reply[:300])
                if status == 400:
                    self.assertIn("nested too deeply", reply)

    def test_the_model_writes_them(self):
        for name, (_, _, _, _, call) in MODELS.items():
            server = Server(self, name)
            for n, closed in itertools.product((100, 480, 960, 990, 3000), (True, False)):
                server.play(call(nested(n) if closed else "[" * n))
                for path, stream in itertools.product(APIS, (False, True)):
                    with self.subTest(model=name, path=path, stream=stream, n=n, closed=closed):
                        body = {**conversation(path), "max_tokens": 50000, "stream": stream, "tools": tools(path)}
                        status, text = server.post(path, body)
                        self.assertEqual(status, 200, text[:300])
                        self.assertNotIn('"error": {', text)
                        self.assertIsNotNone(reply_of(path, stream, text)[1], text[-300:])
                        self.assertIn("[" * n, text)


class BigNumbers(unittest.TestCase):
    """A number no float can hold is a mistake in the request: the client hears that, whole and streamed."""

    def test_the_client_gets_a_400(self):
        server = Server(self, "qwen4")
        for path in APIS:
            body = conversation(path)
            for key, value in (("temperature", 10 ** 400), ("temperature", -10 ** 400), ("top_p", 10 ** 400), ("thinking_temperature", 10 ** 400),
                               ("thinking", {"type": "enabled", "budget_tokens": float("inf")}), ("reasoning_budget_tokens", float("inf"))):
                for stream in (False, True):
                    with self.subTest(path, key=key, stream=stream):
                        status, text = server.post(path, {**body, key: value, "stream": stream})
                        self.assertEqual(status, 400, text[:200])
                        self.assertIn("message", text)
            self.assertEqual(server.post(path, body)[0], 200)


class ForcedToolName(unittest.TestCase):
    def test_half_an_emoji_in_the_name_of_the_forced_tool(self):
        for name in MODELS:
            server = Server(self, name)
            for stream in (False, True):
                body = {**conversation(CHAT), "stream": stream, "tool_choice": {"type": "function", "function": {"name": "sh" + HALF}},
                        "tools": [{"type": "function", "function": {"name": "sh" + HALF, "parameters": SCHEMA}}]}
                for thinking in ({}, {"reasoning_effort": "none"}):
                    with self.subTest(name, stream=stream, thinking=not thinking):
                        status, text = server.post(CHAT, {**body, **thinking})
                        self.assertEqual(status, 200, text[:200])
                        self.assertNotIn("surrogates", text)


class Seed(unittest.TestCase):
    def key(self, **sampling):
        return ProcessEngine.sampling_keys({"temperature": 1.0, **sampling})

    def test_minus_one_is_no_seed(self):
        # as in llama.cpp and KoboldCpp, whose clients send it with every request
        self.assertEqual(self.key(seed=-1), self.key())
        self.assertEqual(self.key(seed=-1.0), self.key())

    def test_every_other_seed_is_one(self):
        for seed in (0, 7, -7, -2, 2 ** 64 - 1):
            self.assertIn(f" seed={seed}", self.key(seed=seed))

    def test_it_turns_off_the_seed_of_the_settings(self):
        server = Server(self, "qwen4")
        server.svc.sampling_defaults = {"temperature": 1.0, "seed": 5}
        for path, field in ((CHAT, "seed"), (RESPONSES, "seed"), (MESSAGES, "seed"), ("/api/v1/generate", "sampler_seed")):
            ask = conversation(CHAT if "generate" in path else path)
            if "generate" in path:
                ask |= {"prompt": "hi", "max_length": 50}
            for value, seeded in ((None, ["5"]), (-1, []), (7, ["7"])):
                with self.subTest(path=path, value=value):
                    status, text = server.post(path, {**ask, **({} if value is None else {field: value})})
                    self.assertEqual(status, 200, text[:300])
                    key = ProcessEngine.sampling_keys(server.engine.requests[-1][1])
                    self.assertEqual([w[len("seed="):] for w in key.split() if w.startswith("seed=")], seeded)


if __name__ == "__main__":
    unittest.main()
