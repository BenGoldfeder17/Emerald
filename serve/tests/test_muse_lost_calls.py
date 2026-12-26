"""Muse Glimmer's tool messages that come to no call. A call that stops behind its header was gone from a streamed reply: its
text is given at the reply's end, if the reply holds neither an answer nor a call. An empty message to a tool that needs no
arguments is a call of it. The parser alone, then the reply through the server's chat APIs. No engine, no pack."""
import contextlib
import io
import itertools
import json
import threading
import types
import unittest
import urllib.request

from serve.api import logprobs
from serve.api.openai import openai_chunks, openai_collect
from serve.engine.mock import MockEngine
from serve.handler import serve
from serve.models.museglimmer import CALLS, CALLS_END, EOM, EOT, MESSAGE, OWN_TOKENS, START, GlimmerParser, MuseGlimmer
from serve.service import Service
from serve.tests.test_cut_tool_calls import Tok
from serve.tests.test_museglimmer_dialect import TEMPLATE, parse

SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
TOOLS = [{"name": "weather", "parameters": SCHEMA},
         {"name": "ping", "parameters": {"type": "object", "properties": {}}},
         {"name": "clock", "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}}]
CHUNKS = (None, 1, 2, 3, 7, 19)
NEXT = EOM + START + "assistant"
TO = " to=weather" + MESSAGE
HEAD = CALLS + '\n<atem:invoke name="weather">'
WHOLE = HEAD + '\n<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n' + CALLS_END
UPDATE = " to=commentary" + MESSAGE + "Looking."
ANSWER = " to=user" + MESSAGE + "It rains."
# what a message to a tool holds when the model leaves its call behind the header
BROKEN = {"header": HEAD, "header, line": HEAD + "\n", "header, words": HEAD + "\nfor Paris", "words, header": "Now: " + HEAD,
          "header, block end": HEAD + "\n" + CALLS_END, "header, block end, words": HEAD + CALLS_END + "\nthanks",
          "argument cut in its tag": HEAD + '\n<atem:parameter name="ci', "a fresh header": HEAD + '\n<atem:invoke name="ping">'}


def shown(reply, chunk=None, stream=True, capped=False, tools=TOOLS):
    """-> (the answer's text, [(name, arguments)]), the streamed pieces of each call checked against the call."""
    events = parse(reply, chunk, tools, stream_tools=stream, capped=capped)
    pieces = {e.call.id: "" for e in events if e.kind == "tool_start"}
    for e in events:
        if e.kind == "tool_args":
            pieces[e.call.id] += e.text
    calls = [e.call for e in events if e.kind == "tool_call"]
    if stream:
        assert [json.loads(p) for p in pieces.values()] == [c.arguments for c in calls], pieces
    return "".join(e.text for e in events if e.kind == "content"), [(c.name, c.arguments) for c in calls]


class BrokenCall(unittest.TestCase):
    def test_the_text_of_a_call_that_stops_behind_its_header_is_the_reply(self):
        for (name, body), end, stream, chunk in itertools.product(BROKEN.items(), ("", EOM, EOT), (True, False), CHUNKS):
            with self.subTest(broken=name, end=end, stream=stream, chunk=chunk):
                self.assertEqual(shown(TO + body + end, chunk, stream), (body, []))

    def test_an_update_before_it_is_no_answer(self):
        for (name, body), stream, chunk in itertools.product(BROKEN.items(), (True, False), (None, 1, 5)):
            with self.subTest(broken=name, stream=stream, chunk=chunk):
                self.assertEqual(shown(UPDATE + NEXT + TO + body + EOT, chunk, stream), ("Looking." + body, []))

    def test_each_of_several_is_given_once(self):
        for stream, chunk in itertools.product((True, False), CHUNKS):
            with self.subTest(stream=stream, chunk=chunk):
                self.assertEqual(shown(TO + HEAD + "one" + NEXT + TO + HEAD + "two", chunk, stream), (HEAD + "one" + HEAD + "two", []))

    def test_nothing_is_streamed_of_it_where_the_reply_goes_on(self):
        call = [("weather", {"city": "Paris"})]
        for (name, body), chunk in itertools.product(BROKEN.items(), (None, 1, 5)):
            with self.subTest(broken=name, chunk=chunk):
                broken = TO + body
                self.assertEqual(shown(broken + NEXT + ANSWER + EOT, chunk), ("It rains.", []))
                self.assertEqual(shown(ANSWER + NEXT + broken + EOT, chunk), ("It rains.", []))
                self.assertEqual(shown(broken + NEXT + TO + WHOLE + EOT, chunk), ("", call))
                self.assertEqual(shown(TO + WHOLE + NEXT + broken + EOT, chunk), ("", call))

    def test_the_token_limit_drops_the_message_it_cuts_and_no_other(self):
        for (name, body), stream in itertools.product(BROKEN.items(), (True, False)):
            with self.subTest(broken=name, stream=stream):
                self.assertEqual(shown(TO + body, None, stream, capped=True), ("", []))
                self.assertEqual(shown(TO + body + NEXT + TO + HEAD, None, stream, capped=True), (body, []))


class EmptyMessage(unittest.TestCase):
    def test_it_calls_a_tool_that_needs_no_arguments(self):
        for name, body, head, end, stream, chunk in itertools.product(
                ("ping", "clock"), ("", " \n "), (" to=", "assistant to="), ("", EOM, EOT), (True, False), (None, 1, 3)):
            with self.subTest(name=name, body=body, head=head, end=end, stream=stream, chunk=chunk):
                self.assertEqual(shown(head + name + MESSAGE + body + end, chunk, stream), ("", [(name, {})]))

    def test_two_in_one_reply(self):
        for stream in (True, False):
            self.assertEqual(shown(" to=ping" + MESSAGE + NEXT + " to=clock" + MESSAGE + EOT, 1, stream), ("", [("ping", {}), ("clock", {})]))

    def test_the_whole_call_behind_it_takes_its_place(self):
        whole = '<atem:function_calls>\n<atem:invoke name="clock">\n<atem:parameter name="tz">UTC</atem:parameter>\n</atem:invoke>\n' + CALLS_END
        empty, real, ping = " to=clock" + MESSAGE, ("clock", {"tz": "UTC"}), " to=ping" + MESSAGE
        for reply, calls in ((empty + NEXT + empty + whole, [real]), (empty + NEXT + empty, [("clock", {})]),
                             (ping + NEXT + empty + whole, [("ping", {}), real]), (empty + whole + NEXT + empty, [real, ("clock", {})]),
                             (empty + EOM, [("clock", {})]), (empty + NEXT + " to=", [("clock", {})])):
            for stream, chunk in itertools.product((True, False), CHUNKS):
                with self.subTest(reply=reply, stream=stream, chunk=chunk):
                    self.assertEqual(shown(reply, chunk, stream), ("", calls))
        for stream in (True, False):
            self.assertEqual(shown(empty + NEXT + ANSWER + EOT, 1, stream), ("It rains.", [("clock", {})]))

    def test_no_other_message_does(self):
        # a tool that needs arguments, one the request does not have, a header that does not say `to=`, and the token limit
        for reply, capped in ((TO, False), (" to=nosuch" + MESSAGE, False), ("ping" + MESSAGE, False), (" to=ping" + MESSAGE, True)):
            for stream in (True, False):
                with self.subTest(reply=reply, stream=stream):
                    self.assertEqual(shown(reply, 1, stream, capped), ("", []))

    def test_only_a_schema_that_surely_allows_it(self):
        yes = (None, {}, {"type": "object"}, {"type": ["object", "null"]}, {"required": [], "minProperties": 0},
               {"type": "object", "properties": {"tz": {"type": "string"}}, "additionalProperties": False})
        no = ({"type": "string"}, {"minProperties": 1}, {"$ref": "#/$defs/a"}, {"anyOf": [{"required": ["a"]}]}, {"allOf": [{"required": ["a"]}]},
              {"enum": [{"a": 1}]}, {"properties": {"a": {"type": "string", "required": True}}}, {"type": None}, True)
        for schemas, calls in ((yes, [("t", {})]), (no, [])):
            for schema in schemas:
                with self.subTest(schema=schema):
                    tool = {"name": "t"} if schema is None else {"name": "t", "parameters": schema}
                    self.assertEqual(shown(" to=t" + MESSAGE + EOT, tools=[tool]), ("", calls))

    def test_a_request_that_names_a_tool_gets_no_other(self):
        for forced, calls in (("clock", []), ("ping", [("ping", {})]), (None, [("ping", {})])):
            parser = GlimmerParser(True, TOOLS)
            parser.set_forced_opening(MuseGlimmer().forced_opening(forced))
            events = parser.feed(MuseGlimmer().control_mark(MESSAGE).join((" to=ping", ""))) + parser.finish()
            self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"], calls, forced)


class Served(unittest.TestCase):
    """The reply of a scripted model through the server."""
    PATHS = {"chat": "/v1/chat/completions", "messages": "/v1/messages", "responses": "/v1/responses"}

    def service(self, *replies, end=EOT):
        tok = Tok(OWN_TOKENS)
        engine = MockEngine(tok, "x", max_context=200000)
        engine.scripts = [tok.encode(r + end, parse_special=True) for r in replies]
        engine.script = engine.scripts[0]
        return Service(engine, tok, MuseGlimmer().template(TEMPLATE), dialect=MuseGlimmer()), engine

    def ask(self, api, stream, reply):
        """-> (the text, the calls) a client reads."""
        svc, _ = self.service(reply)
        body = {"model": "m", "stream": stream, "max_tokens": 2000, "messages": [{"role": "user", "content": "go"}]}
        if api == "chat":
            body["tools"] = [{"type": "function", "function": t} for t in TOOLS]
        elif api == "messages":
            body["tools"] = [{"name": t["name"], "input_schema": t["parameters"]} for t in TOOLS]
        else:
            body = {"model": "m", "stream": stream, "input": "go", "tools": [{"type": "function", **t} for t in TOOLS]}
        with contextlib.redirect_stdout(io.StringIO()):
            httpd = serve(svc, port=0)
            try:
                request = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}{self.PATHS[api]}",
                                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=20) as r:
                    raw = r.read().decode()
            finally:
                httpd.shutdown()
                httpd.server_close()
        out = [json.loads(x[6:]) for x in raw.split("\n") if x.startswith("data: {")] if stream else json.loads(raw)
        if api == "responses":
            items = (out[-1]["response"] if stream else out)["output"]
            return ("".join(p["text"] for i in items if i["type"] == "message" for p in i["content"]),
                    [(i["name"], json.loads(i["arguments"])) for i in items if i["type"] == "function_call"])
        if api == "chat":
            parts = [c["delta"] for e in out for c in e["choices"]] if stream else [out["choices"][0]["message"]]
            calls = {}
            for part in parts:
                for at, c in enumerate(part.get("tool_calls") or []):
                    got = calls.setdefault(c.get("index", at), ["", ""])
                    got[0] += c["function"].get("name") or ""
                    got[1] += c["function"]["arguments"]
            return "".join(p.get("content") or "" for p in parts), [(n, json.loads(a)) for n, a in calls.values()]
        if not stream:
            return ("".join(b.get("text", "") for b in out["content"]),
                    [(b["name"], b["input"]) for b in out["content"] if b["type"] == "tool_use"])
        deltas = [e.get("delta") or {} for e in out]
        names = [e["content_block"]["name"] for e in out if e.get("content_block", {}).get("type") == "tool_use"]
        arguments = "".join(d.get("partial_json", "") for d in deltas)
        return "".join(d.get("text", "") for d in deltas), [(n, json.loads(arguments)) for n in names]

    def test_every_api_whole_and_streamed(self):
        body = HEAD + "\n" + CALLS_END
        cases = {"a broken call": (TO + body, (body, [])), "an update and a broken call": (UPDATE + NEXT + TO + body, ("Looking." + body, [])),
                 "an empty message": (" to=ping" + MESSAGE, ("", [("ping", {})]))}
        for (name, (reply, want)), api, stream in itertools.product(cases.items(), self.PATHS, (True, False)):
            with self.subTest(reply=name, api=api, stream=stream):
                self.assertEqual(self.ask(api, stream, reply), want)

    def test_the_logprobs_of_the_text_come_with_it(self):
        for reply, stream in itertools.product((TO + HEAD, TO + HEAD + "\n" + CALLS_END), (True, False)):
            with self.subTest(reply=reply, stream=stream):
                svc, engine = self.service(reply)
                run = engine.generate
                engine.generate = lambda *a, **k: (t if t is None else logprobs.token(t, (t, -0.5, [])) for t in run(*a, **k))
                request = {"stream": stream, logprobs.REQUEST_KEY: 0}
                with contextlib.redirect_stdout(io.StringIO()):
                    choice = openai_collect(openai_chunks(svc, request, svc.tok.encode("go"), True, TOOLS, 2000, threading.Event()))["choices"][0]
                self.assertEqual(choice["message"]["content"], reply[len(TO):])
                self.assertEqual("".join(e["token"] for e in choice["logprobs"]["content"]), reply[len(TO):])

    def run_forced(self, name, *replies):
        svc, engine = self.service(*replies)
        with contextlib.redirect_stdout(io.StringIO()):
            out = list(svc.run(svc.tok.encode("go"), True, TOOLS, 2000, {}, threading.Event(), force=svc.dialect.forced_opening(name)))
        return types.SimpleNamespace(calls=[(e.call.name, e.call.arguments) for kind, e in out if kind == "event" and e.kind == "tool_call"],
                                     passes=engine.turns, finish=out[-1][1]["finish"])

    def test_a_header_the_server_closes_is_no_call(self):
        # the turn ends in the header of a message to ping: the server closes it and writes the call the request asks for
        rest = '<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n' + CALLS_END
        for name, reply in (("weather", rest), ("ping", "</atem:invoke>\n" + CALLS_END)):
            with self.subTest(name=name):
                got = self.run_forced(name, " to=ping", reply)
                self.assertEqual((got.calls, got.passes, got.finish), ([(name, {"city": "Paris"} if name == "weather" else {})], 2, "stop"))

    def test_the_call_the_server_opens_takes_the_place_of_an_empty_message(self):
        # the request asks for any call: the model ends its turn behind an empty message, and the server writes a call's header
        got = self.run_forced(None, " to=ping" + MESSAGE + EOM, " to=ping" + MESSAGE + CALLS + '\n<atem:invoke name="ping">\n</atem:invoke>\n' + CALLS_END)
        self.assertEqual((got.calls, got.passes, got.finish), ([("ping", {})], 2, "stop"))

    def test_an_empty_message_meets_a_request_that_must_call(self):
        for name in ("ping", None):
            for reply in (" to=ping" + MESSAGE, " to=self" + MESSAGE + "Hm." + NEXT + " to=ping" + MESSAGE):
                with self.subTest(name=name, reply=reply):
                    self.assertEqual(self.run_forced(name, reply).calls, [("ping", {})])


if __name__ == "__main__":
    unittest.main()
