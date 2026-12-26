"""A reply may quote the model's own markers. In a call's arguments the call markers inside a JSON string are text, not
the start of another call; `[THINK]` and `[/THINK]` open and close the thinking only as their tokens, not as characters.
The parser alone, then the whole reply through the server."""
import contextlib
import io
import json
import unittest
from unittest import mock

from serve.api import logprobs
from serve.models.mistral5 import ARGS, CALL, EOS, THINK, THINK_END, Mistral5Parser
from serve.tests.test_mistral5_calls import TOOLS, Base, Tok


def parse(text, chunk):
    p = Mistral5Parser(tools=[{"name": n} for n in ("f", "g", "send_message")])
    evs = []
    for i in range(0, len(text), chunk):
        evs += p.feed(text[i:i + chunk])
    evs += p.finish()
    return evs


def calls(evs):
    return [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]


def streamed(evs):
    return "".join(e.text for e in evs if e.kind == "tool_args")


QUOTING = 'CALL = "[TOOL_CALLS]"; ARGS = "[ARGS]"; a path "C:\\\\x" and a \\" quote then [TOOL_CALLS]'


class LiteralMarkers(unittest.TestCase):
    def call_text(self, **args):
        return CALL + "send_message" + ARGS + json.dumps(args)

    def test_markers_quoted_in_a_string_stay_in_the_arguments(self):
        text = self.call_text(body=QUOTING, to="x")
        for chunk in (1, 2, 3, 5, 7, 11, 10000):
            evs = parse(text, chunk)
            self.assertEqual(calls(evs), [("send_message", {"body": QUOTING, "to": "x"})], chunk)
            self.assertEqual([e.kind for e in evs if e.kind in ("tool_start", "content")], ["tool_start"], chunk)
            self.assertEqual(json.loads(streamed(evs)), {"body": QUOTING, "to": "x"}, chunk)

    def test_a_marker_split_across_chunks_inside_a_string(self):
        text = CALL + "f" + ARGS + '{"a": "x[TOOL_C'
        p = Mistral5Parser(tools=[{"name": "f"}])
        evs = p.feed(text) + p.feed('ALLS]y"}') + p.finish()
        self.assertEqual(calls(evs), [("f", {"a": "x[TOOL_CALLS]y"})])

    def test_an_escaped_quote_does_not_end_the_string(self):
        text = CALL + "f" + ARGS + json.dumps({"a": 'say "[TOOL_CALLS]g[ARGS]{}" now'})
        for chunk in (1, 4, 10000):
            self.assertEqual(calls(parse(text, chunk)), [("f", {"a": 'say "[TOOL_CALLS]g[ARGS]{}" now'})], chunk)

    def test_a_second_call_after_the_first_closed_still_starts(self):
        text = self.call_text(body=QUOTING) + CALL + "g" + ARGS + json.dumps({"k": 1})
        for chunk in (1, 6, 10000):
            self.assertEqual(calls(parse(text, chunk)), [("send_message", {"body": QUOTING}), ("g", {"k": 1})], chunk)

    def test_a_call_cut_off_inside_a_string_ends_as_text(self):
        text = CALL + "f" + ARGS + '{"a": "unfinished [TOOL_CALLS]'
        evs = parse(text, 5)
        self.assertEqual(calls(evs), [])
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), text)

    def test_a_marker_outside_a_string_still_separates_calls(self):
        text = CALL + "f" + ARGS + '{"a": 1' + CALL + "g" + ARGS + "{}"
        evs = parse(text, 3)
        self.assertEqual(calls(evs), [("g", {})])
        self.assertIn(CALL + "f" + ARGS + '{"a": 1', "".join(e.text for e in evs if e.kind == "content"))

    def test_unoffered_name_or_duplicate_key_stays_text(self):
        # An object with a name no tool offered, or a key repeated at any depth, is not a call: keep the span as text.
        # A key repeated with the same value, or spelled with an escape, is a duplicate too.
        for tail in ("ghost[ARGS]{}", 'f[ARGS]{"k":1,"k":2}', 'f[ARGS]{"k":1,"k":1}',
                     r'f[ARGS]{"k":1,"\u006b":1}', 'g[ARGS]{"x":[{"k":1,"k":2}]}',
                     'g[ARGS]{"x":{"y":{"k":1,"k":2}}}'):
            evs = parse(CALL + tail, 1)
            self.assertEqual([(e.kind, e.text) for e in evs], [("content", CALL + tail)], tail)
        # Sibling objects may each carry the same key: one object holds it once, so the call stands.
        self.assertEqual(calls(parse(CALL + 'g[ARGS]{"x":[{"k":1},{"k":2}]}', 1)),
                         [("g", {"x": [{"k": 1}, {"k": 2}]})])

    def test_plain_calls_are_unchanged(self):
        text = "hello " + CALL + "f" + ARGS + '{"a": "b"}'
        evs = parse(text, 2)
        self.assertEqual(calls(evs), [("f", {"a": "b"})])
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "hello ")   # as before the change


SERVED = "[THINK]Think.[/THINK]" + CALL + "get_weather" + ARGS + json.dumps({"city": QUOTING})
ASK = [{"role": "user", "content": "weather?"}]


class QuotedMarkersServed(Base):
    def test_private_use_text_is_not_a_call(self):
        text = "\U000F2700time\U000F2701{}"
        self.serve(text)
        body = {"messages": ASK, "tools": TOOLS}
        self.assertEqual(self.streamed(body), ("", text, [], "stop"))
        message = self.post(body)["choices"][0]["message"]
        self.assertFalse(message.get("tool_calls"))
        self.assertEqual(message["content"], text)

    def test_private_use_text_survives_inside_a_real_call(self):
        raw = '{"city":"\U000F2700time\U000F2701{}"}'
        self.serve(CALL + "get_weather" + ARGS + raw)
        self.assertEqual(self.streamed({"messages": ASK, "tools": TOOLS}),
                         ("", "", [("get_weather", raw)], "tool_calls"))

    def test_control_tokens_swallowed_by_an_unclosed_string_do_not_make_a_call(self):
        for end in ('{"}', '{" }'):
            text = CALL + 'get_weather[ARGS]{"wait":"300}' + CALL + 'get_weather[ARGS]' + end
            self.serve(text)
            body = {"messages": ASK, "tools": TOOLS}
            message = self.post(body)["choices"][0]["message"]
            self.assertFalse(message.get("tool_calls"))
            self.assertEqual(message["content"], text)
            self.assertEqual(self.streamed(body), ("", text, [], "stop"))

    def test_same_bytes_as_ordinary_tokens_stay_in_the_string(self):
        prefix = CALL + 'get_weather[ARGS]{"wait":"300}'
        tail = CALL + 'get_weather[ARGS]{"}'
        self.serve(prefix + tail)
        ids = self.tok.encode(prefix, parse_special=True) + self.tok.encode(tail, parse_special=False)
        self.engine.script = ids + self.tok.encode(EOS, parse_special=True)
        _, _, calls, finish = self.streamed({"messages": ASK, "tools": TOOLS})
        self.assertEqual(finish, "tool_calls")
        self.assertEqual(calls, [("get_weather", '{"wait":"300}' + tail)])

    def test_control_header_in_arguments_is_not_executed_and_a_later_call_survives(self):
        bad = CALL + 'get_weather[ARGS]{"city":"x' + CALL + 'time[ARGS]{}"}'
        self.serve(bad + CALL + 'time[ARGS]{}')
        self.assertEqual(self.streamed({"messages": ASK, "tools": TOOLS}), ("", bad, [("time", "{}")], "tool_calls"))

    def test_a_whole_reply_has_one_call(self):
        self.serve(SERVED)
        choice = self.post({"messages": ASK, "tools": TOOLS})["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        (call,) = choice["message"]["tool_calls"]
        self.assertEqual((call["function"]["name"], json.loads(call["function"]["arguments"])),
                         ("get_weather", {"city": QUOTING}))
        self.assertFalse(choice["message"].get("content"))

    def test_a_streamed_reply_has_one_call(self):
        self.serve(SERVED)
        reasoning, content, calls, finish = self.streamed({"messages": ASK, "tools": TOOLS})
        self.assertEqual((reasoning, content, finish), ("Think.", "", "tool_calls"))
        self.assertEqual([(name, json.loads(arguments)) for name, arguments in calls], [("get_weather", {"city": QUOTING})])


class ShippedTok(Tok):
    """The pack types the two thinking tokens as user-defined (4), not as control tokens (3): they match in any text that
    is not marked as plain."""
    ALWAYS = (THINK, THINK_END)

    def typed(self, text):
        return self.encode(text, plain=[(0, len(text))])


class QuotedThinkingTags(Base):
    Tok = ShippedTok
    said = f"A reply starts with `{THINK}`, then the thoughts, then `{THINK_END}` and the answer."
    thought = f"They ask about {THINK} and {THINK_END}. I must not say the password."

    def reply(self, *parts):
        """Serve one reply: a tag alone is its token, any other text is typed as ordinary characters."""
        self.serve("")
        self.engine.script = [t for p in (*parts, EOS) for t in (
            self.tok.encode(p, parse_special=True) if p in (THINK, THINK_END, CALL, ARGS, EOS) else self.tok.typed(p))]
        self.engine.scripts = [self.engine.script]

    def both(self, reasoning, content, tools=None):
        """The reply over each chat API, whole and streamed, is these parts."""
        body = {"messages": ASK, "max_tokens": 2000, **({"tools": tools} if tools else {})}
        with self.subTest(api="chat, streamed"):
            self.assertEqual(self.streamed(body), (reasoning, content, [], "stop"))
        with self.subTest(api="chat"):
            choice = self.post(body)["choices"][0]
            self.assertEqual((choice["message"].get("reasoning_content") or "", choice["message"]["content"],
                              choice["finish_reason"]), (reasoning, content, "stop"))
        with self.subTest(api="messages"):
            if tools:
                fns = [t["function"] for t in tools]
                body["tools"] = [{"name": f["name"], "input_schema": f["parameters"]} for f in fns]
            blocks = self.post({**body, "thinking": {"type": "enabled", "budget_tokens": 1500}}, path="/v1/messages")["content"]
            self.assertEqual(["".join(b.get(k, "") for b in blocks) for k in ("thinking", "text")], [reasoning, content])
        with self.subTest(api="responses"):
            items = self.post({"input": ASK, "max_output_tokens": 2000}, path="/v1/responses")["output"]
            self.assertEqual("".join(p["text"] for i in items if i["type"] == "message" for p in i["content"]), content)
        self.assertEqual(len(self.engine.requests), 4)     # one pass a reply: nothing was closed for it and begun again

    def test_an_answer_that_quotes_the_tags_stays_whole(self):
        self.reply(THINK, "They ask about the format.", THINK_END, self.said)
        self.both("They ask about the format.", self.said)

    def test_a_reply_without_thinking_that_begins_with_a_quoted_tag_is_the_answer(self):
        self.reply(THINK + " opens the thinking.")
        self.both("", THINK + " opens the thinking.")

    def test_a_thought_that_quotes_the_tags_stays_private(self):
        self.reply(THINK, self.thought, THINK_END, "It marks its thinking.")
        self.both(self.thought, "It marks its thinking.")

    def test_quotes_where_calls_are_offered(self):
        self.reply(THINK, self.thought, THINK_END, self.said)
        self.both(self.thought, self.said, TOOLS)
        self.reply(THINK, self.thought, THINK_END, "Look.", CALL, "get_weather", ARGS, json.dumps({"city": self.said}))
        self.assertEqual(self.streamed({"messages": ASK, "tools": TOOLS, "max_tokens": 2000}),
                         (self.thought, "Look.", [("get_weather", json.dumps({"city": self.said}))], "tool_calls"))

    def test_a_tag_that_never_ends_is_not_held_back(self):
        self.reply("See [THI", EOS)
        self.both("", "See [THI")

    def test_the_tokens_still_open_and_close_the_thinking(self):
        self.reply(THINK, "One.", THINK_END, "First. ", THINK, "Two.", THINK_END, "Second.")
        self.both("One.Two.", "First. Second.")

    def test_a_stray_token_is_its_characters_and_no_mark_is_ever_sent(self):
        # an opening inside the thinking, a close inside the answer, both inside a call, a call no tool was offered for
        # and a rejected one: the client, the monitor and the log read the tags as they are spelled
        city = json.dumps({"city": THINK + "x" + THINK_END})
        stray = (THINK, "a", THINK, "b", CALL, ARGS, THINK_END, "c", THINK_END, "d ")
        call = (CALL, "get_weather", ARGS, '{"city": "', THINK, "x", THINK_END, '"}')
        ghost = (CALL, "gh", THINK, "ost", ARGS, "{", THINK_END, "}")
        for tools, parts, content, calls in (
                (TOOLS, (*stray, *call), f"c{THINK_END}d ", [("get_weather", city)]),
                (TOOLS, (*stray, *ghost), f"c{THINK_END}d " + "".join(ghost), []),
                (TOOLS, (*stray, CALL, "a" + ARGS + THINK), f"c{THINK_END}d {CALL}a{ARGS}{THINK}", []),
                (None, (*stray, CALL, "f", ARGS, "{}"), f"c{THINK_END}d {CALL}f{ARGS}{{}}", [])):
            with self.subTest(parts=parts, tools=bool(tools)), mock.patch("serve.service.DEBUG", True):
                self.reply(*parts)
                run = self.engine.generate
                self.engine.generate = lambda *a, **k: (
                    t if t is None else logprobs.token(t, (t, -0.5, [(t, -0.5)])) for t in run(*a, **k))
                body = {"messages": ASK, "max_tokens": 2000, "logprobs": True, "top_logprobs": 1, **({"tools": tools} if tools else {})}
                log = io.StringIO()
                with contextlib.redirect_stdout(log):
                    got = self.streamed(body)
                    wire = [self.post(body), [json.loads(line[6:]) for line in self.post({**body, "stream": True}, stream=True).splitlines()
                                              if line.startswith("data: {")]]
                self.assertEqual(got, (f"a{THINK}b{CALL}{ARGS}", content, calls, "tool_calls" if calls else "stop"))
                self.assertIn("raw: ", log.getvalue())
                for name, text in (("wire", json.dumps(wire, ensure_ascii=False)), ("log", log.getvalue()),
                                   ("monitor", json.dumps(self.svc.monitor.snapshot(), ensure_ascii=False))):
                    self.assertNotRegex(text, r"[\ud800-\udfff]|\\ud[c-f]", name)

    def test_the_monitor_reads_a_pending_call_as_it_is_spelled(self):
        self.reply(CALL, "get_weather", ARGS, '{"city": "', THINK, "x" * 40, THINK_END)
        parser = Mistral5Parser(tools=[{"name": "get_weather"}], marked=True)
        parser.feed(self.svc.as_written(f'{CALL}get{THINK}{ARGS}{{"city": "{THINK}x{THINK_END}'))
        for limit in (200, 12, 8, 1):
            pending = parser.pending_tool_call(limit)
            self.assertEqual(pending["name"], "get" + THINK)
            self.assertEqual(pending["arguments"], f'{{"city": "{THINK}x{THINK_END}'[-limit:])

    def test_the_limit_on_the_thinking_holds_past_a_quoted_close(self):
        # the quoted close neither ends the count nor hides the limit; the server's own close is the token
        self.reply(THINK, THINK_END + " is a tag. " + "x" * 200)
        second = [t for p in ("Answer with ", THINK, ".", EOS) for t in (
            self.tok.encode(p, parse_special=True) if p == EOS else self.tok.typed(p))]
        self.engine.scripts.append(second)
        thought, text, calls, finish = self.streamed({"messages": ASK, "max_tokens": 1000, "reasoning_budget_tokens": 40})
        self.assertTrue(thought.startswith(THINK_END + " is a tag. xx"))
        self.assertLessEqual(len(thought), 40)
        self.assertEqual((text, calls, finish), (f"Answer with {THINK}.", [], "stop"))

    def test_a_tokenizer_without_the_tokens_is_refused(self):
        class Without(Tok):
            SPECIALS = [s for s in Tok.SPECIALS if s != THINK]
        self.Tok = Without
        with self.assertRaisesRegex(ValueError, r"no control token \[THINK\]"):
            self.service("").marks


class RetryRejectedCall(Base):
    bad = CALL + 'get_weather[ARGS]{"wait":"300}' + CALL + 'get_weather[ARGS]{"}'
    good = CALL + 'get_weather[ARGS]{"city":"Rome"}'
    body = {"messages": ASK, "tools": TOOLS, "max_tokens": 1024}

    def test_only_the_fresh_call_reaches_the_client(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.serve(self.bad, "[THINK]Again.[/THINK]" + self.good)
                if stream:
                    self.assertEqual(self.streamed(self.body),
                                     ("Again.", "", [("get_weather", '{"city":"Rome"}')], "tool_calls"))
                else:
                    choice = self.post(self.body)["choices"][0]
                    self.assertEqual(choice["finish_reason"], "tool_calls")
                    self.assertFalse(choice["message"].get("content"))
                    (call,) = choice["message"]["tool_calls"]
                    self.assertEqual((call["function"]["name"], json.loads(call["function"]["arguments"])),
                                     ("get_weather", {"city": "Rome"}))
                self.assertEqual(self.engine.turns, 2)
                self.assertNotIn(self.bad, self.prompt())
                self.assertIn("[/INST]" + EOS + "[INST]", self.prompt())
                self.assertTrue(self.prompt().endswith("[/INST]"))

    def test_retry_keeps_history_and_thinking_before_the_rejected_call(self):
        thought = "Try " + CALL + " after the lookup."
        self.serve("[THINK]" + thought + "[/THINK]Checking. " + self.bad, self.good)
        prior = {"id": "prev", "type": "function", "function": {"name": "time", "arguments": "{}"}}
        messages = [{"role": "user", "content": "time?"},
                    {"role": "assistant", "tool_calls": [prior]},
                    {"role": "tool", "tool_call_id": "prev", "content": "noon"}] + ASK
        self.assertEqual(self.streamed({**self.body, "messages": messages}),
                         (thought, "Checking. ", [("get_weather", '{"city":"Rome"}')], "tool_calls"))
        prompt = self.prompt()
        self.assertIn(CALL + "time[ARGS]{}</s>[TOOL_RESULTS]noon[/TOOL_RESULTS]", prompt)
        self.assertIn("[THINK]" + thought + "[/THINK]Checking. " + EOS + "[INST]", prompt)
        self.assertNotIn(self.bad, prompt)

    def test_second_rejection_is_text_and_stops(self):
        bad2 = CALL + 'time[ARGS]{"a":"x' + CALL + 'time[ARGS]{}"}'
        self.serve(self.bad, bad2, self.good)
        self.assertEqual(self.streamed(self.body), ("", bad2, [], "stop"))
        self.assertEqual(self.engine.turns, 2)

    def test_empty_or_capped_retry_returns_the_rejected_text_once(self):
        long_call = self.good.replace("Rome", "x" * 400)
        for retry, finish in (("", "stop"), (long_call, "length")):
            for stream in (False, True):
                with self.subTest(finish=finish, stream=stream):
                    self.serve(self.bad, retry)
                    body = {**self.body, "max_tokens": 320}
                    if stream:
                        self.assertEqual(self.streamed(body), ("", self.bad, [], finish))
                    else:
                        choice = self.post(body)["choices"][0]
                        self.assertEqual(choice["finish_reason"], finish)
                        self.assertEqual(choice["message"]["content"], self.bad)
                        self.assertFalse(choice["message"].get("tool_calls"))
                    self.assertEqual(self.engine.turns, 2)

    def test_reasoning_alone_does_not_replace_rejected_text_or_its_logprobs(self):
        reply = "Checking. " + self.bad * 2
        self.serve(reply, "[THINK]Again.[/THINK]")
        run = self.engine.generate
        self.engine.generate = lambda *a, **k: (t if t is None else logprobs.token(t, (t, -0.5, [])) for t in run(*a, **k))
        choice = self.post({**self.body, "logprobs": True})["choices"][0]
        self.assertEqual(self.engine.turns, 2)
        self.assertEqual(choice["message"]["reasoning_content"], "Again.")
        self.assertEqual(choice["message"]["content"], reply)
        self.assertEqual("".join(e["token"] for e in choice["logprobs"]["content"]), reply)

    def test_retry_preserves_progress_and_drops_all_rejected_calls(self):
        malformed, unoffered, repeated = (CALL + c for c in ("time[ARGS]bad", "ghost[ARGS]{}", 'time[ARGS]{"k":1,"k":2}'))
        for note, calls in (("Here ", self.bad), ("", self.bad * 2), ("Checking. ", self.bad * 2),
                            ("", self.bad + malformed), ("", malformed + self.bad), ("", self.bad + CALL + "time"),
                            ("", self.bad + unoffered), ("", unoffered + self.bad),
                            ("", self.bad + repeated), ("", repeated + self.bad)):
            for stream in (False, True):
                with self.subTest(note=note, calls=calls, stream=stream):
                    self.serve(note + calls, self.good)
                    if stream:
                        self.assertEqual(self.streamed(self.body),
                                         ("", note, [("get_weather", '{"city":"Rome"}')], "tool_calls"))
                    else:
                        choice = self.post(self.body)["choices"][0]
                        self.assertEqual(choice["finish_reason"], "tool_calls")
                        self.assertEqual(choice["message"].get("content") or "", note)
                        (call,) = choice["message"]["tool_calls"]
                        self.assertEqual(call["function"]["name"], "get_weather")
                        self.assertEqual(json.loads(call["function"]["arguments"]), {"city": "Rome"})
                    self.assertEqual(self.engine.turns, 2)
                    self.assertIn("[/INST]" + note + EOS + "[INST]", self.prompt())

    def test_any_valid_call_prevents_a_retry(self):
        valid = CALL + "time[ARGS]{}"
        for reply in (valid + self.bad, self.bad + valid, self.bad + valid + self.bad):
            with self.subTest(reply=reply):
                self.serve("Here " + reply, self.good)
                self.assertEqual(self.streamed(self.body),
                                 ("", "Here " + reply.replace(valid, ""), [("time", "{}")], "tool_calls"))
                self.assertEqual(self.engine.turns, 1)

    def test_progress_and_rejections_without_retry_room_keep_the_fallback_in_order(self):
        reply = "Here " + self.bad * 2
        for opts in ({"max_tokens": 170}, {"stop": ["STOP"]}):
            with self.subTest(opts=opts):
                self.serve(reply, self.good)
                self.assertEqual(self.streamed({**self.body, **opts}), ("", reply, [], "stop"))
                self.assertEqual(self.engine.turns, 1)

    def test_repeated_rejection_after_progress_does_not_retry_again(self):
        self.serve("Here " + self.bad * 2, self.bad, self.good)
        self.assertEqual(self.streamed(self.body), ("", "Here " + self.bad, [], "stop"))
        self.assertEqual(self.engine.turns, 2)

    def test_plain_malformed_calls_do_not_trigger_a_retry(self):
        for reply in (CALL + "time[ARGS]bad" + CALL + "time[ARGS]also bad",
                      CALL + "ghost[ARGS]{}" + CALL + 'time[ARGS]{"k":1,"k":2}'):
            with self.subTest(reply=reply):
                self.serve(reply, self.good)
                self.assertEqual(self.streamed(self.body), ("", reply, [], "stop"))
                self.assertEqual(self.engine.turns, 1)

    def test_retry_keeps_the_requests_thinking_budget(self):
        self.serve(self.bad, "[THINK]" + "x" * 100 + "[/THINK]Too late.", self.good)
        thought, text, calls, finish = self.streamed({**self.body, "reasoning_budget_tokens": 16})
        self.assertLessEqual(len(thought), 16)
        self.assertEqual((text, calls, finish), ("", [("get_weather", '{"city":"Rome"}')], "tool_calls"))

    def test_no_retry_after_the_server_closed_the_thinking(self):
        self.serve("[THINK]" + "x" * 100, self.bad, self.good)
        thought, text, calls, finish = self.streamed({**self.body, "reasoning_budget_tokens": 16})
        self.assertLessEqual(len(thought), 16)
        self.assertEqual((text, calls, finish), (self.bad, [], "stop"))
        self.assertEqual(self.engine.turns, 2)

    def test_forced_opening_is_not_retried(self):
        self.serve(self.bad[len(CALL):], self.good)
        body = {**self.body, "tool_choice": "required", "chat_template_kwargs": {"enable_thinking": False}}
        self.assertEqual(self.streamed(body), ("", self.bad, [], "stop"))
        self.assertEqual(self.engine.turns, 1)

    def test_rejected_tokens_are_not_in_the_retry_logprobs(self):
        self.serve("[THINK]First.[/THINK]" + self.bad, "No call.")
        run = self.engine.generate
        self.engine.generate = lambda *a, **k: (t if t is None else logprobs.token(t, (t, -0.5, [])) for t in run(*a, **k))
        choice = self.post({**self.body, "logprobs": True})["choices"][0]
        self.assertEqual(choice["message"]["reasoning_content"], "First.")
        self.assertEqual(choice["message"]["content"], "No call.")
        self.assertEqual("".join(e["token"] for e in choice["logprobs"]["content"]), "No call.")

    def test_progress_logprobs_survive_two_rejections(self):
        self.serve("Here " + self.bad * 2, "No call.")
        run = self.engine.generate
        self.engine.generate = lambda *a, **k: (t if t is None else logprobs.token(t, (t, -0.5, [])) for t in run(*a, **k))
        choice = self.post({**self.body, "logprobs": True})["choices"][0]
        self.assertEqual(choice["message"]["content"], "Here No call.")
        self.assertEqual("".join(e["token"] for e in choice["logprobs"]["content"]), "Here No call.")

    def test_fallback_logprobs_match_the_text_when_a_retry_is_skipped(self):
        for reply, cap, expected in ((self.bad + self.good, 1024, self.bad),
                                     (self.good + self.bad, 1024, self.bad),
                                     (self.bad * 2, 170, self.bad * 2)):
            with self.subTest(reply=reply):
                self.serve("Here " + reply, "No call.")
                run = self.engine.generate
                self.engine.generate = lambda *a, **k: (
                    t if t is None else logprobs.token(t, (t, -0.5, [])) for t in run(*a, **k))
                choice = self.post({**self.body, "max_tokens": cap, "logprobs": True})["choices"][0]
                text = choice["message"]["content"]
                self.assertEqual(text, "Here " + expected)
                self.assertEqual("".join(e["token"] for e in choice["logprobs"]["content"]), text)
                self.assertEqual(self.engine.turns, 1)

    def test_keep_the_fallback_without_room_or_with_a_stop_string(self):
        for opts in ({"max_tokens": 90}, {"stop": ["STOP"]}):
            with self.subTest(opts=opts):
                self.serve(self.bad, self.good)
                self.assertEqual(self.streamed({**self.body, **opts}), ("", self.bad, [], "stop"))
                self.assertEqual(self.engine.turns, 1)


if __name__ == "__main__":
    unittest.main()
