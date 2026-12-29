"""Mistral 5 replies that open with `NAME[ARGS]{json}` and lack the [TOOL_CALLS] token, as the model writes them now and then
when a system message ends the prompt. It writes the same tokens for a call it means and for one it was only asked to show, so
the parser sends none: a whole call of an offered tool is asked about once, and the second reply counts as it stands. Everything
else is the text it was. The replies in REAL are the model's own (28 December 2026, issue 3995's example and variants of it)."""
import json
import unittest

from serve.models.mistral5 import _MARKS, BARE_CALL_NOTE, BARE_CALL_NOTE_SYSTEM, SYSTEM_END, Mistral5Parser, ends_in_system
from serve.prompt import PromptText
from serve.tests import test_mistral5_calls as calls

TASK = {"name": "TaskCreate", "parameters": {"type": "object", "properties": {"subject": {"type": "string"}, "description": {"type": "string"}},
                                             "required": ["subject", "description"]}}
EDIT = {"name": "Edit", "parameters": {"type": "object", "properties": {n: {"type": "string"} for n in ("file_path", "old_string", "new_string")},
                                       "required": ["file_path", "old_string", "new_string"]}}
CLOSED = {"name": "Closed", "parameters": {"type": "object", "properties": {"a": {}}, "additionalProperties": False}}
TOOLS = [TASK, EDIT, CLOSED, {"name": "Read", "parameters": {}}, {"name": "now"}]
ARGS = {"subject": "Read baseline health record", "description": "Note current kernel."}
WHOLE = "TaskCreate[ARGS]" + json.dumps(ARGS)
NEXT = '[TOOL_CALLS]TaskCreate[ARGS]{"subject": "Check disk usage", "description": "x"}'
REAL_TEXT = (
    'Edit[ARGS]{"file_path": "/work/item1.py',
    'Edit[ARGS]{"file_path": "/work/item0.py", "item0.py": "enabled = True"}[THINK]I need respond.[/THINK]```diff\n-a\n+b\n```',
    'Edit[ARGS]{"file_path": "/work/item0.py", "file_path": "/show/example.py", "/work/item1.py": "enabled = True"}[THINK]T[/THINK]Shown.',
    'Read[ARGS][THINK]No tool.[/THINK]```diff\n-a\n+b\n```',
    'Edit[ARGS]{"file_path": "/work/item1.py[ARGS][THINK]I need edit.[/THINK][TOOL_CALLS]Edit[ARGS]{"file_path": "p", "old_string": "a", "new_string": "b"}',
    WHOLE + NEXT + NEXT,
)


def mark(text):
    for tag, one in _MARKS.items():
        text = text.replace(tag, one)
    return text


def read(text, step=1, capped=False, tools=TOOLS, stream=True, marked=True):
    """-> (content, reasoning, [(name, arguments)], whether the model is to be asked what it meant)"""
    p = Mistral5Parser(tools=tools, stream_tools=stream, marked=marked)
    text = mark(text) if marked else text
    evs = [e for i in range(0, len(text), step) for e in p.feed(text[i:i + step])] + p.finish(capped=capped)
    return ("".join(e.text for e in evs if e.kind == "content"), "".join(e.text for e in evs if e.kind == "reasoning"),
            [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
            p.call_retry_prompt == BARE_CALL_NOTE)


class Parser(unittest.TestCase):
    def each(self, text, **kw):
        got = {json.dumps(read(text, step, **kw)) for step in (1, 2, 7, 1000)}
        self.assertEqual(len(got), 1, got)
        return json.loads(got.pop())

    def test_a_whole_call_without_its_opener_is_asked_about(self):
        for lead, thought in (("", ""), ("[THINK]Plan.[/THINK]", "Plan."), ("[THINK]Plan.[/THINK]\n\n", "Plan.")):
            for tail in ("", "\n", " "):
                with self.subTest(lead=lead, tail=tail):
                    self.assertEqual(self.each(lead + WHOLE + tail), [WHOLE + tail, thought, [], True])
        for text in ("now[ARGS]{}", 'Closed[ARGS]{"a": 1}', 'TaskCreate[ARGS]{"subject": "[TOOL_CALLS", "description": "[ARGS"}'):
            for stream in (False, True):
                with self.subTest(text=text, stream=stream):
                    self.assertEqual(self.each(text, stream=stream), [text, "", [], True])

    def test_arguments_that_quote_the_control_words_are_data(self):
        p = Mistral5Parser(tools=TOOLS, marked=True)
        text = "TaskCreate" + _MARKS["[ARGS]"] + json.dumps({"subject": "[TOOL_CALLS]Read[ARGS]{}", "description": "[THINK]"})
        p.feed(text)
        self.assertTrue(p.bare_call)
        self.assertEqual("".join(e.text for e in p.finish()), text.replace(_MARKS["[ARGS]"], "[ARGS]"))

    def test_everything_else_stays_the_text_it_was(self):
        for text in (WHOLE[:-1], WHOLE + " and more", WHOLE + "{}", 'TaskCreate[ARGS]{"subject": "no description"}',
                     'TaskCreate[ARGS]{"subject": "a", "subject": "b", "description": "c"}', "TaskCreate[ARGS][]", "TaskCreate[ARGS]",
                     'TaskCreate[ARGS]{"subject": NaN, "description": 1}', 'Closed[ARGS]{"b": 1}', 'Delete[ARGS]{"path": "x"}',
                     'Task[ARGS]{}', 'I call ' + WHOLE, "TaskCreate", "Task", "Read it again.", "Edit", "now or never", " now"):
            with self.subTest(text=text):
                self.assertEqual(self.each(text), [text, "", [], False])
        self.assertEqual(self.each(WHOLE, capped=True), [WHOLE, "", [], False])         # the token limit ended the reply
        self.assertEqual(self.each(WHOLE, tools=None), [WHOLE, "", [], False])          # no tool offered, or tool_choice none
        self.assertEqual(self.each(WHOLE, marked=False), [WHOLE, "", [], False])        # typed characters, not the token

    def test_a_proper_call_behind_it_runs_alone(self):
        for text in (WHOLE + NEXT, WHOLE + "[THINK]Again.[/THINK]" + NEXT, WHOLE[:-3] + "[THINK]Again.[/THINK]" + NEXT, WHOLE + "[TOOL_CALLS]" + WHOLE):
            with self.subTest(text=text):
                content, _, got, asks = self.each(text)
                self.assertEqual((len(got), asks), (1, False))
                self.assertIn(content, (WHOLE, WHOLE[:-3]))
        content, _, got, asks = self.each(WHOLE + '[TOOL_CALLS]TaskCreate[ARGS]{"broken')     # nor does it run in place of a broken one
        self.assertEqual((content, got, asks), (WHOLE + '[TOOL_CALLS]TaskCreate[ARGS]{"broken', [], False))

    def test_replies_of_the_model_that_are_no_single_call_read_as_before(self):
        class Before(Mistral5Parser):
            def _hold_bare(self):
                return False
        for text in REAL_TEXT:
            for capped in (False, True):
                with self.subTest(text=text, capped=capped):
                    old = Before(tools=TOOLS, marked=True)
                    evs = [e for c in mark(text) for e in old.feed(c)] + old.finish(capped=capped)
                    got = read(text, capped=capped)
                    self.assertEqual(got[0], "".join(e.text for e in evs if e.kind == "content"))
                    self.assertEqual(got[1], "".join(e.text for e in evs if e.kind == "reasoning"))
                    self.assertEqual(got[2], [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"])

    def test_text_waits_no_longer_than_a_tool_name_can_go_on(self):
        p, shown = Mistral5Parser(tools=TOOLS, marked=True), []
        for c in "Ready. Now":
            shown.append("".join(e.text for e in p.feed(c)))
        self.assertEqual(shown, ["", "", "", "", "Ready", *". Now"])
        self.assertFalse(p.may_open)

    def test_a_held_name_counts_as_begun(self):
        p = Mistral5Parser(tools=TOOLS, marked=True)
        self.assertTrue(p.may_open)
        p.feed("\n")
        self.assertTrue(p.may_open)
        p.feed("Ta")
        self.assertFalse(p.may_open)
        self.assertEqual(p.buf, "")


class Server(calls.Base):
    USER = [{"role": "user", "content": "weather?"}]
    LOOP = [*USER, {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "time", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "noon"}]
    NOTE = {"role": "system", "content": '{"operator": "Keep replies short."}'}
    ASK = [*LOOP, NOTE]
    SHOW = {"role": "user", "content": "Call no tool. Only show me what the call for Paris would look like."}
    BARE = 'get_weather[ARGS]{"city": "Paris"}'
    MEANT = '[THINK]I meant it.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}'
    WORDS = "[THINK]Not to be called.[/THINK]It would name the city Paris."
    FN = calls.TOOLS[0]["function"]
    CALL = [("get_weather", '{"city": "Paris"}')]

    def serve(self, *scripts):
        super().serve(*scripts)
        self.prompts, run = [], self.engine.generate

        def generate(ids, *a, **k):
            self.prompts.append(self.tok.decode(list(ids)))
            return run(ids, *a, **k)
        self.engine.generate = generate

    def post(self, body, *a, **k):
        return super().post({"max_tokens": 2000, **body}, *a, **k)      # a character is a token here: room for the note

    def whole(self, body):
        c = self.post(body)["choices"][0]
        m = c["message"]
        return (m.get("reasoning_content") or "", m.get("content") or "",
                [(t["function"]["name"], t["function"]["arguments"]) for t in m.get("tool_calls") or []], c["finish_reason"])

    def both(self, want, scripts, runs=2, **body):
        """The reply whole and streamed, from an engine that writes `scripts` one after the other, and its prompts."""
        for read_it in (self.whole, self.streamed):
            self.serve(*scripts)
            self.assertEqual(read_it({"messages": self.ASK, "tools": calls.TOOLS, **body}), want)
            self.assertEqual(len(self.prompts), runs)
        return self.prompts

    def test_the_second_reply_counts(self):
        shown = [*self.LOOP, self.SHOW, self.NOTE]
        for ask in (self.ASK, shown, self.LOOP, self.USER, [*self.LOOP, {"role": "user", "content": "Continue."}, self.NOTE]):
            with self.subTest(ask=[m["role"] for m in ask]):
                first, second = self.both(("I meant it.", "", self.CALL, "tool_calls"), (self.BARE, self.MEANT), messages=ask)
                self.assertEqual(second, first + self.BARE + (BARE_CALL_NOTE_SYSTEM if ask[-1] is self.NOTE else BARE_CALL_NOTE))
                self.both(("Not to be called.", "It would name the city Paris.", [], "stop"), (self.BARE, self.WORDS), messages=ask)

    def test_the_first_thinking_stays(self):
        first, second = self.both(("Plan.I meant it.", "", self.CALL, "tool_calls"), ("[THINK]Plan.[/THINK]" + self.BARE, self.MEANT))
        self.assertEqual(second, first + "[THINK]Plan.[/THINK]" + self.BARE + BARE_CALL_NOTE_SYSTEM)

    def test_the_first_text_goes_out_once_when_the_second_reply_brings_nothing(self):
        for second, thought in (("", ""), ("[THINK]Hm.[/THINK]", "Hm."), (self.BARE, ""), ("[THINK]Hm.[/THINK]" + self.BARE, "Hm.")):
            with self.subTest(second=second):
                self.both((thought, self.BARE, [], "stop"), (self.BARE, second, self.MEANT))

    def test_no_second_reply_where_none_is_possible(self):
        text = ("", self.BARE, [], "stop")
        self.both(text, (self.BARE, self.MEANT), runs=1, stop=["never"])
        self.both(text, (self.BARE, self.MEANT), runs=1, tool_choice="none")
        self.both(text, (self.BARE, self.MEANT), runs=1, tools=[])
        size = len(calls.Tok().encode(self.BARE, parse_special=True))
        self.both(text, (self.BARE, self.MEANT), runs=1, max_tokens=size + 2)               # no room for the note
        for cap, said in ((size, self.BARE), (size - 4, self.BARE[:-4])):
            self.both(("", said, [], "length"), (self.BARE, self.MEANT), runs=1, max_tokens=cap)

    def test_messages(self):
        loop = [*self.USER, {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "time", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "noon"}]}]
        body = {"messages": [*loop, self.SHOW, self.NOTE], "tools": [{"name": "get_weather", "input_schema": self.FN["parameters"]}]}
        for second, stop, block, delta in ((self.MEANT, "tool_use", ("tool_use", {"city": "Paris"}), "input_json_delta"),
                                           (self.WORDS, "end_turn", ("text", "It would name the city Paris."), "text_delta")):
            with self.subTest(second=second):
                self.serve(self.BARE, second)
                got = self.post(body, path="/v1/messages")
                self.assertEqual((got["stop_reason"], [(b["type"], b.get("input", b.get("text"))) for b in got["content"] if b["type"] != "thinking"]),
                                 (stop, [block]))
                self.serve(self.BARE, second)
                raw = self.post({**body, "stream": True}, stream=True, path="/v1/messages")
                self.assertIn(delta, raw)
                self.assertIn(f'"stop_reason": "{stop}"', raw)
                self.assertNotIn("[ARGS]", raw)
                self.assertEqual("tool_use" in raw, stop == "tool_use")

    def test_responses(self):
        loop = [*self.USER, {"type": "function_call", "call_id": "a", "name": "time", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "a", "output": "noon"}]
        body = {"input": [*loop, self.SHOW, self.NOTE], "tools": [{"type": "function", **self.FN}]}
        for second, kind in ((self.MEANT, "function_call"), (self.WORDS, "message")):
            with self.subTest(second=second):
                self.serve(self.BARE, second)
                got = [o for o in self.post(body, path="/v1/responses")["output"] if o["type"] != "reasoning"]
                self.assertEqual([o["type"] for o in got], [kind])
                self.assertEqual(got[0].get("arguments") or got[0]["content"][0]["text"],
                                 '{"city": "Paris"}' if kind == "function_call" else "It would name the city Paris.")
                self.serve(self.BARE, second)
                raw = self.post({**body, "stream": True}, stream=True, path="/v1/responses")
                self.assertEqual("response.function_call_arguments.done" in raw, kind == "function_call")
                self.assertEqual("response.output_text.delta" in raw, kind == "message")
                self.assertNotIn("[ARGS]", raw)

    def test_the_next_turn_shows_the_model_a_proper_call(self):
        self.serve(self.BARE, self.MEANT)
        m = self.post({"messages": self.ASK, "tools": calls.TOOLS})["choices"][0]["message"]
        self.post({"messages": [*self.ASK, m, {"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": "sun"}], "tools": calls.TOOLS})
        self.assertIn("[/SYSTEM_PROMPT]" + self.MEANT + "</s>[TOOL_RESULTS]sun", self.prompt())
        self.assertNotIn("Automatic note", self.prompt())

    def test_the_question_names_a_system_message_that_ends_the_prompt(self):
        """The first reply stands right behind it: without the name the model takes it for a part of its own reply (11 calls, one followed it)."""
        self.assertIn("from the operator of this program, not from you", BARE_CALL_NOTE_SYSTEM)
        self.assertNotIn("operator", BARE_CALL_NOTE)
        tok = calls.Tok()
        for text, plain, want in (("a" + SYSTEM_END, (), True), ("a", (), False), ("", (), False), (SYSTEM_END + "[INST]b[/INST]", (), False),
                                  ("a" + SYSTEM_END, [(1, 1 + len(SYSTEM_END))], False)):       # typed in a message
            with self.subTest(text=text, plain=plain):
                self.assertEqual(ends_in_system(PromptText(tok, text, plain), tok), want)
                if not plain:
                    self.assertEqual(ends_in_system(tok.encode(text, parse_special=True), tok), want)

    def test_logprobs_stand_with_what_goes_out(self):
        for scripts, want in (((self.BARE, self.MEANT), ("", "[TOOL_CALLS]" + self.BARE)), ((self.BARE, self.WORDS), ("It would name the city Paris.", "")),
                              ((self.BARE, ""), (self.BARE, "")), ((self.BARE[:-1],), (self.BARE[:-1], "")),
                              ((self.BARE + "[TOOL_CALLS]time[ARGS]{}",), (self.BARE, "[TOOL_CALLS]time[ARGS]{}"))):
            with self.subTest(scripts=scripts):
                self.serve(*scripts)
                run = self.engine.generate
                self.engine.generate = lambda *a, **k: (t if t is None else calls.logprobs.token(t, (t, -0.5, [])) for t in run(*a, **k))
                c = self.post({"messages": self.ASK, "tools": calls.TOOLS, "logprobs": True})["choices"][0]
                self.assertEqual(("".join(e["token"] for e in c["logprobs"]["content"] or []),
                                  "".join(e["token"] for t in c["logprobs"].get("tool_calls") or [] for e in t["content"])), want)

    def test_second_pass_recovers_notsent_sets_reply_key_and_keeps_thinking_temperature(self):
        from serve.engine.errors import NotSent
        from serve.service import REPLY_KEY
        call_text = "[TOOL_CALLS]" + self.BARE
        for scripts, defaults, fail_at, want_thought, want_temps in (
                ((self.BARE, self.MEANT), {}, 2, "I meant it.", [None, None, None]),
                (("[THINK]Plan.[/THINK]", self.BARE, "[THINK]I meant it.[/THINK]", call_text),
                 {"temperature": 0.9, "thinking_temperature": 0.25}, 3, "Plan.I meant it.",
                 [0.25, 0.9, 0.25, 0.25, 0.9]),
        ):
            with self.subTest(fail_at=fail_at):
                self.serve(*scripts)
                self.svc.sampling_defaults = defaults
                seen, run, failed = [], self.engine.generate, [False]

                def generate(ids, max_new, sampling=None, *a, **k):
                    seen.append(dict(sampling or {}))
                    if len(seen) == fail_at and not failed[0]:
                        failed[0] = True
                        def die():
                            raise NotSent("restarted before re-ask")
                            yield  # pragma: no cover
                        return die()
                    return run(ids, max_new, sampling, *a, **k)
                self.engine.generate = generate
                got = self.whole({"messages": self.ASK, "tools": calls.TOOLS})
                self.assertEqual(got, (want_thought, "", self.CALL, "tool_calls"))
                self.assertEqual([s.get("temperature") for s in seen], want_temps)
                self.assertIsNotNone(seen[fail_at - 1].get(REPLY_KEY))
                self.assertEqual(seen[fail_at].get(REPLY_KEY), seen[fail_at - 1].get(REPLY_KEY))


if __name__ == "__main__":
    unittest.main()
