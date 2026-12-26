"""Muse Glimmer's thinking that opens again after the server closed it: one small share of the room that is left, then the
answer (Dialect.reopened_lead). The first close comes from a limit the request names, from the room kept for the answer (a
plain max_tokens), from a loop, from the client's answer now, or because the model ended its turn while thinking."""
import contextlib
import io
import json
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

from serve.api.grammar import REQUEST_KEY
from serve.models import Dialect
from serve.models.museglimmer import EOM, EOT, MESSAGE, ROLE, START, MuseGlimmer
from serve.service import Service
from serve.tests import test_think_cap
from serve.tests.test_think_cap import MuseTok

DATA = Path(__file__).resolve().parents[2] / "tests/data/museglimmer/reopened.json"
FACT = [{"name": "fact", "description": "f", "parameters": {
    "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}]
CLOSE = EOM + START + ROLE              # what the server writes at the end of a thought
SELF, USER = " to=self" + MESSAGE, " to=user" + MESSAGE
NEXT = EOM + START + ROLE               # the same as the model writes it between two messages
CALL = (" to=fact" + MESSAGE + '<atem:function_calls>\n<atem:invoke name="fact">\n<atem:parameter name="text">plan'
        "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>" + EOT)
FIRST = SELF + "plan " * 200
LONG = "more thinking " * 400


class Engine(test_think_cap.TheModelOpensItsThinking.Windows):
    """A scripted model that decodes windows; `asked`: each pass's sampling."""

    def __init__(self, tok, script):
        super().__init__(tok, script)
        self.asked = []

    def generate(self, ids, max_new, sampling, cancel, **more):
        self.asked.append(dict(sampling or {}))
        yield from super().generate(ids, max_new, sampling, cancel, **more)


def ask(script, tools=None, cap=2000, budget=None, grammar=None, live=None, codeblocks=0):
    """The reply of a model that writes script(what the reply holds so far) in each pass."""
    tok = MuseTok()
    engine = Engine(tok, lambda prompt: script(prompt[len("prompt"):]))
    svc = Service(engine, tok, test_think_cap.TheModelOpensItsThinking.Plain(), dialect=MuseGlimmer())
    svc.thinking_max_codeblocks = codeblocks
    sampling = {"reasoning_budget_tokens": budget} if budget else {}
    if grammar:
        sampling[REQUEST_KEY] = grammar
    with contextlib.redirect_stdout(io.StringIO()):
        out = list(svc.run(tok.encode("prompt"), True, tools, cap, sampling, threading.Event(), live=live))
    events, done = [x for kind, x in out if kind == "event"], out[-1][1]
    said = {kind: "".join(e.text or "" for e in events if e.kind == kind) for kind in ("reasoning", "content")}
    return types.SimpleNamespace(
        reasoning=said["reasoning"], content=said["content"], finish=done["finish"], done=done, engine=engine, events=events,
        calls=[(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
        passes=[tok.decode(ids)[len("prompt"):] for ids, _ in engine.passes])


def again(answer="answer", first=FIRST):
    """Thinks again whenever the next message is its own to address, and answers once `to=user` is written for it."""
    def script(said):
        if said.endswith(USER):
            return answer + EOT
        return SELF + LONG + NEXT + USER + "late" + EOT if said else first
    return script


class ThinkingThatOpensAgain(unittest.TestCase):
    def check(self, reply, answer="answer"):
        self.assertEqual((reply.content, reply.finish), (answer, "stop"))
        self.assertTrue(reply.passes[-1].endswith(CLOSE + USER), reply.passes[-1][-60:])

    def test_the_reply_ends_with_an_answer(self):
        for tools in (None, FACT):
            for budget, cap in ((50, 2000), (None, 200), (None, 256), (None, 512), (None, 1000)):
                with self.subTest(tools=bool(tools), budget=budget, cap=cap):
                    self.check(ask(again(), tools, cap, budget))

    def test_the_second_thought_gets_a_quarter_of_the_room_left_and_128_tokens_at_most(self):
        for cap, tools in ((2000, None), (400, None), (400, FACT)):
            with self.subTest(cap=cap, tools=bool(tools)):
                reply = ask(again(), tools, cap, 50)
                header = len(SELF) - len(MESSAGE)                       # its tokens before <|message|>, one a character
                before = header + 50 + 2 + len(ROLE) + header           # to the second thought's first counted token
                room = min(128, (cap - before - 1) // 4)
                # each header's <|message|> counts as a token of its thought
                self.assertEqual(len(reply.reasoning), 49 + room - 1)
                self.assertEqual(len(reply.passes), 4 if tools else 3)

    def test_with_tools_the_first_close_leaves_the_recipient_to_the_model(self):
        def script(said):
            if said.count(SELF) == 2:
                return CALL
            return SELF + LONG if said else FIRST
        for cap, budget in ((2000, 50), (512, None)):
            with self.subTest(cap=cap):
                reply = ask(script, FACT, cap, budget)
                self.assertTrue(reply.passes[-1].endswith(CLOSE))
                self.assertEqual((reply.calls, reply.content, reply.finish), ([("fact", {"text": "plan"})], "", "stop"))

    def test_a_short_second_thought_is_left_alone(self):
        def script(said):
            return SELF + "one more look" + NEXT + USER + "own answer" + EOT if said else FIRST
        for tools in (None, FACT):
            for cap, budget in ((2000, 50), (512, None), (200, None)):
                with self.subTest(tools=bool(tools), cap=cap):
                    reply = ask(script, tools, cap, budget)
                    self.assertEqual((reply.content, reply.finish, len(reply.passes)), ("own answer", "stop", 2))
                    self.assertTrue(reply.reasoning.endswith("one more look"))
                    self.assertEqual(reply.done["reasoning_wrap_up"], "budget")

    def test_short_thoughts_share_one_allowance(self):
        # each one is short, and all of them together never come to an answer
        def script(said):
            if said.endswith(USER):
                return "answer" + EOT
            return (SELF + "one more look" + NEXT) * 90 if said else FIRST
        reply = ask(script, None, 2000, 50)
        self.check(reply)
        self.assertEqual(reply.reasoning.count("one more look"), 128 // 14)

    def test_a_json_format_holds_the_answer_behind_the_servers_header(self):
        cases = json.loads(DATA.read_text(encoding="utf-8"))["cases"]
        self.assertGreaterEqual(len(cases), 3)
        for case in cases:
            tools = [t["function"] for t in case["sent"].get("tools", [])] or None
            for cap, budget in ((2000, 50), (512, None)):
                with self.subTest(case=case["name"], cap=cap):
                    reply = ask(again('{"n":5}'), tools, cap, budget, dict(case["sent"]))
                    self.check(reply, '{"n":5}')
                    grammars = [s[REQUEST_KEY] for s in reply.engine.asked]
                    # the header the model writes itself is what the grammar waits for: nothing changes before the server's
                    self.assertEqual(grammars[:-1], [case["sent"]] * (len(grammars) - 1))
                    self.assertEqual(grammars[-1], case["closed"])

    def test_an_update_beside_a_json_format_is_no_second_thought(self):
        # `commentary` reads as reasoning under a JSON format, and the answer's header follows it
        def script(said):
            return " to=commentary" + MESSAGE + "Checking. " * 40 + NEXT + USER + '{"n":5}' + EOT if said else FIRST
        reply = ask(script, None, 2000, 50, {"kind": "json_object"})
        self.assertEqual((reply.content, reply.finish, len(reply.passes)), ('{"n":5}', "stop", 2))

    def test_a_tool_grammar_keeps_its_form(self):
        spec = {"kind": "tools", "tools": [{"type": "function", "function": FACT[0]}], "tool_choice": "auto"}
        reply = ask(again(), FACT, 2000, 50, dict(spec))
        self.check(reply)
        self.assertEqual([s[REQUEST_KEY] for s in reply.engine.asked], [spec] * 4)

    def test_whatever_closed_the_thinking_first(self):
        fenced = SELF + "draft\n```py\n1\n```\n```py\n2\n```\nmore"
        for tools in (None, FACT):
            for label, first, more in (("code blocks", fenced, {"codeblocks": 2}), ("the turn's end", SELF + "hm" + EOT, {})):
                with self.subTest(close=label, tools=bool(tools)):
                    reply = ask(again(first=first), tools, 2000, **more)
                    self.check(reply)
                    self.assertEqual(reply.done["reasoning_wrap_up"], "loop")

    def test_a_turn_that_ends_inside_the_second_thought_goes_on_to_the_answer(self):
        def script(said):
            if said.endswith(USER):
                return "answer" + EOT
            return SELF + "hm" + EOT
        for tools in (None, FACT):
            for budget in (None, 50):
                with self.subTest(tools=bool(tools), budget=budget):
                    self.check(ask(script if budget is None else (lambda said: script(said) if said else FIRST), tools, 2000, budget))

    def test_a_turn_that_ends_in_a_thought_after_the_answer_is_over(self):
        def script(said):
            return SELF + "hm" + EOT if not said else USER + "answer" + NEXT + SELF + "done" + EOT
        reply = ask(script)
        self.assertEqual((reply.content, reply.finish, len(reply.passes)), ("answer", "stop", 2))

    def plan(self, *messages, first=FIRST):
        """The messages the model means to write after its first thought, each once; behind a header that is not its own, FORCED."""
        def script(said):
            if not said:
                return first
            if said.endswith(USER):
                return "FORCED" + EOT
            begun = said[said.index(CLOSE) + len(CLOSE):].count(NEXT) if CLOSE in said else 0
            return NEXT.join(messages[begun:]) + EOT
        return script

    def test_a_reply_that_has_its_answer_is_asked_for_no_other(self):
        for thought in ("check " * 5, "check " * 60):
            for budget, cap in ((50, 2000), (None, 1000)):
                with self.subTest(thought=len(thought), budget=budget):
                    reply = ask(self.plan(USER + "It is 4.", SELF + thought), None, cap, budget)
                    self.assertEqual((reply.content, reply.finish), ("It is 4.", "stop"))
                    # no header behind the thought, not even an open one: Muse writes its answer again there
                    self.assertEqual(len(reply.passes), 2)
                    self.assertTrue(reply.reasoning.endswith(thought))
        # the token limit may end the thought; the answer is whole all the same
        reply = ask(self.plan(USER + "It is 4.", SELF + "check " * 60), None, 700)
        self.assertEqual((reply.content, reply.finish, len(reply.passes)), ("It is 4.", "length", 2))

    def test_text_for_the_user_may_be_an_announcement(self):
        """The server cannot tell "Let me check." from an answer: what the model says by itself behind the next thought
        arrives, however long that thought is, and whether or not it is closed as a loop."""
        for tools in (None, FACT):
            # a plain max_tokens closes the first thought too, and leaves about 500 tokens here
            for n, budget, cap in ((5, 50, 4000), (60, 50, 4000), (200, 50, 4000), (5, None, 1000), (60, None, 1000)):
                with self.subTest(tools=bool(tools), thought=n, budget=budget):
                    reply = ask(self.plan(USER + "Let me check.", SELF + "check " * n, USER + " It is 4."), tools, cap, budget)
                    self.assertEqual((reply.content, reply.finish), ("Let me check. It is 4.", "stop"))
                    self.assertEqual(reply.done["reasoning_wrap_up"], "budget")
            with self.subTest(tools=bool(tools), close="loop"):
                fenced = SELF + "draft\n```py\n1\n```\n```py\n2\n```\nmore"
                reply = ask(self.plan(USER + "Let me check.", fenced, USER + " It is 4.", first=fenced), tools, 2000, codeblocks=2)
                self.assertEqual((reply.content, reply.finish), ("Let me check. It is 4.", "stop"))

    def test_answer_now_pressed_once_does_not_cost_the_answer(self):
        """One press closes every later thought at its first token, but a text for the user may be an announcement: what the model
        says by itself behind it still arrives. Only the fourth thought ends the reply."""
        def pressed(*messages, tools=None):
            live = types.SimpleNamespace(answer_now=threading.Event(), state="", thinking=False, replied=False)
            live.answer_now.set()
            with mock.patch("builtins.print") as log:
                reply = ask(self.plan(*messages), tools, 2000, live=live)
            return reply.content, reply.finish, sum("answer now: the reply ends" in str(c) for c in log.call_args_list)
        for tools in (None, FACT):
            with self.subTest(tools=bool(tools)):
                self.assertEqual(pressed(USER + "Let me check.", SELF + "check " * 5, USER + " It is 4.", tools=tools), ("Let me check. It is 4.", "stop", 0))
                self.assertEqual(pressed(USER + "It is 4.", SELF + "check " * 60, tools=tools), ("It is 4.", "stop", 0))
        self.assertEqual(pressed(USER + "It is 4.", *[SELF + "check " * 5] * 6), ("It is 4.", "stop", 1))

    def test_calls_with_thoughts_between_them_all_arrive(self):
        call = CALL.removesuffix(EOT)
        for n, thought in ((3, "check " * 60), (5, "check " * 8)):
            with self.subTest(calls=n):
                plan = [m for i in range(n) for m in (SELF + thought, call.replace("plan", f"plan {i}"))][1:]
                reply = ask(self.plan(*plan), FACT, 6000, 50)
                self.assertEqual(reply.calls, [("fact", {"text": f"plan {i}"}) for i in range(n)])
                self.assertEqual((reply.content, reply.finish), ("", "stop"))

    def test_an_update_is_no_answer_when_the_turn_ends_in_a_thought(self):
        def script(said):
            if said.endswith(USER):
                return "answer" + EOT
            return " to=commentary" + MESSAGE + "Let me check. " + NEXT + SELF + "hm" + EOT if said else SELF + "hm" + EOT
        self.check(ask(script), "Let me check. answer")

    def test_answer_now_ends_a_second_thought_too(self):
        for tools in (None, FACT):
            with self.subTest(tools=bool(tools)):
                live = types.SimpleNamespace(answer_now=threading.Event(), state="", thinking=False, replied=False)
                live.answer_now.set()
                reply = ask(again(), tools, 2000, live=live)
                self.check(reply)
                self.assertEqual(len(reply.passes), 4 if tools else 3)
                self.assertLess(len(reply.reasoning), 64)

    def test_a_model_that_always_thinks_again_is_not_closed_for_ever(self):
        def script(said):
            return "part. " + NEXT + SELF + LONG if said.endswith(USER) else SELF + LONG
        for tools in (None, FACT):
            with self.subTest(tools=bool(tools)):
                reply = ask(script, tools, 2000, 50)
                self.assertEqual(reply.finish, "length")
                self.assertLessEqual(len(reply.passes), 5)
                self.assertTrue(reply.content.startswith("part. "))

    def test_no_limit_leaves_the_models_own_second_thought(self):
        def script(said):
            return SELF + "first" + NEXT + SELF + LONG + NEXT + USER + "answer" + EOT
        reply = ask(script, None, 8000)
        self.assertEqual((reply.content, len(reply.passes)), ("answer", 1))
        self.assertEqual(reply.reasoning, "first" + LONG)

    def test_only_muse_glimmer_names_the_header(self):
        self.assertEqual((Dialect.reopened_lead, MuseGlimmer.reopened_lead), ("", USER))
        self.assertEqual(MuseGlimmer().answer_lead_for(None), "")       # the first close stays bare


class BehindTheEnginesProtocol(unittest.TestCase):
    """The same through ProcessEngine, whose engine decodes past the point where the server stops it, alone and in a slot."""
    service, ask = test_think_cap.EngineKeepsTheLimit.service, test_think_cap.EngineKeepsTheLimit.ask

    def test_the_cut_does_not_depend_on_the_window(self):
        after, rest = 'f" to=user{MESSAGE}the answer after the limit{EOT}"', "        return tok.encode(whole[len(said):]"
        self.assertEqual((test_think_cap.FAKE.count(after), test_think_cap.FAKE.count(rest)), (1, 1))
        fake = test_think_cap.FAKE.replace(after, 'f" to=self{MESSAGE}" + "again and again " * 200').replace(
            rest, "        if said.endswith(f' to=user{MESSAGE}'):\n            whole = said + 'the answer' + EOT\n" + rest)
        want = None
        for slots in (0, 4):
            for window in (1, 16, 64):
                with self.subTest(slots=slots, window=window), mock.patch.object(test_think_cap, "FAKE", fake):
                    svc = self.service(slots, window, muse=True)
                    thought, answer, done = self.ask(svc)
                    self.assertEqual((answer, done["finish"]), ("the answer", "stop"))
                    want = want or thought
                    self.assertEqual(thought, want)
                    svc.engine.close()


if __name__ == "__main__":
    unittest.main()
