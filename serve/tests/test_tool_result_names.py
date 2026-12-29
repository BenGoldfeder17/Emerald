"""Each tool result reaches Muse Glimmer's template under the name of the call it answers, also when others of the turn have no
result, through Chat Completions, Messages and Responses. A turn whose results are all there keeps its prompt, in every dialect."""
import json
import random
import re
import unittest
from pathlib import Path

from serve import frontend
from serve.api.responses import input_messages
from serve.models.gemma4 import Gemma4
from serve.models.mistral5 import Mistral5
from serve.models.museglimmer import MuseGlimmer
from serve.models.nemotronh import NemotronH
from serve.models.qwen import Qwen
from serve.models.qwen4 import Qwen4

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SHOWN = re.compile(r'<\|start\|>tool ([^<]*)<\|message\|><tool_output name="([^"]*)">\n(.*?)\n</tool_output>', re.S)
CALLS = [("a", "read_mail"), ("b", "get_time"), ("c", "get_weather")]
BODY = {"a": "2 new mails", "b": "12:30", "c": "sunny"}


def source(name):
    return (FIXTURES / f"{name}_chat_template.jinja").read_text(encoding="utf-8")


# Each conversation is a list of turns: ("user", text), ("system", text), ("calls", [(id, name), ...]) and
# ("result", id, text[, the name the client sends]).
def chat(turns):
    out = []
    for kind, *rest in turns:
        if kind == "calls":
            out.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": i, "type": "function", "function": {"name": n, "arguments": "{}"}} for i, n in rest[0]]})
        elif kind == "result":
            out.append({"role": "tool", "tool_call_id": rest[0], "content": rest[1], **({"name": rest[2]} if rest[2:] else {})})
        else:
            out.append({"role": kind, "content": rest[0]})
    return frontend.openai_to_messages({"messages": out}, True)[0]


def anthropic(turns):
    out = []
    for kind, *rest in turns:
        if kind == "calls":
            out.append({"role": "assistant", "content": [
                {"type": "tool_use", "id": i, "name": n, "input": {}} for i, n in rest[0]]})
        elif kind == "result":
            out.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": rest[0], "content": rest[1]}]})
        else:
            out.append({"role": kind, "content": rest[0]})
    return frontend.anthropic_to_messages({"messages": out}, late_system=True)[0]


def responses(turns):
    out = []
    for kind, *rest in turns:
        if kind == "calls":
            out += [{"type": "function_call", "call_id": i, "name": n, "arguments": "{}"} for i, n in rest[0]]
        elif kind == "result":
            out.append({"type": "function_call_output", "call_id": rest[0], "output": rest[1]})
        else:
            out.append({"type": "message", "role": kind, "content": rest[0]})
    return input_messages({"input": out}, True)


APIS = {"chat": chat, "messages": anthropic, "responses": responses}


def muse(messages):
    return MuseGlimmer().template(source("museglimmer")).render(messages, current_date="2026-01-02")


def shown(messages):
    """[(tool, result)] as Muse reads them; the template writes the name twice."""
    out = SHOWN.findall(muse(messages))
    for header, attr, _ in out:
        assert header == attr, (header, attr)
    return [(name, text) for name, _, text in out]


def result(i, *name):
    return ("result", i, BODY[i], *name)


class Names(unittest.TestCase):
    def check(self, turns, want, apis=APIS):
        for api in apis:
            with self.subTest(api=api):
                self.assertEqual(shown(APIS[api]([("user", "go"), *turns])), want)

    def test_one_of_three_results_is_missing(self):
        for left, want in (("bc", [("get_time", "12:30"), ("get_weather", "sunny")]),
                           ("ac", [("read_mail", "2 new mails"), ("get_weather", "sunny")]),
                           ("ab", [("read_mail", "2 new mails"), ("get_time", "12:30")]),
                           ("c", [("get_weather", "sunny")])):
            self.check([("calls", CALLS), *map(result, left)], want)

    def test_a_partial_set_follows_the_order_of_the_calls(self):
        self.check([("calls", CALLS), result("c"), result("b")], [("get_time", "12:30"), ("get_weather", "sunny")])

    def test_a_message_between_two_results(self):
        for role in ("user", "system"):
            self.check([("calls", CALLS[:2]), result("a"), (role, "wait"), result("b")],
                       [("read_mail", "2 new mails"), ("get_time", "12:30")])
        self.check([("calls", CALLS[:2]), ("user", "wait"), result("b"), result("a")],
                   [("get_time", "12:30"), ("read_mail", "2 new mails")])

    def test_calls_of_one_turn_in_two_messages(self):
        turns = [("calls", CALLS[:1]), ("calls", CALLS[1:2]), result("a"), result("b")]
        self.check(turns, [("read_mail", "2 new mails"), ("get_time", "12:30")], ("chat", "messages"))

    def test_calls_with_thinking_between_them(self):
        items = [{"role": "user", "content": "go"},
                 {"type": "function_call", "call_id": "a", "name": "read_mail", "arguments": "{}"},
                 {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "and the time"}]},
                 {"type": "function_call", "call_id": "b", "name": "get_time", "arguments": "{}"},
                 {"type": "function_call_output", "call_id": "a", "output": "2 new mails"},
                 {"type": "function_call_output", "call_id": "b", "output": "12:30"}]
        self.assertEqual(shown(input_messages({"input": items}, True)), [("read_mail", "2 new mails"), ("get_time", "12:30")])

    def test_an_id_of_an_earlier_turn_is_no_match(self):
        """Clients that count their ids from the start in every turn: the newest turn with calls is the one answered."""
        self.check([("calls", CALLS), *map(result, "abc"), ("calls", [("a", "list_files"), ("b", "read_mail")]), result("b")],
                   [("read_mail", "2 new mails"), ("get_time", "12:30"), ("get_weather", "sunny"), ("read_mail", "12:30")])

    def test_a_result_that_comes_a_round_late(self):
        """Its id names a call of an earlier turn: that tool's name, and the new turn's call keeps its own result."""
        late = [("calls", CALLS[:2]), result("a"), ("calls", CALLS[2:]), result("b")]
        names = [("read_mail", "2 new mails"), ("get_time", "12:30")]
        self.check(late, names)
        self.check([*late, result("c")], [*names, ("get_weather", "sunny")])
        self.check([*late, ("user", "wait"), result("c")], [*names, ("get_weather", "sunny")])
        self.check([*late, ("result", "zz", "?")], [*names, ("get_weather", "?")])

    def test_the_newest_of_the_earlier_turns_counts(self):
        self.check([("calls", [("x", "read_mail")]), ("result", "x", "1"), ("calls", [("x", "get_time")]), ("result", "x", "2"),
                    ("calls", CALLS[2:]), ("result", "x", "3")], [("read_mail", "1"), ("get_time", "2"), ("get_time", "3")])

    def test_a_result_of_no_call_takes_no_name_of_another(self):
        self.check([("calls", CALLS[:1]), ("result", "zz", "?"), result("a")], [("tool", "?"), ("read_mail", "2 new mails")], ("chat", "messages"))
        self.check([("calls", CALLS[:2]), result("b"), ("user", "wait"), ("result", "zz", "?")], [("get_time", "12:30"), ("tool", "?")])

    def test_a_result_with_an_unknown_id_gets_the_call_that_is_left(self):
        self.check([("calls", CALLS[:2]), result("b"), ("result", "zz", "?")], [("get_time", "12:30"), ("read_mail", "?")])

    def test_the_name_the_client_sent(self):
        for turns, want in (
                # no call has the id: the name sent with the result
                ([("calls", CALLS), ("result", "zz", "12:30", "get_time")], [("get_time", "12:30")]),
                ([("calls", CALLS), ("result", "zz", "ok", "other")], [("other", "ok")]),
                ([("result", "zz", "12:30", "get_time")], [("get_time", "12:30")]),
                # the call with the same id says it better
                ([("calls", CALLS), ("result", "c", "sunny", "other")], [("get_weather", "sunny")]),
                # and one that is no name at all counts as none
                ([("result", "zz", "12:30", 7)], [("tool", "12:30")]),
                ([("result", "zz", "12:30", "")], [("tool", "12:30")])):
            self.check(turns, want, ("chat",))

    def test_without_ids_the_order_decides(self):
        bare = [(None, n) for _, n in CALLS]
        self.check([("calls", bare), *(("result", None, BODY[i]) for i in "abc")],
                   [("read_mail", "2 new mails"), ("get_time", "12:30"), ("get_weather", "sunny")], ("chat", "responses"))
        self.check([("calls", bare), ("result", None, BODY["a"])], [("read_mail", "2 new mails")], ("chat", "responses"))

    def test_two_calls_with_one_id(self):
        same = [("a", "read_mail"), ("a", "get_time")]
        self.check([("calls", same), ("result", "a", "1"), ("result", "a", "2")], [("read_mail", "1"), ("get_time", "2")])

    def test_no_private_key_is_left(self):
        for name, api in APIS.items():
            for m in api([("user", "go"), ("calls", CALLS), result("c"), ("user", "x"), result("a")]):
                with self.subTest(api=name, role=m["role"]):
                    self.assertFalse([k for k in m if k.startswith("_") and k != frontend.LATE])
                    self.assertFalse([k for c in m.get("tool_calls") or [] for k in c if k != "function"])

    def test_gemma_reads_the_same_names(self):
        for name, api in APIS.items():
            with self.subTest(api=name):
                text = Gemma4().template(source("gemma4")).render(api([("user", "go"), ("calls", CALLS), result("b"), result("c")]))
                self.assertEqual(re.findall(r"response:(\w+)\{value:<\|\"\|>(.*?)<", text), [("get_time", "12:30"), ("get_weather", "sunny")])


class Order(unittest.TestCase):
    """Responses sorts results by their calls; four of the five models read no tool name, only the order."""

    def check(self, items, want):
        out = [{"role": "user", "content": "go"}]
        for item in items.split():
            kind, _, i = item.partition(":")
            out.append({"call": {"type": "function_call", "call_id": i, "name": f"tool_{i}", "arguments": "{}"},
                        "result": {"type": "function_call_output", "call_id": i, "output": f"of {i}"},
                        "think": {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "hm"}]},
                        "say": {"type": "message", "role": "assistant", "content": "I look."},
                        "user": {"type": "message", "role": "user", "content": "wait"},
                        "system": {"type": "message", "role": "system", "content": "note"}}[kind])
        with self.subTest(items=items):
            messages = input_messages({"input": out}, True)
            self.assertEqual("".join(m["content"][3:] for m in messages if m["role"] == "tool"), want)

    def test_thinking_or_text_between_the_calls_of_one_turn(self):
        for between in ("think", "say", "think say", "say think"):
            for results in ("result:a result:b", "result:b result:a"):
                self.check(f"call:a {between} call:b {results}", "ab")
        self.check("think call:a think call:b call:c think call:d result:d result:b result:c result:a", "abcd")
        self.check("call:a think call:b result:zz result:b result:a", "abzz")

    def test_a_result_that_comes_a_round_late_stands_where_its_call_does(self):
        self.check("call:a call:b result:a think call:c result:b result:c", "abc")
        self.check("call:a call:b result:a think call:c result:c result:b", "abc")

    def test_what_a_message_parts_keeps_its_order(self):
        for role in ("user", "system"):
            self.check(f"call:a think call:b {role} result:b result:a", "ba")
            self.check(f"call:a call:b result:b {role} call:c call:d result:a result:d result:c", "bcda")

    def test_ids_counted_anew_in_every_round(self):
        self.check("call:a call:b result:a result:b think call:b call:a result:a result:b", "abba")


DIALECTS = {"museglimmer": lambda: MuseGlimmer().template(source("museglimmer")),
            "qwen": lambda: Qwen().template(source("qwen35")), "qwen4": lambda: Qwen4().template(""),
            "nemotronh": lambda: NemotronH().template(source("nemotronh")), "mistral5": lambda: Mistral5().template("")}


def made_up(rng, whole=True):
    """A conversation of a few tool rounds; `whole`: every call has its result, else some have none or come apart."""
    turns, count = [("system", "Be brief.")] if rng.random() < 0.5 else [], 0
    for _ in range(rng.randint(1, 3)):
        turns.append(("user", f"question {rng.randint(0, 99)}"))
        for _ in range(rng.randint(1, 2)):
            calls = [(f"id{(count := count + 1)}", rng.choice(["read_mail", "get_time", "get_weather"])) for _ in range(rng.randint(1, 4))]
            results = [("result", i, f"{n} said {rng.randint(0, 99)}") for i, n in calls]
            if rng.random() < 0.4:
                rng.shuffle(results)
            if not whole:
                results = results[rng.randint(0, 1):]
                if len(results) > 1 and rng.random() < 0.5:
                    results.insert(1, ("user", "go on"))
            turns += [("calls", calls), *results]
    return turns


class Prompts(unittest.TestCase):
    def test_a_whole_set_of_results_brings_its_text_and_nothing_else(self):
        """The templates get what they got before the names existed: role and content, in the order of the calls."""
        rng = random.Random(4)
        for _ in range(60):
            turns = made_up(rng)
            for name, api in APIS.items():
                messages = api(turns)
                asked = [n for t in turns if t[0] == "calls" for _, n in t[1]]
                with self.subTest(api=name):
                    self.assertTrue(all(set(m) == {"role", "content"} for m in messages if m["role"] == "tool"))
                    self.assertEqual([m["content"].split(" said")[0] for m in messages if m["role"] == "tool"], asked)

    def test_only_muse_writes_the_name(self):
        rng = random.Random(5)
        templates = {name: make() for name, make in DIALECTS.items()}
        named = 0
        for _ in range(40):
            messages = chat(made_up(rng, whole=False))
            bare = [{k: v for k, v in m.items() if m["role"] != "tool" or k != "name"} for m in messages]
            named += messages != bare
            for name, template in templates.items():
                with self.subTest(dialect=name):
                    text, plain = (template.render(m) for m in (messages, bare))
                    if name == "museglimmer":
                        self.assertEqual([(n, t.split(" said")[0]) for n, _, t in SHOWN.findall(text)],
                                         [(t.split(" said")[0],) * 2 for _, _, t in SHOWN.findall(text)])
                    else:
                        self.assertEqual(text, plain)
        self.assertGreater(named, 10)


if __name__ == "__main__":
    unittest.main()
