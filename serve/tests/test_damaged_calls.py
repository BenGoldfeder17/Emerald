"""A tool call with a tag left out or a tag quoted in a value: the client gets the same arguments streamed and in one piece,
and they are the ones the model meant wherever the text says which. Both readers of `<function=...>` calls: tags as control
tokens (Qwen4) and as plain text (Cascade-3). No engine, no pack."""
import contextlib
import io
import itertools
import json
import random
import unittest
import unittest.mock
import urllib.request

from serve import tool_calls
from serve.frontend import OutputParser
from serve.handler import serve
from serve.models.nemotronh import NemotronH, NemotronHParser
from serve.models.qwen4 import MARK, Qwen4, Qwen4Parser
from serve.service import Service
from serve.tests.test_cut_tool_calls import TEMPLATE, Engine, Tok, qwen_call, reply

PROPS = {"path": {"type": "string"}, "content": {"type": "string"}, "note": {"type": ["string", "null"]},
         "mode": {"type": "integer"}, "tags": {"type": "array"}}
TOOLS = [{"name": "write", "parameters": {"type": "object", "properties": PROPS, "required": ["path", "content"]}},
         {"name": "now", "parameters": {"type": "object", "properties": {}}}]
PARSERS = (Qwen4Parser, OutputParser)
NOW = "[call]\n<function=now>\n</function>\n[/call]"


def param(name, value):
    return f"<parameter={name}>\n{value}\n</parameter>\n"


def write(*params):
    """A call of `write` from its parameters' text. [call] and [/call] are its own tags; `<tool_call>` in a value is text."""
    return "[call]\n<function=write>\n" + "".join(params) + "</function>\n[/call]"


def spell(text, cls):
    """`text` as the parser gets it: the reply's own tags as marks for Qwen4, everything as plain text for the other one."""
    for own, tag in (("[call]", "<tool_call>"), ("[/call]", "</tool_call>"), ("[/think]", "</think>")):
        text = text.replace(own, MARK[tag] if cls is Qwen4Parser else tag)
    return text


def read(cls, text, stream, step, thinking=False, capped=False, tools=TOOLS):
    """([(name, arguments)], answer, thinking, the streamed arguments' text of every call that was announced)"""
    text = spell(text, cls)
    parser = cls(thinking=thinking, tools=tools, stream_tools=stream)
    events = [e for i in range(0, len(text), step) for e in parser.feed(text[i:i + step])] + parser.finish(capped=capped)
    sent = {}
    for e in events:
        if e.kind == "tool_args":
            sent[e.call.id] = sent.get(e.call.id, "") + e.text
    calls = [e.call for e in events if e.kind == "tool_call"]
    for call in calls:
        if stream:
            assert json.loads(sent[call.id]) == call.arguments, (sent[call.id], call.arguments)
    return ([(c.name, c.arguments) for c in calls], "".join(e.text for e in events if e.kind == "content"),
            "".join(e.text for e in events if e.kind == "reasoning"), list(sent.values()))


class DamagedCalls(unittest.TestCase):
    def check(self, text, calls, content="", thought="", thinking=False, capped=False, parsers=PARSERS, unfinished=0):
        """`unfinished`: calls that are announced while streaming and never finished."""
        for cls in parsers:
            for stream in (True, False):
                for step in (1, 2, 7, 40, 10**6):
                    with self.subTest(parser=cls.__name__, stream=stream, step=step):
                        got, answer, reasoning, sent = read(cls, text, stream, step, thinking, capped)
                        self.assertEqual(got, calls)
                        self.assertEqual(answer.strip(), content)
                        self.assertEqual(reasoning.strip(), thought)
                        if stream:
                            self.assertEqual(len(sent), len(calls) + unfinished)

    def test_a_missing_parameter_end(self):
        whole = write(param("path", "a.py"), param("content", "x = 1\n\ny = 2"))
        want = ("write", {"path": "a.py", "content": "x = 1\n\ny = 2"})
        cut = whole.replace("y = 2\n</parameter>\n", "y = 2\n")
        self.check(whole, [want])
        self.check(cut, [want])
        self.check(cut + "\n" + NOW, [want, ("now", {})])
        self.check("plan\n" + cut, [want], thought="plan", thinking=True)
        self.check("plan\n" + cut + "\n[/think]Written.", [want], "Written.", "plan", thinking=True)

    def test_a_missing_function_end_or_call_end(self):
        whole = write(param("path", "a.py"), param("content", "x = 1"))
        want = ("write", {"path": "a.py", "content": "x = 1"})
        for tag in ("</function>\n", "\n[/call]"):
            cut = whole.replace(tag, "")
            with self.subTest(left_out=tag):
                self.check(cut, [want])
                self.check(cut + "\n" + NOW, [want, ("now", {})])
                self.check("plan\n" + cut, [want], thought="plan", thinking=True)
                self.check("plan\n" + cut + "\n[/think]Done.", [want], "Done.", "plan", thinking=True)
        # text behind a call without its end is still the reply's text
        self.check(whole.replace("\n[/call]", "\nDone."), [want], "Done.")

    def test_a_call_the_thinking_broke_off_is_no_call(self):
        """The thinking ends right behind a call's header: nothing was asked for, and the answer behind it is the reply."""
        head, parsers = "[call]\n<function=write>", (Qwen4Parser, NemotronHParser)
        whole = write(param("path", "a.py"), param("content", "x = 1"))
        want = ("write", {"path": "a.py", "content": "x = 1"})
        for broken in (head, head + "\n", head + "\n<parameter", head + "\n</funct", head + "\nno, I ask first.", head[:-3], head + "\n" + head):
            with self.subTest(broken=broken):
                for cls in parsers:
                    thought = ("plan\n" + spell(broken, cls)).strip()
                    if cls is Qwen4Parser:
                        thought = thought.replace(MARK["<tool_call>"], "<tool_call>")
                    with self.subTest(parser=cls.__name__):
                        self.check("plan\n" + broken + "[/think]\n\nDone.", [], "Done.", thought, thinking=True, parsers=(cls,))
                        self.check("plan\n" + broken + "[/think]", [], "", thought, thinking=True, parsers=(cls,))
                        self.check("plan\n" + broken + "[/think]\n\n" + whole, [want], "", thought, thinking=True, parsers=(cls,))
                        # whole calls beside it stay calls
                        self.check("plan\n" + broken + "\n" + whole + "\n[/think]Done.", [want], "Done.", thought, thinking=True,
                                   parsers=(cls,))
                        got, answer, _, sent = read(cls, "plan\n" + whole + "\n" + broken + "\n[/think]Done.", True, 3, True)
                        self.assertEqual((got, answer.strip(), len(sent)), ([want], "Done.", 1))
        # a call without arguments has its close, or at least its </function>
        for end in ("</function>\n[/call]", "[/call]", "</function>\n"):
            with self.subTest(end=end):
                self.check("plan\n[call]\n<function=now>\n" + end + "[/think]Done.", [("now", {})], "Done.", "plan", thinking=True,
                           parsers=parsers)

    def test_a_missing_end_that_swallowed_the_next_parameter(self):
        # a number, a list: no JSON value holds the line of the next parameter, required or not
        self.check(write("<parameter=mode>\n3\n", "<parameter=tags>\n[\"a\"]\n", param("note", "n"), param("path", "a.py"),
                         param("content", "x")),
                   [("write", {"mode": 3, "tags": ["a"], "note": "n", "path": "a.py", "content": "x"})])
        # a text: the line is the next parameter when the tool requires it and the call has it nowhere else
        self.check(write("<parameter=path>\na.py\n", param("content", "x = 1")),
                   [("write", {"path": "a.py", "content": "x = 1"})])
        # ... and text of the file when it has: this value shows how a call is written
        text = "a call holds\n<parameter=content>\nand its text"
        self.check(write(param("path", text), param("content", "x")), [("write", {"path": text, "content": "x"})])
        self.check(write(param("path", "a.py"), param("content", text)), [("write", {"path": "a.py", "content": text})])
        # ... or when the tool only takes it, also where the text begins with the line
        for text in ("<parameter=mode>\n3", "3\n<parameter=mode>\n3"):
            self.check(write(param("content", text), param("path", "a.py")), [("write", {"content": text, "path": "a.py"})])

    def test_a_missing_parameter_name(self):
        # its value has no name: it is dropped, and the parameters behind it arrive
        for head in ("", param("mode", 3)):
            want = {"mode": 3} if head else {}
            self.check(write(head, "a.py\n</parameter>\n", param("content", "x"), param("path", "b.py")),
                       [("write", {**want, "content": "x", "path": "b.py"})])

    def test_an_unclosed_value_is_read_as_its_type(self):
        self.check(write(param("path", "a.py"), param("content", "x"), "<parameter=tags>\n[\"a\", \"b\"]\n"),
                   [("write", {"path": "a.py", "content": "x", "tags": ["a", "b"]})])
        self.check(write(param("path", "a.py"), param("content", "x"), "<parameter=note>\nnull\n"),
                   [("write", {"path": "a.py", "content": "x", "note": None})])

    def test_a_call_token_opens_the_next_call_without_any_end(self):
        # as a control token the next opening is no text of the file; in plain text it may be
        two = write(param("path", "a.py"), param("content", "x")).replace("</function>\n[/call]", "") + NOW
        self.check(two, [("write", {"path": "a.py", "content": "x"}), ("now", {})], parsers=(Qwen4Parser,))

    def test_an_opening_tag_written_twice(self):
        """Qwen4 at temperature 0: "I'll check the current weather in Lisbon for you.[call]\\n[call]\\n<function=". The text up to the first
        close was read as one block and no call: it was written again behind a stray tag, and lost when another call followed."""
        one, two = write(param("path", "a"), param("content", "x")), write(param("path", "b"), param("content", "y"))
        a, b = ("write", {"path": "a", "content": "x"}), ("write", {"path": "b", "content": "y"})
        for again in ("[call]\n", "[call]", "[call]\n\n", "[call]\n[call]\n"):
            with self.subTest(again=again):
                self.check(again + one, [a])
                self.check("I look." + again + one, [a], "I look.")
                self.check("I look.\n\n" + again + one + "\n" + two, [a, b], "I look.")
                self.check(one + "\n" + again + two + "\n" + again + NOW, [a, b, ("now", {})])
                self.check(again + one.replace("\n[/call]", ""), [a])
                self.check("plan\n" + again + one, [a], thought="plan", thinking=True)
                self.check("plan\n" + again + one + "\n" + two + "[/think]Done.", [a, b], "Done.", "plan", thinking=True)

    def test_an_opening_tag_written_twice_behind_a_call_without_its_ends(self):
        """The next call is no part of the one before it, as when its tag stands there once. (With both ends left out, plain text may
        be a value that shows a call: Cascade-3's reader keeps it one, whatever the number of tags.)"""
        one, two = write(param("path", "a"), param("content", "x")), write(param("path", "b"), param("content", "y"))
        a, b = ("write", {"path": "a", "content": "x"}), ("write", {"path": "b", "content": "y"})
        for left_out, parsers in (("</function>\n[/call]", (Qwen4Parser,)), ("\n[/call]", PARSERS), ("</parameter>\n", PARSERS)):
            for again in ("[call]\n", "[call]", "[call]\n[call]\n"):
                with self.subTest(left_out=left_out, again=again):
                    self.assertTrue(one.count(left_out))
                    text = "".join(one.rsplit(left_out, 1)) + "\n" + again
                    self.check(text + two, [a, b], parsers=parsers)
                    self.check(text + NOW + "\n" + two, [a, ("now", {}), b], parsers=parsers)
                    self.check("plan\n" + text + two + "[/think]Done.", [a, b], "Done.", "plan", thinking=True, parsers=parsers)
        # a file that shows an opening tag twice stays one value
        shown = "A model wrote:\n<tool_call>\n<tool_call>\n<function=write>\n<parameter=path>\nq\n</parameter>\n</function>\n</tool_call>\nand went on."
        self.check(write(param("path", "a"), param("content", shown)) + "\n" + two, [("write", {"path": "a", "content": shown}), b])

    def test_an_opening_tag_written_twice_in_the_thinking(self):
        """The thinking keeps or drops a call the same way whether its tag stands there once or twice."""
        one, two = write(param("path", "a"), param("content", "x")), write(param("path", "b"), param("content", "y"))
        a, b = ("write", {"path": "a", "content": "x"}), ("write", {"path": "b", "content": "y"})
        cut = "<function=write>\n" + param("path", "a") + "</function>\n"               # the call's close left out
        for cls in (Qwen4Parser, NemotronHParser):
            for again in ("[call]\n", "[call]", "[call]\n[call]\n"):
                with self.subTest(parser=cls.__name__, again=again):
                    self.check("plan\n" + one + "\n" + again + two, [a, b], thought="plan", thinking=True, parsers=(cls,))
                    self.check("plan\n" + one + "\n" + again + two + "\n[/think]Done.", [a, b], "Done.", "plan", thinking=True, parsers=(cls,))
                    # the thinking goes on behind the call, so it only considered it; the answer and its call stay the reply's
                    for behind in ("No, I ask.\n[/think]Which folder?", "No, I ask.\n[/think]Which folder?\n" + two):
                        for stream, step in ((True, 1), (True, 9), (False, 10**6)):
                            got, answer, thought, _ = read(cls, "plan\n" + again + "[call]\n" + cut + behind, stream, step, True)
                            self.assertEqual((got, answer.strip()), ([b] if behind.endswith(two) else [], "Which folder?"))
                            self.assertTrue(thought.startswith("plan") and thought.rstrip().endswith("No, I ask."), thought)

    def test_the_token_cap_behind_an_opening_tag_written_twice(self):
        for tail in ("[call]\n[call]", "[call]\n[call]\n<func", "[call]\n[ca"):
            tail = tail if not tail.endswith("[ca") else tail[:-3] + "<tool_c"
            self.check("ok" + tail, [], "ok", capped=True, parsers=(OutputParser, NemotronHParser))
        self.check("ok[call]\n[call]", [], "ok", capped=True, parsers=(Qwen4Parser,))

    def test_a_model_that_loops_on_the_opening_tag(self):
        """Its text goes out while it is written, and reading it takes no longer than reading other text."""
        parser, shown = NemotronHParser(thinking=False, tools=TOOLS, stream_tools=True), 0
        for _ in range(3000):
            shown += sum(len(e.text or "") for e in parser.feed("<tool_call>\n"))
        self.assertGreater(shown, 2900 * 12)

    def test_opening_tags_without_a_call_are_text(self):
        # control tokens: the tag twice is the tag once; plain text is sent as written
        for cls, tags in ((Qwen4Parser, "<tool_call>"), (OutputParser, "<tool_call>\n<tool_call>")):
            self.check("I look.[call]\n[call]\nNo.", [], f"I look.{tags}\nNo.", parsers=(cls,))

    def test_a_call_without_a_function_is_text(self):
        for stream in (True, False):
            got, answer, _, sent = read(Qwen4Parser, "[call]\n<parameter=path>\nsee <function=now>\n</parameter>\n[/call]", stream, 3)
            self.assertEqual((got, sent), ([], []))
            self.assertIn("see <function=now>", answer)

    def test_the_token_cap(self):
        """The cap ended the reply: a call is whole only when its own tags say so."""
        whole = write(param("path", "a.py"), param("content", "x = 1"))
        want = ("write", {"path": "a.py", "content": "x = 1"})
        self.check(whole, [want], capped=True)
        self.check(whole.replace("\n[/call]", ""), [want], capped=True)
        self.check(whole.replace("[/call]", "</tool_c"), [want], capped=True, parsers=(OutputParser,))
        # `</function>` may be the text of the file here, and so may a whole end in plain text
        cut = "[call]\n<function=write>\n<parameter=path>\na.py\n</parameter>\n<parameter=content>\nx\n</function>"
        self.check(cut, [], capped=True, unfinished=1)
        self.check(cut + "\n[/call]", [], capped=True, unfinished=1, parsers=(OutputParser,))
        self.check(cut, [("write", {"path": "a.py", "content": "x"})])

    def test_a_reply_that_ends_inside_a_value_is_no_call(self):
        # the text quotes the end of a call and stops: a call now would write half a file
        for stream in (True, False):
            for step in (1, 7, 10**6):
                got, _, _, sent = read(OutputParser, "[call]\n<function=write>\n<parameter=content>\nends in </function>\n"
                                       "</tool_call> as usual, and", stream, step)
                self.assertEqual(got, [])
                self.assertFalse(sent and sent[0].endswith("}"))

    def test_values_that_quote_tags_arrive_whole(self):
        quoted = "<tool_call>\n<function=write>\n<parameter=path>\nq\n</parameter>\n</function>\n</tool_call>"
        for value in ("</function>", "text\n</function>\n</tool_call> is the end", quoted, quoted + "\n" + quoted,
                      quoted + "\n</think>", "<tool_call>\n<function=now>\n</function>\n</tool_call>\n</think>",
                      "ends in </function></tool_call>.\n" + quoted + "\n</think>", "</function>\n" + quoted, "</parameter>\n" + quoted,
                      "x\n</parameter>\n</think>", "<parameter=path>\ny", "<tool_call>", "</tool_call> more"):
            calls = [("write", {"path": "a.py", "content": value}), ("now", {})]
            with self.subTest(value=value):
                self.check(write(param("path", "a.py"), param("content", value)) + "\n" + NOW, calls)
                self.check("plan\n" + write(param("content", value), param("path", "a.py")) + "\n" + NOW,
                           [("write", {"content": value, "path": "a.py"}), ("now", {})], thought="plan", thinking=True)

    def test_values_with_a_call_end_and_a_next_call_or_thinking_end_arrive_whole(self):
        """The value's own `</parameter>` stands behind them, so it is no value left unclosed (1.3.0 read them right)."""
        def quoted(name, body="..."):
            return f"<tool_call>\n<function={name}>\n{body}\n</function>\n</tool_call>"
        gap = "</function>\n</tool_call>\n<tool_call>\n<function="
        for value in ("# Calls\n\n" + quoted("NAME") + "\n" + quoted("NAME") + "\n\nEnd.",
                      quoted("write") + "\n" + quoted("now") + "\nEnd.", "<think>\nplan\n" + quoted("NAME") + "\n</think>\nanswer",
                      quoted("{{ name }}", "{{ args }}") + "\n" + quoted("{{ name }}", "{{ args }}") + "\nrest",
                      "goes on with\n" + gap + "read>\nand so on.\nlast line", gap + "write>", gap + "now>\n</function>\nlast line",
                      quoted("now", "<parameter=path>x</parameter> \n... ") + "\n" + quoted("now") + "\nlast line",
                      "A = '<tool_call>\\n<function='\nB = '''\n" + gap[:23] + "'''\nX = B + '''\n<tool_call>\n<function=''' + name",
                      '<tool_call>\n{"name": "x"}\n</tool_call></think>\nlast', "import re\nEND = re.compile('</tool_call></think>')\nprint(END)\n",
                      "it ends like this:\n</function>\n</tool_call>\n</think>\nThen the answer.\nlast line", "</tool_call>\n</think>"):
            for params in ({"path": "a.py", "content": value}, {"content": value, "path": "a.py"}):
                call, want = write(*(param(k, v) for k, v in params.items())), [("write", params)]
                with self.subTest(value=value, first=next(iter(params))):
                    self.check(call, want)
                    self.check(call + "\n" + NOW, want + [("now", {})])
                    self.check("plan\n[/think]" + call, want, thought="plan", thinking=True)
                    self.check("plan\n" + call, want, thought="plan", thinking=True)
                    self.check("plan\n" + call + "\n[/think]Done.", want, "Done.", "plan", thinking=True)

    def test_raw_replies_of_cascade3_that_quote_a_call_end(self):
        """What the model wrote on 25 December 2026 (temperature 0, the grammar on); every call is whole."""
        text = {"type": "string"}
        tools = [{"name": n, "parameters": {"type": "object", "properties": {p: text for p in ps}, "required": list(ps)}}
                 for n, ps in (("edit_file", ("path", "old_text", "new_text")), ("write_file", ("path", "content")))]
        for name, args in (
                ("edit_file", {"path": "docs/tools.md", "old_text": "</function>\n</tool_call>\n<tool_call>\n<function=read_file>",
                               "new_text": "</function>\n</tool_call>"}),
                ("write_file", {"path": "end.py", "content": "import re\nEND = re.compile('</tool_call></think>')\nprint(END.pattern)\n"}),
                ("write_file", {"path": "notes.md", "content": "A reply that thinks ends like this:\n</function>\n</tool_call>\n"
                                "</think>\nThen the answer follows.\nLast line of the notes.\n"})):
            reply = f"I do it.</think>\n<tool_call>\n<function={name}>\n" + "".join(param(k, v) for k, v in args.items())
            for held in (False, True):
                for stream in (True, False):
                    for step in (1, 3, 10**6):
                        with self.subTest(file=args["path"], held=held, stream=stream, step=step), \
                                unittest.mock.patch.object(NemotronHParser, "calls_guarded", held):
                            got, answer, _, _ = read(NemotronHParser, reply + "</function>\n</tool_call>\n", stream, step, True, tools=tools)
                            self.assertEqual((got, answer), ([(name, args)], ""))

    def test_a_call_the_grammar_holds_has_all_its_tags(self):
        """A file that ends in the middle of a call of an offered tool reads like a value left unclosed and a next call.
        Where the grammar holds the call no tag is left out, so it is the file."""
        value = "tail\n</function>\n</tool_call>\n<tool_call>\n<function=write>\n<parameter=content>\nx"
        text = "ok[/think]" + write(param("path", "a.py"), param("content", value))
        for held, calls in ((True, [("write", {"path": "a.py", "content": value})]),
                            (False, [("write", {"path": "a.py", "content": "tail"}), ("write", {"content": "x"})])):
            tools = [{"name": "write", "parameters": {"type": "object", "properties": PROPS, "required": []}}]
            for stream in (True, False):
                with self.subTest(held=held, stream=stream), unittest.mock.patch.object(OutputParser, "calls_guarded", held):
                    self.assertEqual(read(OutputParser, spell(text, OutputParser), stream, 5, True, tools=tools)[0], calls)

    def test_a_quotation_the_token_cap_cuts_is_no_call(self):
        for behind in ("\n<tool_call>\n<function=write>\n<parameter=path>\nb", "\n</think>\nmore of the file"):
            text = "plan\n[call]\n<function=write>\n" + param("path", "a.py") + "<parameter=content>\nx\n</function>\n</tool_call>" + behind
            for stream in (True, False):
                with self.subTest(behind=behind, stream=stream):
                    self.assertEqual(read(OutputParser, spell(text, OutputParser), stream, 5, True, capped=True)[0], [])

    def test_tags_in_the_strings_of_a_list_end_nothing(self):
        for text in ("s = '<parameter=a>1</parameter><parameter=b>2</parameter>'", "END = '</tool_call></think>'", "a \"</function>\" b",
                     "s = '<tool_call><function=now><parameter=a>1</parameter></function></tool_call>'", "\\</parameter>\\",
                     "x\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=now>\n</function>\n</tool_call>\n"):
            for tags in ([text], [text, "z"], ["a", {"old": text, "new": [text]}]):
                with self.subTest(tags=tags):
                    want = [("write", {"tags": tags, "path": "a.py", "content": "x"}), ("now", {})]
                    for value in (json.dumps(tags), json.dumps(tags, indent=2)):
                        self.check(write(param("tags", value), param("path", "a.py"), param("content", "x")) + "\n" + NOW, want)
                        self.check("plan\n" + write(f"<parameter=tags>\n{value}\n", param("path", "a.py"), param("content", "x"))
                                   + "\n" + NOW, want, thought="plan", thinking=True)         # its own end left out

    def test_a_parameter_that_names_no_text_type_takes_text_that_begins_like_json(self):
        """Nothing holds such a value to JSON inside the thinking: a tag in its text ends it no more than in any other text."""
        text = {"type": "string"}
        for schema in ({}, {"description": "the new value"}, {"oneOf": [text, {"type": "array", "items": text}]},
                       {"anyOf": [text, {"type": "object", "properties": {"k": text}}]}):
            tools = [{"name": "write", "parameters": {"type": "object", "properties": {**PROPS, "any": schema}, "required": ["path"]}}, TOOLS[1]]

            def reads(call, args):
                for cls in PARSERS:
                    for thinking, reply in ((True, "plan\n" + call + "\n" + NOW + "\n[/think]Done."), (False, call + "\n" + NOW)):
                        for stream in (True, False):
                            for step in (1, 4, 10**6):
                                with self.subTest(schema=schema, call=call, parser=cls.__name__, thinking=thinking, stream=stream, step=step):
                                    self.assertEqual(read(cls, reply, stream, step, thinking, tools=tools)[0], [("write", args), ("now", {})])
            for value in ("<parameter=city>\nParis\n</parameter>\nis how an argument looks.", "3 </function> tags are missing",
                          "[1] </parameter> \nand [2]", "12 </tool_call> x", "</function>\n</tool_call>\n<tool_call>\n<function=now>\nrest",
                          "3\n<parameter=city>\nParis"):
                reads(write(param("path", "a.py"), param("any", value)), {"path": "a.py", "any": value})
                reads(write(param("any", value), param("path", "a.py")), {"any": value, "path": "a.py"})
            for value in ({"k": "</parameter> </function>"}, {"k": "a \"b\" </think>"}):        # JSON is still JSON
                reads(write(param("any", json.dumps(value)), param("path", "a.py")), {"any": value, "path": "a.py"})
                # ... also without its own end, before a parameter that the tool requires, one that it only takes, and the call's end
                cut = f"<parameter=any>\n{json.dumps(value)}\n"
                reads(write(cut, param("path", "a.py")), {"any": value, "path": "a.py"})
                reads(write(param("path", "a.py"), cut, param("mode", 3)), {"path": "a.py", "any": value, "mode": 3})
                reads(write(param("path", "a.py"), cut), {"path": "a.py", "any": value})

    def test_a_list_is_read_once_however_many_tags_it_holds(self):
        """1.3.1's first form parsed all the text again for each `</parameter>` in it, at each new one."""
        tags, whole, parsed = [f"<parameter name='p{i}'>{i}</parameter>" for i in range(60)], tool_calls._whole_json, []

        def counted(value):                     # counts only: keeps no text
            parsed.append(1)
            return whole(value)
        for cls in PARSERS:
            text = spell(write(param("tags", json.dumps(tags)), param("path", "a.py"), param("content", "x")), cls)
            parsed.clear()
            with self.subTest(parser=cls.__name__), unittest.mock.patch.object(tool_calls, "_whole_json", counted):
                self.assertEqual(read(cls, text, True, 4)[0], [("write", {"tags": tags, "path": "a.py", "content": "x"})])
                self.assertLess(len(parsed), 12)

    def test_the_calls_a_text_quotes_are_counted_in_one_pass(self):
        """1.3.1's first form counted them from the start of the value again for each quoted tag: a file with 200 quoted
        calls cost seconds inside Cascade-3's thinking."""
        class Counted:
            def __init__(self, pattern):
                self.pattern, self.found = pattern, 0

            def finditer(self, *args):
                for m in self.pattern.finditer(*args):
                    self.found += 1
                    yield m

            def findall(self, *args):
                return self.pattern.findall(*args)
        calls = 60
        for body in ("...", "<parameter=path>\nx\n</parameter> \n."):
            content = f"<tool_call>\n<function=write>\n{body}\n</function>\n</tool_call>\n" * calls + "last line"
            text = "plan\n" + spell(write(param("path", "a.py"), param("content", content)) + "\n[/think]Done.", OutputParser)
            for name in ("_QUOTED_OPEN", "_QUOTED_CALL"):
                counted = Counted(getattr(tool_calls, name))
                with self.subTest(body=body, pattern=name), unittest.mock.patch.object(tool_calls, name, counted):
                    self.assertEqual(read(OutputParser, text, True, 10**6, True)[0], [("write", {"path": "a.py", "content": content})])
                    self.assertLess(counted.found, 12 * calls)

    def test_a_call_on_one_line_in_single_characters(self):
        """The end of a call is noticed however its tags are cut: early in the reply too, where little text is kept."""
        for value in ("a", "a "):
            text = f"<tool_call><function=write><parameter=path>{value}</function></tool_call></think> b"
            for stream in (True, False):
                for step in (1, 2, 3, 10**6):
                    with self.subTest(value=value, stream=stream, step=step):
                        got, answer, _, _ = read(OutputParser, text, stream, step, True)
                        self.assertEqual((got, answer.strip()), ([("write", {"path": value})], "b"))

    def test_a_call_is_finished_when_its_end_arrives(self):
        """Not at the next text and not at the end of the reply. In plain text only a value of free text waits: a whole
        end can stand in it, and the output behind it tells."""
        for cls in PARSERS:
            for body in (NOW, write(param("path", "a.py"), param("mode", 3)), write(param("path", "a.py"), param("content", "x"))):
                text = spell(body, cls)
                for stream in (True, False):
                    parser = cls(thinking=False, tools=TOOLS, stream_tools=stream)
                    before = [e.kind for ch in text[:-1] for e in parser.feed(ch)]
                    last = [e.kind for e in parser.feed(text[-1])]
                    waits = cls is OutputParser and "content" in body
                    with self.subTest(parser=cls.__name__, body=body, stream=stream):
                        self.assertNotIn("tool_call", before)
                        self.assertEqual("tool_call" in last, not waits)

    def test_the_blanks_before_a_call_do_not_depend_on_the_pieces(self):
        for before, shown in (("  ", "  "), ("Look.\n    ", "Look.\n    "), ("Look. \n", "Look. "), ("\n\n", ""), ("- a\n \n  ", "- a\n \n  ")):
            for stream, step in itertools.product((True, False), (1, 2, 3, 5, 10**6)):
                with self.subTest(before=before, stream=stream, step=step):
                    got, answer, _, _ = read(OutputParser, before + NOW + "\n  " + NOW + "\nDone.", stream, step)
                    self.assertEqual((got, answer), ([("now", {})] * 2, shown + "  Done."))

    def test_made_up_replies_with_lines_left_out(self):
        """One line in ten left out, and in every third reply a tag too many: whatever is left, both ways of asking read
        it alike (read() compares the streamed arguments with the finished call's). A call whose end token came is
        finished."""
        extra = ("</function>", "</parameter>", "<parameter=path>", "<tool_call>", "[call]", "</tool_call>", "<function=now>")
        values = {"path": "a.py", "content": "x = 1\n\ny = '\u00e9\"'", "mode": "3", "tags": '["a", "b"]', "note": "null"}
        for seed in range(700):
            r = random.Random(seed)
            lines = []
            for _ in range(r.randint(1, 2)):
                if r.random() < 0.3:
                    lines += NOW.split("\n")
                else:
                    lines += write(*(param(k, values[k]) for k in r.sample(list(values), r.randint(1, 5)))).split("\n")
            lines = [x for x in lines if r.random() > 0.1]
            if seed % 3 == 0:
                lines.insert(r.randint(0, len(lines)), r.choice(extra))
            text = "\n".join(lines)
            for cls in PARSERS:
                with self.subTest(seed=seed, parser=cls.__name__):
                    streamed = read(cls, text, True, r.choice((1, 3, 8, 50)))
                    whole = read(cls, text, False, r.choice((1, 3, 8, 50)))
                    self.assertEqual(streamed[0], whole[0])
                    if cls is Qwen4Parser and seed % 3 and "[/call]" in text[text.rfind("[call]"):]:
                        self.assertEqual(len(streamed[3]), len(streamed[0]))


class ThreeApis(unittest.TestCase):
    """The same reply through the three chat APIs, streamed and whole: one call, the same arguments, a call's finish."""
    HEAD = "<tool_call>\n<function=write>\n<parameter=path>\na.py\n</parameter>\n<parameter=content>\nx = 1\n"
    REPLIES = {"no </tool_call>": "ok</think>" + HEAD + "</parameter>\n</function>",
               "no </parameter>": "ok</think>" + HEAD + "</function>\n</tool_call>",
               "no </parameter>, in the thinking": "ok\n" + HEAD + "</function>\n</tool_call>"}

    PATHS = {"chat": "/v1/chat/completions", "messages": "/v1/messages", "responses": "/v1/responses"}

    def ask(self, base, api, stream, tool):
        """(the finish, the arguments' text of every call) a client gets."""
        user = [{"role": "user", "content": "go"}]
        body = {"model": "m", "stream": stream, "max_tokens": 2000, "messages": user, "reasoning_budget_tokens": -1}
        if api == "chat":
            body["tools"] = [{"type": "function", "function": tool}]
        elif api == "messages":
            body["tools"] = [{"name": tool["name"], "input_schema": tool["parameters"]}]
        else:
            body = {"model": "m", "stream": stream, "input": "go", "tools": [{"type": "function", **tool}], "reasoning_budget_tokens": -1}
        request = urllib.request.Request(base + self.PATHS[api], json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=20) as r:
            raw = r.read().decode()
        out = json.loads(raw) if not stream else [json.loads(x[6:]) for x in raw.split("\n") if x.startswith("data: {")]
        if api == "responses":
            out = out[-1]["response"] if stream else out
            return out["status"], [o["arguments"] for o in out["output"] if o["type"] == "function_call"]
        if api == "chat":
            if not stream:
                out = out["choices"][0]
                return out["finish_reason"], [c["function"]["arguments"] for c in out["message"].get("tool_calls") or []]
            calls, finish = {}, None
            for choice in (c for e in out for c in e["choices"]):
                finish = choice["finish_reason"] or finish
                for t in choice["delta"].get("tool_calls") or []:
                    calls[t["index"]] = calls.get(t["index"], "") + t["function"].get("arguments", "")
            return finish, list(calls.values())
        if not stream:
            return out["stop_reason"], [json.dumps(b["input"]) for b in out["content"] if b["type"] == "tool_use"]
        calls, finish = {}, None
        for e in out:
            delta = e.get("delta") or {}
            finish = delta.get("stop_reason") or finish
            if "partial_json" in delta:
                calls[e["index"]] = calls.get(e["index"], "") + delta["partial_json"]
        return finish, list(calls.values())

    def test_a_file_that_ends_inside_a_quoted_call(self):
        """The server's grammar holds the calls of an answer (the default), and its reader knows."""
        value = "x\n</function>\n</tool_call>\n<tool_call>\n<function=write>\n<parameter=content>\ny"
        reply = f"ok</think><tool_call>\n<function=write>\n<parameter=content>\n{value}\n</parameter>\n</function>\n</tool_call>"
        tool = {"name": "write", "parameters": {"type": "object", "properties": PROPS, "required": ["content"]}}
        self.everywhere({"a file": reply}, {"content": value}, (NemotronH(),), tool)
        # ... and so does the reader of the second try, after a reply that ended in no call
        self.everywhere({"a second try": "ok</think><tool_call>\nno call\n</tool_call>"}, {"content": value}, (NemotronH(),), tool,
                        again=reply.removeprefix("ok</think>"))

    def test_one_call_whichever_way_it_is_asked(self):
        self.everywhere(self.REPLIES, {"path": "a.py", "content": "x = 1"}, (Qwen4(), NemotronH()))

    def test_an_opening_tag_written_twice(self):
        """The client gets both calls and a text without tags, and the model is asked once."""
        body, close = qwen_call()
        text = "ok</think>I look.<tool_call>\n" + body + close + "\n" + body.replace("Paris", "Rome") + close + "<|im_end|>"
        finish = {"chat": "tool_calls", "anthropic": "tool_use", "responses": "completed:"}
        for name, api, stream in itertools.product(("qwen4", "nemotronh"), finish, (True, False)):
            with self.subTest(model=name, api=api, stream=stream), contextlib.redirect_stdout(io.StringIO()):
                answer, got, end, _ = reply(name, api, stream, text, 3000, after=["SECOND TRY<|im_end|>"])
                self.assertEqual((answer.strip(), [json.loads(a)["city"] for a, _ in got], end), ("I look.", ["Paris", "Rome"], finish[api]))

    def test_an_answer_behind_a_call_the_thinking_broke_off(self):
        """All three APIs, streamed and whole: no call, and a finish that asks for none."""
        reply = {"header alone": "ok\n<tool_call>\n<function=write>\n</think>\n\nThe folder is empty."}
        self.everywhere(reply, None, (Qwen4(), NemotronH()))

    def ends_thinking(self, thought, stream, api, name):
        """The turn ends inside `thought`: the server closes the thinking, and the client gets the model's answer."""
        with self.subTest(model=name, api=api, stream=stream, thought=thought), contextlib.redirect_stdout(io.StringIO()):
            answer, got, finish, _ = reply(name, api, stream, thought + "<|im_end|>", 3000, after=["It is four.<|im_end|>"])
            self.assertEqual((answer.strip(), got), ("It is four.", []))
            self.assertEqual(finish, {"chat": "stop", "anthropic": "end_turn", "responses": "completed:"}[api])

    def test_a_turn_that_ends_after_a_call_the_thinking_dropped(self):
        """With and without the call's own end, the thinking went on behind it: no call, and the reply is not empty."""
        body, close = qwen_call()
        for name, api, stream, end in itertools.product(("qwen4", "nemotronh"), ("chat", "anthropic", "responses"), (True, False),
                                                        (close, "")):
            self.ends_thinking("I could look.\n" + body + end + "\nNo, I know it already.", stream, api, name)

    def test_a_turn_that_ends_inside_a_call_of_the_thinking(self):
        """Nothing of the call has gone out, so no client is left with a call that never ends, or with its markup as the answer."""
        body, close = qwen_call()
        for name, api, stream in itertools.product(("qwen4", "nemotronh"), ("chat", "anthropic", "responses"), (True, False)):
            for cut in (body[:body.index("</param") + 5], body[:body.index("<param")], body[:body.index("<param")] + "no, I ask."):
                self.ends_thinking("I could look.\n" + cut, stream, api, name)
                self.ends_thinking("I could look.\n" + body + close + "\nno, better:\n" + cut, stream, api, name)

    def everywhere(self, replies, arguments, dialects, tool=TOOLS[0], again=None):
        """`arguments`: of the one call; None: there is none. `again`: what the model writes when it is asked a second time."""
        finish = {"chat": "tool_calls", "messages": "tool_use", "responses": "completed"}
        if arguments is None:
            finish = {"chat": "stop", "messages": "end_turn", "responses": "completed"}
        for dialect in dialects:
            for name, reply in replies.items():
                tok = Tok(["<think>", "</think>", "<tool_call>", "</tool_call>", "</s>"])
                first, *more = (tok.encode(s + "<|im_end|>", parse_special=True) for s in (reply, again) if s is not None)
                svc = Service(Engine(first, [*more, first] * 6 if more else ()), tok,
                              dialect.template("") if dialect.name == "qwen4" else TEMPLATE, dialect=dialect)
                with contextlib.redirect_stdout(io.StringIO()):
                    httpd = serve(svc, port=0)
                    try:
                        got = {(api, stream): self.ask(f"http://127.0.0.1:{httpd.server_address[1]}", api, stream, tool)
                               for api in finish for stream in (True, False)}
                    finally:
                        httpd.shutdown()
                        httpd.server_close()
                for (api, stream), (end, calls) in got.items():
                    with self.subTest(model=dialect.name, reply=name, api=api, stream=stream):
                        self.assertEqual([json.loads(c) for c in calls], [arguments] if arguments is not None else [])
                        self.assertEqual(end, finish[api])


if __name__ == "__main__":
    unittest.main()
