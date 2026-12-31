"""A reply that ends in tool-call markup the parser read as no call: held back, reported, and written once more.

The shape this comes from (a live reply): the answer leaves a code fence open (a bare fence, a nested ```python block,
its closer, and one more) and then writes a real call at the start of a line.  The parser took the call for an example
inside the fence and sent it as text, so the agent's loop stopped with the markup in its answer.
"""
from __future__ import annotations

import contextlib
import io
import itertools
import json
import threading
import time
import unittest
import urllib.request
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate, Event
from serve.handler import serve
from serve.markup import ToolMarkupHold, dead_markup_tail, markup_names, tool_retry_note
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TOOLS = [{"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}},
         {"name": "read_file", "parameters": {"properties": {"path": {"type": "string"}}}}]
NAMES = tuple(t["name"] for t in TOOLS)
CALL = ("<tool_call>\n<function=bash>\n<parameter=command>\ncd /tmp && ls -la\n</parameter>\n</function>\n"
        "</tool_call>")
DEAD = "<tool_call>\nnot-a-call\n</tool_call>"
STRAY = ("the reply text is:\n```\n```python\ncode\n```\n<tool_call>...\n```\nso the call is read.\n\n" + CALL)
DSML = "\uff5cDSML\uff5c"
DSML_BLOCK = (f"<tool_call><{DSML}tool_calls>\n<{DSML}invoke name=\"bash\">\n"
              f"<{DSML}parameter name=\"command\" string=\"true\">ls</{DSML}parameter>\n"
              f"</{DSML}invoke>\n</{DSML}tool_calls>")

# lines that start with the tag and speak about it, and the text of an answer that goes on behind them
ABOUT = ("<tool_call> opens a call.", "<tool_call>: the opening tag", "<tool_call> opens. The other one closes.", "<tool_call> - opens it", "<tool_call>, then the name",
         "  <tool_call> is the start", "<tool_call>\uff1a\u5f00\u59cb", "<tool_call> \u8868\u793a\u5f00\u59cb", "<tool_call>...")
PARAGRAPHS = "\n\n" + "Behind it stands the function with its parameters. " * 40 + "\n\nThat is all."
# such lines that only the reply's end tells from a call: one word, no blank behind the tag, a mark that a call may have as well
ABOUT_AT_END = ("<tool_call> opens", "<tool_call> start.", "<tool_call> Tag", "<tool_call>s are the blocks that hold a call.", "<tool_call>'s job is to open a call.",
                "<tool_call>opens a call and more", '<tool_call> "opens" a call.', "<tool_call> [opening tag] starts a call.", "<tool_call> takes {json} behind it.",
                "<tool_call> name=value follows it.", "<tool_call> and <function=NAME> open a call.", "<tool_call> <- opens a call", "<tool_call>  <!-- opens a call -->",
                "<tool_call>** opens it", "<tool_call>\nThis tag opens a call.", "<tool_call>\n\n- opens a call", "<tool_call> bashing is no tool", "<tool_call> call it the opening tag")
# such lines whose first word is also the name of a tool of the request: text once whole paragraphs follow
ABOUT_A_TOOL = ("<tool_call> bash is what the tag needs", "<tool_call> bash tag", "<tool_call> `bash` stands behind it.", "<tool_call> call bash with it", "<tool_call>bash follows, then its values:",
                "  <tool_call> **bash** goes here")
# a call to a tool of the request, written in words: open, and with its closer
WORDED = tuple(f"<tool_call>{gap}{said}" for gap in (" ", "\n", "") for said in (
    "bash ls -la /home", "bash command=ls -la", "bash: ls -la", 'bash with {"command": "ls"}', "read_file README.md now", 'call bash(command="ls")', "function: bash\ncommand: ls",
    "**bash** ls", '```json\n{"name": "bash", "arguments": {"command": "ls"}}\n```', 'nosuch {"command": "ls"}', 'nosuch(command="ls")', '["bash", {"command": "ls"}]'))
# openers whose line may be a call the model wrote wrong or has not ended
CALL_LIKE = ("<tool_call>", "<tool_call>bash", "<tool_call> bash", "<tool_call>bash ls -la", '<tool_call>{"name": "bash"', '<tool_call> bash {"command": "ls"',
             '<tool_call>"name": "bash"', '<tool_call>[{"name": "bash"', "<tool_call> <function=bash>", "<tool_call>\nbash\nls -la", '<tool_call> bash(command="ls -la"')


def feed(hold, text, size):
    """What the hold sends when `text` arrives in pieces of `size` characters."""
    return [e for i in range(0, len(text), size) for e in hold.push([Event("content", text[i:i + size])])]


class Tail(unittest.TestCase):
    def test_what_a_text_ends_in(self):
        for text, want in ((CALL, (0, "unreadable")),
                           ("answer\n\n" + CALL, (8, "unreadable")),
                           ("answer\n\n" + CALL + "\nmore", None),
                           ("answer\n\n<tool_call>\n<function=bash>\n", (8, "cut_off")),
                           (STRAY, (83, "unreadable")),          # four fence marks: even, so not "fence"
                           ("x\n```\n" + CALL, (6, "fence")),   # one fence mark: the reply left a fence open
                           ("I will inspect." + DSML_BLOCK, (15, "cut_off")),
                           ("I will inspect." + DSML_BLOCK + "</tool_call>", (15, "unreadable")),
                           ("I wrote `" + DSML_BLOCK + "`", None),
                           ("I wrote ``" + DSML_BLOCK + "``", None),
                           ("I wrote `` `x` " + DSML_BLOCK + "``", None),
                           ("I wrote ``x`` " + DSML_BLOCK, (14, "cut_off"))):
            with self.subTest(text=text[:34]):
                self.assertEqual(dead_markup_tail(text), want)
        self.assertEqual(markup_names(STRAY), ["bash"])

    def test_the_note_says_why(self):
        for reason in ("rejected", "fence", "cut_off", "unreadable"):
            with self.subTest(reason=reason):
                note = tool_retry_note(reason, ["nosuch"], ["bash", "read"])
                self.assertIn("bash, read", note)
                self.assertIn("<function=TOOL_NAME>", note)
        self.assertIn("`nosuch`", tool_retry_note("rejected", ["nosuch"], ["bash"]))


    def test_a_line_about_the_tag_is_no_call(self):
        dead = "<tool_call>\n<function=nosuch>\n</function>\n</tool_call>"
        for text, want in (*((lead + tag + PARAGRAPHS, None) for lead, tag in itertools.product(("", "The tags:\n"), ABOUT)),
                           ("<tool_call>\nThis tag opens a call.", None),
                           ("<tool_call> opens a call.\n\n" + dead, (27, "unreadable")),       # a call behind such a line
                           ("<tool_call>\nThis tag opens a call.\n\n<function=nosuch>\n</function>", (36, "unreadable")),
                           ("<tool_call>\nnot a call\n</tool_call>", (0, "unreadable")),        # a block around words
                           *((lead + tag + tail, None) for lead, tag, tail in itertools.product(("", "The tags:\n"), ABOUT_AT_END, ("", PARAGRAPHS))),
                           *((call + "\n</tool_call>", (0, "unreadable")) for call in WORDED),
                           *((call, (0, "cut_off")) for call in (*CALL_LIKE, *WORDED))):
            with self.subTest(text=text[:40]):
                self.assertEqual(dead_markup_tail(text, NAMES), want)


    def test_a_line_about_the_tag_that_begins_with_a_tools_name(self):
        other = "\n\n<tool_call>\nbash\nls -la"
        for lead, about in itertools.product(("", "The tags:\n"), ABOUT_A_TOOL):
            at = len(lead) + len(about) - len(about.lstrip())
            for tail, want in (("", (at, "cut_off")), ("\n\nls -la", (at, "cut_off")), (PARAGRAPHS, None), ("\r\n\r\nThe rest is text.\r\n", None),
                               ("\n\nThe other tag closes it.\n</tool_call>", (at, "unreadable")),
                               (PARAGRAPHS + other, (len(lead + about + PARAGRAPHS) + 2, "cut_off"))):
                with self.subTest(text=lead + about, tail=tail[:30]):
                    self.assertEqual(dead_markup_tail(lead + about + tail, NAMES), want)
        # a call in words stays one when text of its own values follows
        for call in WORDED:
            for tail in ("\n\nls -la /tmp", "\n\n# notes\n\nx = 1"):
                with self.subTest(call=call, tail=tail):
                    self.assertEqual(dead_markup_tail(call + tail, NAMES), (0, "cut_off"))

    def test_a_call_behind_a_tag_inside_a_line(self):
        cut = "<tool_call>\n<function=bash>\n<parameter=command>\nls"
        for text, want in (("Look. " + CALL, (6, "unreadable")), ("Look. " + cut, (6, "cut_off")), ("Look.<tool_call> \n\n  <function=bash>", (5, "cut_off")),
                           ("<tool_call>\nbash ls -la" + CALL, (0, "unreadable")), ("Look.\n<tool_call>\nbash ls -la" + cut, (6, "cut_off")),
                           ("<tool_call>\nbash ls -la\n" + CALL, (24, "unreadable")), ("Look. " + CALL + "\n" + cut, (6, "cut_off")), ("Look. " + CALL + "\nDone.", None),
                           ("Write <tool_call><function=bash> to call.", None), ("Write `<tool_call>` to call.", None)):
            with self.subTest(text=text[:40]):
                self.assertEqual(dead_markup_tail(text, NAMES), want)

    def test_a_long_run_of_blanks_is_read_once(self):
        started = time.perf_counter()
        for blank in (" ", "\n"):
            dead_markup_tail("<tool_call>x" + blank * 100000 + "y", NAMES)
        hold = ToolMarkupHold(True, NAMES)
        feed(hold, "Look <tool_call>" + "\n" * 20000, 1)
        self.assertLess(time.perf_counter() - started, 5)       # a few milliseconds; minutes when each blank reads the rest again


class Hold(unittest.TestCase):
    def test_an_opener_at_a_line_start_is_held_until_the_reply_goes_on(self):
        hold = ToolMarkupHold(armed=True)
        self.assertEqual(hold.push([Event("content", "a `x` b\n")]), [Event("content", "a `x` b\n")])
        self.assertEqual(hold.push([Event("content", CALL)]), [])       # held: the reply may be writing a call
        self.assertEqual(hold.text, CALL)

    def test_a_fenced_example_is_not_held(self):
        hold = ToolMarkupHold(armed=True)
        out = hold.push([Event("content", "example:\n```xml\n" + CALL + "\n```\nDone.")])
        self.assertEqual(hold.held, [])
        self.assertIn(CALL, "".join(e.text or "" for e in out))

    def test_a_tag_right_behind_prose_is_held_with_the_call_on_its_next_line(self):
        for text, held in (("Look.<tool_call>\n<function=bash>\n", "<tool_call>\n<function=bash>\n"),
                           ("Look. <tool_call> \n\n  <function=bash>", "<tool_call> \n\n  <function=bash>"),
                           ("Write `<tool_call>\n<function=bash>", "<function=bash>"),       # in a code span: the line behind it alone
                           ("Write <tool_call><function=bash> to call.", ""), ("Look.<tool_call>\nnothing", "")):
            with self.subTest(text=text):
                hold = ToolMarkupHold(armed=True)
                sent = "".join(e.text for e in hold.push([Event("content", text)]))
                self.assertEqual((hold.text, sent + hold.text), (held, text))

    def test_a_line_about_the_tag_goes_out_as_it_is_written(self):
        for about, size in itertools.product(ABOUT, (1, 3, 7, 1000)):
            with self.subTest(about=about, size=size):
                hold, reply = ToolMarkupHold(True, NAMES), "The tags:\n" + about + PARAGRAPHS
                sent = "".join(e.text for e in feed(hold, reply, size))
                self.assertEqual((sent, hold.text), (reply, ""))
                self.assertEqual("".join(e.text for e in feed(hold, "\n" + CALL, size)), "\n")    # the next line may be a call
                self.assertEqual(hold.text, CALL)
        for call, size in itertools.product((*CALL_LIKE, CALL, *WORDED, *(w + "\n</tool_call>" for w in WORDED)), (1, 3, 7, 1000)):
            with self.subTest(call=call, size=size):
                hold = ToolMarkupHold(True, NAMES)
                self.assertEqual((feed(hold, call, size), hold.text), ([], call))

    def test_what_is_text_and_what_is_a_call_does_not_depend_on_the_pieces(self):
        for reply in (*(a + tail for a, tail in itertools.product((*ABOUT, *ABOUT_AT_END), ("", PARAGRAPHS))), *CALL_LIKE, *WORDED, *(w + "\n</tool_call>" for w in WORDED)):
            ends = set()
            for size in (1, 2, 3, 5, 11, 1000):
                hold = ToolMarkupHold(True, NAMES)
                sent = "".join(e.text for e in feed(hold, reply, size))
                self.assertEqual(sent + hold.text, reply)
                ends.add(dead_markup_tail(hold.text, NAMES) if hold.held else None)
            with self.subTest(reply=reply[:40]):
                self.assertEqual(len(ends), 1, ends)

    def test_a_call_behind_a_tag_inside_a_line_is_held_at_every_cut(self):
        for reply, held in (("Look. " + CALL, CALL), ("Look.<tool_call> \n\n  <function=nosuch>\nls", None),
                            ("Write <tool_call><function=bash> to call.", ""), ("Write <tool_call> <func to call.", ""), ("Look.<tool_call>\n<fun", ""),
                            ("Look.<tool_call>\nnothing", ""), ("Is `<tool_call>` the tag?", "")):
            held = reply[5:] if held is None else held
            for cuts in (*((i,) for i in range(1, len(reply))), *((i, i + 11) for i in range(1, len(reply) - 11)), range(1, len(reply))):
                with self.subTest(reply=reply[:30], cuts=tuple(cuts)[:3]):
                    hold, sent = ToolMarkupHold(True, NAMES), ""
                    for a, b in itertools.pairwise((0, *cuts, len(reply))):
                        sent += "".join(e.text for e in hold.push([Event("content", reply[a:b])]))
                    if hold.mention:
                        sent += "".join(e.text for e in hold.release())
                    self.assertEqual((sent, hold.text), (reply[:len(reply) - len(held)], held))

    def test_a_second_block_right_behind_the_first_is_held_with_it(self):
        # Cascade-3's reader takes the line breaks behind a call away; a stop string can part the second tag from its call
        bad = "<tool_call>\n<function=bash\nls\n</tool_call>"
        for tail, want in (("<tool_call>\n|<function=bash\nls", (0, "cut_off")), ("\n|<|tool|_call>\n|<function=bash\nls", (0, "cut_off")),
                           ("\n|<func|tion=bash>\nls", (0, "cut_off")), ("\n|<to|p>", None), ("\n|<tool", None), ("<tool_call>|\n|<function=bash\nls\n</tool_call>", (0, "unreadable")),
                           ("<tool_call>|\n| is the tag.", None), ("<tool_call>|", None)):
            with self.subTest(tail=tail):
                hold, sent = ToolMarkupHold(True, NAMES), ""
                for piece in (bad, *tail.split("|")):
                    sent += "".join(e.text for e in hold.push([Event("content", piece)]))
                self.assertEqual(sent + hold.text, bad + tail.replace("|", ""))
                self.assertEqual(dead_markup_tail(hold.text, NAMES) if hold.held else None, want)

    def test_an_unarmed_hold_sends_everything(self):
        hold = ToolMarkupHold(armed=False)
        self.assertEqual(len(hold.push([Event("content", CALL)])), 1)
        self.assertEqual(hold.held, [])

    def test_midline_dsml_is_held_and_prose_mention_goes_out(self):
        for chunked in (False, True):
            with self.subTest(chunked=chunked):
                hold = ToolMarkupHold(armed=True)
                reply = "I will inspect." + DSML_BLOCK
                pieces = ["I will inspect.", "<tool_call>"] + list(DSML_BLOCK[len("<tool_call>"):]) if chunked else [reply]
                out = []
                for p in pieces:
                    out += hold.push([Event("content", p)])
                self.assertEqual("".join(e.text or "" for e in out), "I will inspect.")
                self.assertEqual(hold.text, DSML_BLOCK)
                self.assertEqual(dead_markup_tail(hold.text), (0, "cut_off"))

        for prose in ("Use <tool_call> to call a tool.",
                      "I wrote `" + DSML_BLOCK + "` as an example.",
                      "I wrote ``" + DSML_BLOCK + "`` as an example."):
            for chunked in (False, True):
                with self.subTest(prose=prose[:24], chunked=chunked):
                    hold = ToolMarkupHold(armed=True)
                    head, sep, tail = prose.partition("<tool_call>")
                    pieces = [head, sep] + list(tail) if chunked else [prose]
                    out = []
                    for p in pieces:
                        out += hold.push([Event("content", p)])
                    out += hold.release()
                    self.assertEqual("".join(e.text or "" for e in out), prose)
                    self.assertIsNone(dead_markup_tail(prose))

    def test_every_split_inside_tool_call_opener(self):
        reply = "I will inspect." + DSML_BLOCK
        start = len("I will inspect.")
        for cut in range(start + 1, start + len("<tool_call>")):
            with self.subTest(kind="dsml", cut=cut):
                hold = ToolMarkupHold(armed=True)
                out = hold.push([Event("content", reply[:cut])]) + hold.push([Event("content", reply[cut:])])
                self.assertEqual("".join(e.text or "" for e in out), "I will inspect.")
                self.assertEqual(hold.text, DSML_BLOCK)
                self.assertEqual(dead_markup_tail(hold.text), (0, "cut_off"))

        prose = "Use <tool_call> to call a tool."
        pstart = len("Use ")
        for cut in range(pstart + 1, pstart + len("<tool_call>")):
            with self.subTest(kind="prose", cut=cut):
                hold = ToolMarkupHold(armed=True)
                out = hold.push([Event("content", prose[:cut])]) + hold.push([Event("content", prose[cut:])])
                out += hold.release()
                self.assertEqual("".join(e.text or "" for e in out), prose)
                self.assertEqual(hold.held, [])

        # Double-backtick delimiter split across chunks still keeps the literal example visible.
        lit = "I wrote ``" + DSML_BLOCK + "``"
        hold = ToolMarkupHold(armed=True)
        out = hold.push([Event("content", lit[:9])]) + hold.push([Event("content", lit[9:])])
        self.assertEqual("".join(e.text or "" for e in out), lit)
        self.assertEqual(hold.held, [])
        self.assertIsNone(dead_markup_tail(lit))

        # A false-alarm prefix followed by a real DSML opener still holds the real opener.
        mixed = "Check <toolx" + DSML_BLOCK
        hold = ToolMarkupHold(armed=True)
        out = hold.push([Event("content", mixed[:11])]) + hold.push([Event("content", mixed[11:])])
        self.assertEqual("".join(e.text or "" for e in out), "Check <toolx")
        self.assertEqual(hold.text, DSML_BLOCK)


class Retry(unittest.TestCase):
    def run_reply(self, scripts, max_tokens=2000, tools=None, stream_tools=True, sampling=None):
        class Rec(MockEngine):
            def __init__(self, tok, sc):
                super().__init__(tok, sc, max_context=200000)
                self.prompts = []

            def generate(self, ids, *a, **k):
                self.prompts.append(list(ids))
                yield from super().generate(ids, *a, **k)

        tok = ByteTokenizer()
        engine = Rec(tok, scripts)
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        evs, done = [], None
        for kind, x in svc.run(tok.encode("hi"), False, tools if tools is not None else TOOLS, max_tokens, sampling or {},
                               threading.Event(), stream_tools=stream_tools):
            if kind == "event":
                evs.append(x)
            elif kind == "done":
                done = x
        text = "".join(e.text or "" for e in evs if e.kind == "content")
        calls = [e.call.name for e in evs if e.kind == "tool_call"]
        return engine, text, calls, done, tok

    def test_a_reply_that_ends_in_stray_markup_is_written_again_once(self):
        engine, text, calls, done, tok = self.run_reply([STRAY, CALL])
        self.assertEqual(len(engine.prompts), 2)                    # one retry, no more
        self.assertEqual(calls, ["bash"])                           # the rewritten call came through
        self.assertNotIn("<function=", text)                        # the dead markup was held back
        self.assertIn(done["tool_markup_retry"]["reason"], ("fence", "unreadable"))
        self.assertIn("Your last reply ended with a tool call that was not run",
                      tok.decode(engine.prompts[1]))           # the note the retry read

    def test_the_prose_before_the_dead_markup_goes_out(self):
        # the hold keeps everything from the first opener, so the retry gives back the answer's own prose and drops
        # only the block that is no call
        reply = ("first part of the answer.\nthe reply text is:\n```\n```python\ncode\n```\n<tool_call>...\n```\n"
                 "second part of the answer.\n\n" + CALL)
        engine, text, calls, done, _ = self.run_reply([reply, CALL])
        self.assertEqual(calls, ["bash"])
        self.assertIn("first part of the answer.", text)
        self.assertIn("second part of the answer.", text)
        self.assertIn(done["tool_markup_retry"]["reason"], ("fence", "unreadable"))
        self.assertLess(done["tool_markup_retry"]["chars"], len(CALL) + 40)
        self.assertTrue(text.rstrip().endswith("second part of the answer."))   # the dead block is gone

    def test_an_ordinary_call_is_untouched(self):
        engine, text, calls, done, _ = self.run_reply([CALL])
        self.assertEqual(len(engine.prompts), 1)
        self.assertEqual(calls, ["bash"])
        self.assertNotIn("tool_markup_retry", done)
        self.assertNotIn("unread_tool_markup", done)

    def test_a_fenced_example_is_not_retried(self):
        example = "the format is:\n```xml\n" + CALL + "\n```\nDone."
        engine, text, calls, done, _ = self.run_reply([example])
        self.assertEqual(len(engine.prompts), 1)
        self.assertEqual(calls, [])
        self.assertIn("<tool_call>", text)
        self.assertNotIn("tool_markup_retry", done)

    def test_a_call_cut_at_max_tokens_is_no_answer_text(self):
        # the token cap ends the reply inside a call: no room to write it again, and its markup is no answer
        head = "answer text.\n\n"
        for tail, stream in itertools.product(("", "second call:\n" + CALL + "\n"), (False, True)):
            with self.subTest(earlier_call=bool(tail), stream=stream):
                reply = (CALL + "\n" + tail if tail else head) + CALL
                engine, text, calls, done, _ = self.run_reply([reply], max_tokens=len(reply) - 40,
                                                              stream_tools=stream)
                self.assertEqual(done["finish"], "length")
                self.assertEqual(len(engine.prompts), 1)
                self.assertNotIn("<function=", text)
                self.assertEqual(calls, ["bash", "bash"] if tail else [])
                if not tail:
                    self.assertEqual(text.strip(), "answer text.")

    def test_the_report_names_what_the_retry_could_not_fix(self):
        # no room for the note: the reply goes out as it is, and the done line says what it ends in
        engine, text, calls, done, _ = self.run_reply([STRAY], max_tokens=300)
        self.assertEqual(len(engine.prompts), 1)
        self.assertIn("unread_tool_markup", done)
        self.assertIn(done["unread_tool_markup"]["reason"], ("fence", "unreadable"))

    def test_an_answer_that_ends_by_naming_the_tag_is_no_call(self):
        # inside a line, with nothing behind it that begins a call: the text, whole, and no second run
        for reply, stream in itertools.product(("The tag that opens a call is <tool_call>", "1. <tool_call>", "It is <tool_call>\n",
                                                "a <tool_call> and then <tool_call>"), (False, True)):
            with self.subTest(reply=reply, stream=stream):
                engine, text, calls, done, _ = self.run_reply([reply, "SECOND"], stream_tools=stream)
                self.assertEqual((len(engine.prompts), text.rstrip("\n"), calls, done["finish"]), (1, reply.rstrip("\n"), [], "stop"))
                self.assertNotIn("tool_markup_retry", done)
                self.assertNotIn("unread_tool_markup", done)

    def test_an_answer_about_the_tag_is_sent_whole(self):
        # a line that starts with the tag and goes on as plain text, however much follows: the text, and no second run.
        # Qwen4 writes the tag as its token or as ordinary text; Cascade-3's is text
        from serve.models.nemotronh import NemotronH
        from serve.models.qwen4 import Qwen4
        from serve.tests.test_cut_tool_calls import TEMPLATE, Tok
        replies = [lead + about + tail for lead, about, tail in itertools.product(("", "The tags:\n"), (*ABOUT, *ABOUT_AT_END), ("", PARAGRAPHS))
                   if about.isascii()]      # Tok breaks other characters; the hold's own test has them
        for dialect, reply, token, stream in itertools.product((Qwen4(), NemotronH()), replies, (False, True), (False, True)):
            with self.subTest(model=dialect.name, reply=reply[:40], token=token, stream=stream):
                tok = Tok(["<think>", "</think>", "<tool_call>", "</tool_call>", "</s>"])
                engine = MockEngine(tok, "x", max_context=200000)
                engine.scripts = [tok.encode(reply, parse_special=token) + tok.encode("<|im_end|>", parse_special=True),
                                  tok.encode("SECOND<|im_end|>", parse_special=True)]
                svc = Service(engine, tok, dialect.template("") if dialect.name == "qwen4" else TEMPLATE, dialect=dialect)
                with contextlib.redirect_stdout(io.StringIO()):
                    out = list(svc.run(tok.encode("hi"), False, TOOLS, 20000, {}, threading.Event(), stream_tools=stream))
                text = "".join(e.text or "" for kind, e in out if kind == "event" and e.kind == "content")
                self.assertEqual((engine.turns, text), (1, reply))
                done = next(x for kind, x in out if kind == "done")
                self.assertNotIn("tool_markup_retry", done)
                self.assertNotIn("unread_tool_markup", done)

    def test_empty_retry_restores_dsml_as_text_once(self):
        for stream, prefix, closer in itertools.product((False, True), ("", "Checking."), ("", "</tool_call>")):
            with self.subTest(stream=stream, prefix=prefix, closer=closer):
                reply = prefix + DSML_BLOCK + closer
                engine, text, calls, done, _ = self.run_reply([reply, ""], stream_tools=stream)
                self.assertEqual(len(engine.prompts), 2)
                self.assertEqual((text, calls, done["finish"]), (reply, [], "stop"))

    def test_a_retry_of_blanks_alone_restores_the_text(self):
        for retry, stream in itertools.product(("\n\n", " \n"), (False, True)):
            with self.subTest(retry=retry, stream=stream):
                engine, text, calls, done, _ = self.run_reply([DEAD, retry], stream_tools=stream)
                self.assertEqual(len(engine.prompts), 2)
                self.assertEqual((text, calls, done["finish"]), (retry + DEAD, [], "stop"))

    def test_what_a_stop_string_holds_back_stays_with_the_text_it_ends(self):
        for dead, stop in ((DEAD, ">\n\nX"), (DEAD + "\n", "\nObservation:")):
            for (retry, want), stream in itertools.product((("", dead), ("It is 4.", "It is 4."), (" \n", " \n" + dead)), (False, True)):
                with self.subTest(dead=dead, retry=retry, stream=stream):
                    engine, text, calls, done, _ = self.run_reply(["Hi.\n" + dead, retry], stream_tools=stream, sampling={"stop": [stop]})
                    self.assertEqual((len(engine.prompts), text, calls, done["finish"]), (2, "Hi.\n" + want, [], "stop"))

    def test_a_call_behind_prose_is_replaced_with_its_opening_tag(self):
        # Cascade-3's parser takes the line breaks before a call away: its `<tool_call>` stands right behind the text
        from serve.models.nemotronh import NemotronH
        from serve.tests.test_cut_tool_calls import TEMPLATE, Tok
        cut = "<tool_call>\n<function=bash>\n<parameter=command>\nls"
        for retry, want in (("Done.", "Let me look.Done."), ("", "Let me look." + cut)):
            with self.subTest(retry=retry):
                tok = Tok(["<think>", "</think>", "</s>"])
                engine = MockEngine(tok, "x", max_context=200000)
                engine.scripts = [tok.encode(s + "<|im_end|>", parse_special=True) for s in ("Let me look.\n\n" + cut, retry)]
                svc = Service(engine, tok, TEMPLATE, dialect=NemotronH())
                with contextlib.redirect_stdout(io.StringIO()):
                    out = list(svc.run(tok.encode("hi"), False, TOOLS, 2000, {}, threading.Event(), stream_tools=False))
                text = "".join(e.text or "" for kind, e in out if kind == "event" and e.kind == "content")
                self.assertEqual((engine.turns, text), (2, want))

    def test_a_stop_string_that_begins_like_a_call_leaves_no_tag_behind(self):
        # the matcher holds the call's `<function=` back, so it arrives behind its `<tool_call>` in a piece of its own; Qwen4
        # writes the tag as its token or as ordinary text
        from serve.models.qwen4 import Qwen4
        from serve.tests.test_cut_tool_calls import Tok
        for token, gap, stream in itertools.product((True, False), ("\n", " \n\n "), (False, True)):
            with self.subTest(token=token, gap=gap, stream=stream):
                tok = Tok(["<think>", "</think>", "<tool_call>", "</tool_call>", "</s>"])
                engine = MockEngine(tok, "x", max_context=200000)
                end = tok.encode("<|im_end|>", parse_special=True)
                engine.scripts = [tok.encode("Let me look. <tool_call>" + gap + "<function=bash\nls\n</tool_call>", parse_special=token) + end,
                                  tok.encode("Done.") + end]
                svc = Service(engine, tok, Qwen4().template(""), dialect=Qwen4())
                with contextlib.redirect_stdout(io.StringIO()):
                    out = list(svc.run(tok.encode("hi"), False, TOOLS, 2000, {"stop": ["<function=END>"]}, threading.Event(), stream_tools=stream))
                text = "".join(e.text or "" for kind, e in out if kind == "event" and e.kind == "content")
                self.assertEqual((engine.turns, text), (2, "Let me look. Done."))

    def test_a_whole_call_typed_behind_words_is_the_example_it_shows(self):
        """Qwen4 calls with the tag's own token. One spelled as text behind words on its line, with the whole block behind it, was
        taken away and asked for again: "a call has this form: ..." then ran the call it shows. One that is cut or cannot be
        read is still written again."""
        from serve.models.qwen4 import Qwen4
        from serve.tests.test_cut_tool_calls import Tok
        shown = "A call has this form: "
        cut = "<tool_call>\n<function=bash>\n<parameter=command>\nls"
        for (reply, typed, want), stream, stop in itertools.product((
                (shown + CALL, True, (1, shown + CALL, 0, False)), (shown + CALL + "\n", True, (1, shown + CALL + "\n", 0, False)),
                (shown + CALL.replace("bash", "NAME"), True, (1, shown + CALL.replace("bash", "NAME"), 0, False)),
                (shown + CALL + "\nThat is all.", True, (1, shown + CALL + "\nThat is all.", 0, False)),
                (shown + CALL, False, (1, shown, 1, False)),
                (shown + cut, True, (2, shown + "Done.", 0, True)), (shown + CALL + "\n" + cut, True, (2, shown + CALL + "\nDone.", 0, True)),
                ("Look.\n" + CALL, True, (2, "Look.\nDone.", 0, True))), (False, True), (None, ["<function=END>"])):
            with self.subTest(reply=reply[-50:], typed=typed, stream=stream, stop=stop):
                tok = Tok(["<think>", "</think>", "<tool_call>", "</tool_call>", "</s>"])
                engine = MockEngine(tok, "x", max_context=200000)
                end = tok.encode("<|im_end|>", parse_special=True)
                engine.scripts = [tok.encode(reply, parse_special=not typed) + end, tok.encode("Done.") + end]
                svc = Service(engine, tok, Qwen4().template(""), dialect=Qwen4())
                with contextlib.redirect_stdout(io.StringIO()):
                    out = list(svc.run(tok.encode("hi"), False, TOOLS, 2000, {"stop": stop} if stop else {}, threading.Event(), stream_tools=stream))
                text = "".join(e.text or "" for kind, e in out if kind == "event" and e.kind == "content")
                calls = sum(kind == "event" and e.kind == "tool_call" for kind, e in out)
                done = next(x for kind, x in out if kind == "done")
                self.assertEqual((engine.turns, text, calls, "tool_markup_retry" in done), want)
                self.assertNotIn("unread_tool_markup", done)

    def qwen4_reply(self, reply, typed, stream):
        """(the engine's turns, the text, how many calls) of a reply of Qwen4 with its tags `typed` as text, or as its tokens."""
        from serve.models.qwen4 import Qwen4
        from serve.tests.test_cut_tool_calls import Tok
        tok = Tok(["<think>", "</think>", "<tool_call>", "</tool_call>", "</s>"])
        engine = MockEngine(tok, "x", max_context=200000)
        end = tok.encode("<|im_end|>", parse_special=True)
        engine.scripts = [tok.encode(reply, parse_special=not typed) + end, tok.encode("Done.") + end]
        svc = Service(engine, tok, Qwen4().template(""), dialect=Qwen4())
        with contextlib.redirect_stdout(io.StringIO()):
            out = list(svc.run(tok.encode("hi"), False, TOOLS, 2000, {}, threading.Event(), stream_tools=stream))
        evs = [e for kind, e in out if kind == "event"]
        return engine.turns, "".join(e.text or "" for e in evs if e.kind == "content"), sum(e.kind == "tool_call" for e in evs)

    def test_a_call_behind_an_earlier_tag_token_is_asked_for_again(self):
        """The parser opened a call at the first tag and read everything up to `</tool_call>` as one that cannot be read. The call
        behind it is one the model made, with its own token, and not one it shows."""
        for lead, stream in itertools.product((
                "I use `<tool_call>` for this. ", "I use <tool_call> now.\nLet me look: ", 'Broken: <tool_call>{"name": "bash"}\nLet me look: ',
                "The <tool_call> token opens a call.\n\nNow I call it: "), (False, True)):
            with self.subTest(lead=lead, stream=stream):
                self.assertEqual(self.qwen4_reply(lead + CALL, False, stream), (2, lead + "Done.", 0))

    def test_two_whole_calls_typed_as_text_are_shown(self):
        """One such call on lines of its own is asked for again; with two the answer shows how calls look. A broken one behind them,
        or before a whole one, is still written again."""
        lead, cut = "Two calls look so:", "<tool_call>\n<function=bash>\n<parameter=command>\nls"
        broken = "<tool_call>\n<function=bash\nls\n</tool_call>"
        for (reply, want), stream in itertools.product((
                (lead + "\n" + CALL + "\n" + CALL, None), (lead + " " + CALL + CALL, None), (lead + " " + CALL + "\n\n" + CALL + "\n", None),
                (CALL + "\n" + CALL + "\n" + CALL, None), (lead + "\n" + CALL + "\n" + CALL + "\n" + cut, lead + "\n" + CALL + "\n" + CALL + "\nDone."),
                (lead + "\n" + CALL, lead + "\nDone."), (lead + "\n" + broken + "\n" + CALL, lead + "\nDone.")), (False, True)):
            with self.subTest(reply=reply, stream=stream):
                self.assertEqual(self.qwen4_reply(reply, True, stream), (1, reply, 0) if want is None else (2, want, 0))

    def test_the_restored_text_reaches_every_api(self):
        # Qwen4 (its tags are control tokens) and Cascade-3 (plain text), after a thinking of their own
        from serve.models.nemotronh import NemotronH
        from serve.models.qwen4 import Qwen4
        from serve.tests.test_cut_tool_calls import TEMPLATE, Tok

        def shown(e):
            """The answer text in one event of a stream, whichever API sent it."""
            if "choices" in e:
                return "".join(c["delta"].get("content") or "" for c in e["choices"])
            delta = e.get("delta")
            return delta.get("text", "") if isinstance(delta, dict) else delta if e["type"] == "response.output_text.delta" else ""

        ask = {"model": "m", "max_tokens": 2000, "messages": [{"role": "user", "content": "go"}], "reasoning_budget_tokens": -1}
        tool = {"name": "bash", "parameters": {"type": "object", "properties": {}}}
        paths = {"/v1/chat/completions": {**ask, "tools": [{"type": "function", "function": tool}]},
                 "/v1/messages": {**ask, "tools": [{"name": "bash", "input_schema": tool["parameters"]}]},
                 "/v1/responses": {"model": "m", "input": "go", "tools": [{"type": "function", **tool}], "reasoning_budget_tokens": -1}}
        for dialect, (path, body), stream in itertools.product((Qwen4(), NemotronH()), paths.items(), (False, True)):
            with self.subTest(model=dialect.name, path=path, stream=stream):
                tok = Tok(["<think>", "</think>", "<tool_call>", "</tool_call>", "</s>"])
                engine = MockEngine(tok, "x", max_context=200000)
                engine.scripts = [tok.encode(s + "<|im_end|>", parse_special=True) for s in ("ok</think>\n\n" + DEAD, "")]
                svc = Service(engine, tok, dialect.template("") if dialect.name == "qwen4" else TEMPLATE, dialect=dialect)
                with contextlib.redirect_stdout(io.StringIO()):
                    httpd = serve(svc, port=0)
                    try:
                        request = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}{path}",
                                                         json.dumps({**body, "stream": stream}).encode(),
                                                         {"Content-Type": "application/json"})
                        with urllib.request.urlopen(request, timeout=20) as r:
                            raw = r.read().decode()
                    finally:
                        httpd.shutdown()
                        httpd.server_close()
                self.assertEqual(engine.turns, 2)
                if stream:
                    text = "".join(shown(json.loads(x[6:])) for x in raw.split("\n") if x.startswith("data: {"))
                else:
                    out = json.loads(raw)
                    text = (out["choices"][0]["message"]["content"] if "choices" in out else
                            "".join(p.get("text", "") for i in out.get("output", [out]) if i.get("type") == "message"
                                    for p in i["content"]))
                self.assertEqual(text.strip(), DEAD)

    def test_qwen4_dsml_after_prose_or_newline_is_retried_with_or_without_closer(self):
        from serve.models.qwen4 import MARK, Qwen4

        # Extend ByteTokenizer with Qwen4's marked control tokens so the full Service path sees real tokens.
        class MarkedTok(ByteTokenizer):
            def __init__(self):
                super().__init__()
                tags = list(Qwen4().marked_controls) + list(ByteTokenizer.SPECIALS)
                self._marks = {tag: 300 + i for i, tag in enumerate(dict.fromkeys(tags))}
                self._rev = {v: k for k, v in self._marks.items()}

            def encode(self, text, parse_special=False):
                if not parse_special:
                    return super().encode(text, parse_special=False)
                out, i = [], 0
                while i < len(text):
                    hit = next((m for m in self._marks if text.startswith(m, i)), None)
                    if hit is not None:
                        out.append(self._marks[hit])
                        i += len(hit)
                    else:
                        out.extend(super().encode(text[i], parse_special=False))
                        i += 1
                return out

            def decode(self, ids):
                out, run = [], []
                for tid in ids:
                    if tid in self._rev:
                        if run:
                            out.append(super().decode(run))
                            run.clear()
                        out.append(self._rev[tid])
                    else:
                        run.append(tid)
                if run:
                    out.append(super().decode(run))
                return "".join(out)

        mtok = MarkedTok()
        dsml = (f'<tool_call><{DSML}tool_calls>\n<{DSML}invoke name="bash">\n'
                f'<{DSML}parameter name="command" string="true">ls</{DSML}parameter>\n'
                f'</{DSML}invoke>\n</{DSML}tool_calls>')
        for sep in ("\n", ""):
            for close in (False, True):
                with self.subTest(sep=sep, close=close):
                    bad = "I will inspect." + sep + dsml + ("</tool_call>" if close else "")
                    engine = MockEngine(mtok, [bad, "Done."], max_context=200000)
                    calls_made = []
                    orig = engine.generate
                    def rec(ids, *a, **k):
                        calls_made.append(list(ids))
                        yield from orig(ids, *a, **k)
                    engine.generate = rec
                    svc = Service(engine, mtok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"),
                                  dialect=Qwen4())
                    evs, done = [], None
                    for kind, x in svc.run(mtok.encode("hi"), False, TOOLS, 2000, {}, threading.Event()):
                        if kind == "event":
                            evs.append(x)
                        elif kind == "done":
                            done = x
                    text = "".join(e.text or "" for e in evs if e.kind == "content")
                    self.assertEqual(len(calls_made), 2)
                    self.assertNotIn("DSML", text)
                    self.assertIn("Done.", text)
                    self.assertEqual(done["tool_markup_retry"]["reason"], "unreadable" if close else "cut_off")

    def test_retry_after_resumed_thinking_temperature_drops_stale_gprompt(self):
        """When a thinking_temperature split sets GPROMPT_KEY and the answer triggers a markup retry, the retry pass
        starts a fresh turn and must not send the stale GPROMPT_KEY from the earlier pass."""
        from serve.api.grammar import GPROMPT_KEY, REQUEST_KEY as GRAMMAR_KEY
        tok = ByteTokenizer()
        # Pass 1 closes thinking with a trailing token (resumed=True -> sets GPROMPT_KEY); Pass 2 emits dead tool markup -> retry; Pass 3 succeeds.
        engine = MockEngine(tok, ["plan</think>wrong", "Look.\n" + DEAD, CALL], max_context=200000)
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        base_sampling = {"temperature": 0.7, "thinking_temperature": 0.2,
                         GRAMMAR_KEY: {"kind": "tools", "tools": TOOLS, "tool_choice": "auto"}}
        evs = [x for kind, x in svc.run(tok.encode("<think>\n"), True, TOOLS, 2000, base_sampling, threading.Event())
               if kind == "event"]
        self.assertEqual(len(engine.requests), 3)
        self.assertIn(GPROMPT_KEY, engine.requests[1][1])
        self.assertNotIn(GPROMPT_KEY, engine.requests[2][1])
        self.assertTrue(any(e.kind == "tool_call" for e in evs))


if __name__ == "__main__":
    unittest.main()
