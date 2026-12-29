"""A `<tool_call>` inside a code fence (``` or ~~~) or inline code in the visible answer is text, not a call."""
from __future__ import annotations

import json
import random
import unittest
import urllib.request
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate, OutputParser, ends_in_a_quote
from serve.handler import serve
from serve.models.inkling2 import _XmlCalls
from serve.models.nemotronh import NemotronHParser
from serve.models.qwen4 import MARK, Qwen4Parser
from serve.output_parser import CodeTracker
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
THINK_END = "</think>"
CTX = 4096
CALL = "<tool_call>\n<function=write>\n<parameter=path>\nfile.txt\n</parameter>\n</function>\n</tool_call>"
RM = CALL.replace("file.txt", "rm -rf build")
PROPS = {"path": {"type": "string"}}
SCHEMA = [{"name": "write", "parameters": {"properties": PROPS}}]
WIDTHS = (1, 2, 3, 7, 0, 100_000)


def parse(text, width, tools=SCHEMA, stream_tools=True):
    """Events for `text` fed `width` characters at a time (0 = random 1-9, seeded)."""
    p = OutputParser(thinking=True, tools=tools, stream_tools=stream_tools)
    evs, rnd, i = [], random.Random(7), 0
    while i < len(text):
        k = width or rnd.randint(1, 9)
        evs += p.feed(text[i:i + k])
        i += k
    return evs + p.finish()


def calls(evs):
    return [e.call.name for e in evs if e.kind == "tool_call"]


class VisibleAnswer(unittest.TestCase):
    HEAD = "ok</think>\n\n"

    def run_all(self, text):
        res = set()
        for width in WIDTHS:
            for st in (True, False):
                evs = parse(text, width, SCHEMA, st)
                res.add((tuple(calls(evs)), "".join(e.text for e in evs if e.kind == "content")))
        self.assertEqual(len(res), 1, res)               # every chunking agrees
        return res.pop()

    def test_quoted_calls_stay_text(self):
        for body in ("Format:\n```xml\n" + RM + "\n```\nDone.", "Format:\n~~~\n" + RM + "\n~~~\nDone.",
                     "Use `" + RM + "` like this.", "Use `x`, then `\n" + RM + "`", "```\n" + RM,
                     "Text\n\n```python\nx = 1\n```\n```\n" + CALL):
            with self.subTest(body=body[:30]):
                got, text = self.run_all(self.HEAD + body)
                self.assertEqual(got, ())
                self.assertEqual(text, body)             # nothing lost

    def test_real_calls_still_fire(self):
        for body in (CALL, "Let me do it.\n\n" + CALL, "Let me do it. " + CALL, "```\ncode\n```\n" + CALL,
                     "`a` and `b` " + CALL, "~~~\nx\n~~~\n\n" + CALL):
            with self.subTest(body=body[:30]):
                self.assertEqual(self.run_all(self.HEAD + body)[0], ("write",))
        self.assertEqual(self.run_all(self.HEAD + CALL + "\n" + CALL)[0], ("write", "write"))

    def test_a_mentioned_tag_with_no_call_behind_it_is_text(self):
        # the answer writes about the tag: a mention in a sentence, a line of its own, or prose behind the opener
        for body in ("A tag like <tool_call> opens a call.", "plan\n<tool_call> is how the turn ends\nDone.",
                     "Doing it.\n<tool_call> ...", "<tool_call>\nnot a call\n"):
            with self.subTest(body=body[:30]):
                got, text = self.run_all(self.HEAD + body)
                self.assertEqual(got, ())
                self.assertEqual(text, body)             # nothing lost

    def test_a_block_indented_with_no_break_spaces(self):
        # as with plain spaces: the call it shows is text, the one behind it runs
        for pad, gap in ((" " * 4, "\n"), ("\xa0" * 4, "\n"), ("\xa0 \xa0 ", "\n"), ("\xa0" * 4, "\n\n")):
            shown = "\n".join(pad + x for x in ("```xml", *RM.split("\n"), "```"))
            with self.subTest(pad=pad, gap=gap):
                got, text = self.run_all(self.HEAD + "Write it so:" + gap + shown + "\n\nNow for real.\n" + CALL)
                self.assertEqual((got, text), (("write",), "Write it so:" + gap + shown + "\n\nNow for real."))

    def test_an_opener_the_turn_ends_on_is_text(self):
        got, text = self.run_all(self.HEAD + "Doing it.\n<tool_call>")
        self.assertEqual(got, ())
        self.assertEqual(text, "Doing it.\n<tool_call>")

    def test_without_thinking(self):
        p = OutputParser(thinking=False, tools=SCHEMA)
        evs = p.feed("```\n" + RM + "\n```") + p.finish()
        self.assertEqual(calls(evs), [])

    def test_crlf_inline_code_and_trim_newlines_streaming_invariance(self):
        # CRLF multi-line inline code must still quote <tool_call> across all chunk widths
        for body in ("Use `x`, then `\r\n" + RM + "\r\n`",
                     "Look at this `\r\n" + RM + "\r\n",
                     "Format:\r\n```xml\r\n" + RM + "\r\n```\r\nDone."):
            with self.subTest(quoted=body[:24]):
                got, text = self.run_all("ok</think>\r\n\r\n" + body)
                self.assertEqual(got, ())
                self.assertEqual(text, body)
        # CRLF before/after </think> and before calls must agree across whole and 1-char streaming
        for text, want_content in (("ok</think>\r\n" + CALL, ""),
                                   ("ok</think>\r\n\r\n" + CALL, ""),
                                   ("ok</think>\r\nHello.\r\n" + CALL, "Hello."),
                                   ("ok</think>\r\n\r\nHello.\r\n\r\n" + CALL, "Hello."),
                                   ("ok</think>\r\n" + CALL + "\r\n\r\n" + CALL, "")):
            with self.subTest(call=text[:24]):
                got, content = self.run_all(text)
                self.assertEqual(content, want_content)
                self.assertEqual(got, ("write",) * text.count("<tool_call>"))
        # Without thinking, leading CRLF before a call is invariant across chunk widths too
        res = set()
        for width in WIDTHS:
            for st in (True, False):
                p = OutputParser(thinking=False, tools=SCHEMA, stream_tools=st)
                evs = [e for i in range(0, len("\r\n" + CALL), width or 1) for e in p.feed(("\r\n" + CALL)[i:i + (width or 1)])]
                evs += p.finish()
                res.add((tuple(calls(evs)), "".join(e.text for e in evs if e.kind == "content")))
        self.assertEqual(res, {(("write",), "")})

    def test_commonmark_fence_indentation_and_backtick_info_strings(self):
        # 4-space-indented or tab-indented fence lines do NOT open a fence (CommonMark §4.5)
        for body in ("Example:\n\n    ```python\n    x = 1\n    ```\n\n" + CALL,
                     "Example:\n\n    ```\n    x = 1\n    ```\n" + CALL,
                     "Example:\n\n    ```\n" + CALL,
                     "Example:\n\n    ~~~python\n    x = 1\n\n" + CALL,
                     "Example:\n\n\t```python\n\tx = 1\n" + CALL,
                     "Note:\n    ```python\nx = 1\n" + CALL):
            with self.subTest(indented=body[:32]):
                self.assertEqual(self.run_all(self.HEAD + body)[0], ("write",))
        # Right under a line of text Markdown reads such a marker as more of that text. Models mean a code block there, so the lines
        # indented like it are one: a call shown in them is an example, and the one behind them is a call
        for head in ("The format is:\n", "First a line,\nthen another:\n"):
            for pad in ("    ", "\t", "      "):
                shown, sample = ("\n".join(pad + line for line in x.split("\n")) for x in (RM, "Get-ChildItem `\n  -Recurse"))
                for body, runs in ((f"{pad}```xml\n{shown}\n{pad}```\n" + CALL, ("write",)), (f"{pad}```powershell\n{sample}\n{pad}```\n\nNow:\n" + CALL, ("write",)),
                                   (f"{pad}~~~xml\n{shown}\n\n{shown}\n{pad}~~~\n", ()), (f"{pad}```xml\n{shown}\n", ())):
                    with self.subTest(under_text=head + body[:40]):
                        got, text = self.run_all(self.HEAD + head + body)
                        self.assertEqual((got, "file.txt" in text), (runs, False))
        # 0-3 leading spaces DO open and close fences
        for pad in ("", " ", "  ", "   "):
            body = f"Example:\n{pad}```xml\n{RM}\n{pad}```\n{CALL}"
            with self.subTest(pad=len(pad)):
                got, text = self.run_all(self.HEAD + body)
                self.assertEqual(got, ("write",))
                self.assertIn(RM, text)
        # 4-space-indented closing fence inside an open fence does NOT close it
        body = "```\n    ```\n" + RM + "\n```\n" + CALL
        got, text = self.run_all(self.HEAD + body)
        self.assertEqual(got, ("write",))
        self.assertIn(RM, text)
        # Backtick fence opening whose info string contains a backtick is rejected (CommonMark §4.5)
        for body in ("```code`\n" + CALL,
                     "```code```\n" + CALL,
                     "```a `b` c\n" + CALL,
                     "  ```foo`bar\n" + CALL):
            with self.subTest(info=body[:16]):
                self.assertEqual(self.run_all(self.HEAD + body)[0], ("write",))
        # Tilde fence info strings MAY contain backticks (CommonMark §4.5)
        tilde_bt = "~~~`xml`\n" + RM + "\n~~~\n" + CALL
        got, text = self.run_all(self.HEAD + tilde_bt)
        self.assertEqual(got, ("write",))
        self.assertIn(RM, text)


class BlocksInLists(unittest.TestCase):
    """Markdown counts the indentation of a fence from the text of the list item it stands in: a block in a list is code at
    any depth. A call it shows is an example, and the call behind it is a call."""
    # what stands before the block, and the column of the block
    LISTS = (("1. The format:\n", 3), ("1.  The format:\n", 4), ("1) The format:\n", 4), ("10. The format:\n", 5),
             ("- The format:\n", 2), ("-   The format:\n", 4), ("* a\n  + b:\n", 4), ("- a\n  - b\n    - c:\n", 6),
             ("1. a\n   1. b\n      1. c:\n", 9), ("Steps:\n\n2. a\n\n   text\n", 4), ("- The format\nyou asked for:\n", 4),
             ("1.\n", 3), ("Steps:\n    1. a:\n", 7))
    ON_THE_ITEM = (("1. ", 3), ("- ", 2), ("* ", 2), ("+ ", 2), ("1) ", 3), ("- a\n  - ", 4), ("- - ", 4), ("- a\n  1. b\n     - ", 7))
    BODIES = (RM, "npm test", "Get-ChildItem `\n  -Recurse", "echo `date`\n\nx = 1")
    XML = '<invoke name="write"><parameter name="path">%s</parameter></invoke>'

    def ran(self, text, parser, head=None):
        """The paths of the calls that ran, the same in every cut, streamed and whole. `head`: text of the thinking."""
        if parser is Qwen4Parser:
            for tag, mark in MARK.items():
                text = text.replace(tag, mark)
        if parser is _XmlCalls:
            text = text.replace(CALL, self.XML % "file.txt").replace(RM, self.XML % "rm -rf build")
        res = set()
        for width in WIDTHS:
            for st in (True, False):
                p = _XmlCalls({"write": SCHEMA[0]}, st) if parser is _XmlCalls else \
                    parser(thinking=head is not None, tools=SCHEMA, stream_tools=st)
                feed = p.push if parser is _XmlCalls else p.feed
                evs, rnd, i = [], random.Random(7), 0
                while i < len(text):
                    k = width or rnd.randint(1, 9)
                    evs += feed(text[i:i + k])
                    i += k
                evs += p.push("", True) if parser is _XmlCalls else p.finish()
                res.add(tuple(e.call.arguments["path"].strip() for e in evs if e.kind == "tool_call"))
        self.assertEqual(len(res), 1, (text, res))
        return res.pop()

    @staticmethod
    def block(at, body, fence="```", lang="xml", close=None, first=None):
        """A closed block at column `at`; `first`: its opening marker stands behind that text, on the item's own line."""
        lines = [fence + lang, *body.split("\n"), fence]
        out = [" " * at + line if line else "" for line in lines]
        if first is not None:
            out[0] = lines[0]
        if close is not None:
            out[-1] = close + fence
        return "\n".join(out) + "\n"

    def check(self, text, *parsers):
        for parser in parsers or (NemotronHParser, OutputParser, _XmlCalls):
            for behind in ("", "\n", "\nNow I run it.\n\n"):
                with self.subTest(parser=parser.__name__, text=text + behind):
                    self.assertEqual(self.ran(text + behind + CALL, parser), ("file.txt",))

    def test_a_block_below_the_item(self):
        for before, at in self.LISTS:
            for body in self.BODIES:
                self.check(before + self.block(at, body))
                self.check(before + "\n" + self.block(at, body, lang=""), NemotronHParser)
                self.check(before + self.block(at + 1, body, "~~~", "powershell"), NemotronHParser)
        self.check(("1. a\n  - b:\n" + self.block(4, RM)).replace("\n", "\r\n"))

    def test_a_block_on_the_items_own_line(self):
        for before, at in self.ON_THE_ITEM:
            for body in self.BODIES:
                for fence, lang in (("```", "xml"), ("```", ""), ("~~~", "bash")):
                    self.check(before + self.block(at, body, fence, lang, first=before), NemotronHParser)
            self.check(before + self.block(at, RM, first=before))

    def test_a_closing_marker_a_little_off(self):
        for before, at in self.LISTS[:9]:
            for close in range(max(0, at - 4), at + 4):
                for body in (RM, "ls"):
                    self.check(before + self.block(at, body, close=" " * close), NemotronHParser)
        self.check("1. ```bash\n   ls\n ```\n")
        self.check("1. Run:\n    ```bash\n    ls\n```\n")

    def test_tabs(self):
        for text in ("- a:\n\t```xml\n\t" + RM + "\n\t```\n", "- a\n\t- b:\n\t\t```\n" + RM + "\n\t\t```\n",
                     "1.\t```sh\n\tls `\n\t```\n", "- a:\n    ```sh\n    ls\n\t```\n"):
            self.check(text)

    def test_a_deeper_fence_in_the_block_is_its_text(self):
        # as at top level: a marker four columns further in than the block's does not close it
        self.check("1. a:\n   ```\n       ```\n" + RM + "\n   ```\n")

    def test_behind_a_call(self):
        self.assertEqual(self.ran("1. a:\n" + CALL + "\n    ```xml\n    " + RM + "\n    ```\n" + CALL, _XmlCalls), ("file.txt",) * 2)
        self.assertEqual(self.ran("1. a:\n" + CALL + "\n    ```xml\n    " + RM + "\n    ```\n" + CALL, NemotronHParser), ("file.txt",) * 2)

    def test_the_text_behind_a_list_is_top_level_again(self):
        # a line indented by four is no fence there
        for text in ("- a\n\nNote:\n    ```python\nx = 1\n", "1. a\n   ```\n   x\n   ```\nNote:\n    ```python\nx = 1\n",
                     "1. ```\n   x\n   ```\n\nExample:\n\n    ```\n"):
            self.check(text)

    def test_in_the_thinking(self):
        ps = "1. a:\n    ```powershell\n    Get-ChildItem `\n      -Recurse\n    ```\n"
        for parser in (NemotronHParser, OutputParser, Qwen4Parser):
            for text, want in ((ps, ("file.txt",)), ("1. ```bash\n   ls\n   ```\n", ("file.txt",)),
                               ("- a\n  - b:\n" + self.block(4, RM), ("file.txt",))):
                with self.subTest(parser=parser.__name__, text=text):
                    self.assertEqual(self.ran(text + CALL + "\n</think>", parser, "thinking"), want)
            with self.subTest(parser=parser.__name__, shown="at the end, in a block left open"):
                self.assertEqual(self.ran("1. a:\n    ```xml\n" + CALL + "\n</think>\n\nDone.", parser, "thinking"), ())

    def test_behind_a_block_the_thinking_left_open(self):
        for text in ("- The format\nyou asked for:\n" + self.block(4, RM), "1. " + self.block(3, RM, first=""),
                     "- a\n  - The format:\n" + self.block(4, RM, lang=""), "1. a\n\n   Run:\n" + self.block(3, "ls", lang=""),
                     "- the rest of that block\n  and its end\n```\n"):
            for parser in (NemotronHParser, OutputParser):
                with self.subTest(parser=parser.__name__, text=text):
                    self.assertEqual(self.ran("so\n```\nx\n</think>\n\n" + text + CALL, parser, "thinking"), ("file.txt",))

    def test_a_restored_tracker_knows_the_list(self):
        p = CodeTracker()
        p._reset_track()
        p._track("1. a:\n    ```\n")
        snap = p._snap()
        p._track("    ```\n\nText.\n    ```\n")
        self.assertEqual(p.fence, "")
        p._restore(snap)
        self.assertEqual(p.fence, "```")
        p._track("       ```\n    ~~~\n")           # closes as far in as the opening marker allows; then the list goes on
        self.assertEqual(p.fence, "~~~")


class CallsAfterACall(unittest.TestCase):
    """The parser drops the line breaks before a call, and that line has ended all the same: what it closed or left open
    says nothing about the calls that follow."""
    BEFORE = ("```\ncode\n```\n", "```\ncode\n```\n\n", "Text.\n\n~~~sh\nls\n~~~\n", "````\n```\n````\n", "  ```\n  x\n  ```\n",
              "a stray ` in the line\n\n", "a stray ` in the line\n", "Look. ", "Look.\n\n", "Look.\n", "Look: `x`\n", "~~~",
              "````md\n# T\n```sh\nls\n```\nDone\n````\n\n", "````md\n```sh\na\n```\n```sh\nb\n```\n````\n", "````\n```\nx\n````\n",
              "~~~md\n```sh\nls\n```\n~~~\n", "~~~\n```\n~~~\n", "```\n~~~\n```\n")     # a block that shows other fence lines
    BETWEEN = ("\n", "", "\n\n", "\n    ", "\nand\n", "\n```\ncode\n```\n", "\n~~~\ncode\n~~~\n\n")

    def read(self, text, parser, thinking):
        res = []
        for width in WIDTHS:
            for st in (True, False):
                p, evs, rnd, i = parser(thinking=thinking, tools=SCHEMA, stream_tools=st), [], random.Random(7), 0
                while i < len(text):
                    k = width or rnd.randint(1, 9)
                    evs += p.feed(text[i:i + k])
                    i += k
                evs += p.finish()
                res.append((tuple(e.call.arguments["path"] for e in evs if e.kind == "tool_call"),
                            "".join(e.text for e in evs if e.kind == "content")))
        self.assertEqual(len(set(res)), 1, set(res))       # every cut agrees, streamed and whole
        return res[0]

    def test_every_call_arrives(self):
        for parser in (OutputParser, NemotronHParser):
            for thinking, head in ((False, ""), (True, "ok</think>\n\n"), (True, "so\n```\nx\n</think>\n\nWell.\n")):
                for before in self.BEFORE:
                    if head.endswith("Well.\n") and before == "~~~":
                        continue
                    for between in self.BETWEEN:
                        with self.subTest(parser=parser.__name__, head=head, before=before, between=between):
                            got, text = self.read(head + before + CALL + between + RM + between + CALL, parser, thinking)
                            self.assertEqual(got, ("file.txt", "rm -rf build", "file.txt"))
                            self.assertNotIn("<tool_call>", text)

    def test_an_example_behind_a_call_stays_text(self):
        for before in self.BEFORE:
            for example in ("\n```xml\n" + RM + "\n```", "\n~~~\n" + RM + "\n~~~\nDone.", "\nas in `" + RM + "`", "\nSo:\n\n    " + RM):
                with self.subTest(before=before, example=example):
                    got, text = self.read(before + CALL + example, OutputParser, False)
                    self.assertEqual(got, ("file.txt",))
                    self.assertIn(RM, text)

    def test_an_example_behind_an_inner_block_stays_text(self):
        """Only a fence like the one that opened the block ends it: what stands behind an inner block is still shown."""
        for parser in (OutputParser, NemotronHParser):
            for thinking, head in ((False, ""), (True, "ok</think>\n\n")):
                for start, end in (("````md\n```sh\nls\n```\n", "````"), ("~~~md\n```sh\nls\n```\n", "~~~"), ("```\n~~~\nx\n~~~\n", "```")):
                    with self.subTest(parser=parser.__name__, head=head, start=start):
                        got, text = self.read(head + start + RM + "\n" + end + "\n\n" + CALL, parser, thinking)
                        self.assertEqual(got, ("file.txt",))
                        self.assertIn(RM, text)

    def test_a_quote_before_a_call_is_not_the_replys_end(self):
        """The server goes on with a reply that ends inside a quote: the text before a call is not the end of one."""
        for before in ('He says "', "Run `x` and '", 'He says "\n'):
            p = Qwen4Parser(thinking=False, tools=SCHEMA)
            p.feed(before + CALL.replace("<tool_call>", p.call_open).replace("</tool_call>", p.call_close))
            self.assertEqual((p.state, ends_in_a_quote(p)), ("content", False))
            p.feed('\nand "')
            self.assertTrue(ends_in_a_quote(p))            # a quote opened behind the call counts


class FenceTheThinkingEndedInside(unittest.TestCase):
    """A fence the thinking ends inside still holds the answer, so the answer's fence lines pair up as written."""

    def test_an_inherited_fence_does_not_hide_the_answer_s_call(self):
        # the thinking left a fence open and the answer never closes it: that fence pairs the answer's fence lines,
        # but it does not turn a call the model wrote in its answer into text
        text = ("Let me sketch:\n```python\nx = 1\n" + THINK_END + "\nSure, running bash now:\n" + CALL)
        for width in WIDTHS:
            for st in (True, False):
                with self.subTest(width=width, stream_tools=st):
                    evs = parse(text, width, SCHEMA, st)
                    self.assertEqual(calls(evs), ["write"])

    def test_a_call_after_it_is_a_call(self):
        # the model ends its thinking inside a code block, then closes the block in its answer and makes a call
        text = ("looking at the loop\n```python\nif t in self.stop_ids:\n" + THINK_END + "\n    break\n```\n\n"
                "That is how it ends.\n\n" + CALL)
        for width in WIDTHS:
            for st in (True, False):
                with self.subTest(width=width, stream_tools=st):
                    evs = parse(text, width, SCHEMA, st)
                    self.assertEqual(calls(evs), ["write"])
                    self.assertNotIn(CALL, "".join(e.text or "" for e in evs if e.kind == "content"))

    def test_a_quoted_call_inside_it_stays_text(self):
        # and a call written inside that block is still an example
        text = "looking at it\n```\n" + CALL + "\n```\n" + THINK_END + "\n\nDone."
        for width in WIDTHS:
            with self.subTest(width=width):
                self.assertEqual(calls(parse(text, width)), [])


class TheAnswerSOwnBlock(unittest.TestCase):
    """A block the answer opens has an info string or not; the thinking's abandoned fence must not confuse the two."""

    def test_the_answer_s_own_block_replaces_the_fence_the_thinking_left_open(self):
        # ```python carries an info string, so it cannot close the thinking's fence: it opens the answer's own block,
        # whose closing ``` ends it, and a call after it is a call
        text = ("Let me sketch:\n```python\nx = 1\n" + THINK_END + "\nHere is the snippet:\n```python\n"
                "print('hi')\n```\nNow running bash:\n" + CALL)
        for width in WIDTHS:
            for st in (True, False):
                with self.subTest(width=width, stream_tools=st):
                    self.assertEqual(calls(parse(text, width, SCHEMA, st)), ["write"])

    def test_a_quoted_example_in_the_answer_s_own_block_stays_text(self):
        # the mirror: the answer's ```xml block quotes a call, and the thinking's stray fence must not turn it into one
        text = ("sketch:\n```python\nx = 1\n" + THINK_END + "\nformat example:\n```xml\n" + CALL + "\n```\nDone.")
        for width in WIDTHS:
            with self.subTest(width=width):
                self.assertEqual(calls(parse(text, width)), [])

    def test_a_call_right_after_it_is_a_call(self):
        # the thinking is cut inside a code block (its budget, or the model moving on) and the answer is the call,
        # alone or behind a sentence: the block the thinking left open quotes nothing
        cut = "the check becomes\n```python\nif is_scalar(other):\n   \n\nI have thought about this long enough."
        for lead in ("", "\n\n", "No network, so I build it by hand.", "A cleaner design:\n\n"):
            for width in WIDTHS:
                for st in (True, False):
                    with self.subTest(lead=lead, width=width, stream_tools=st):
                        evs = parse(cut + THINK_END + lead + CALL, width, SCHEMA, st)
                        self.assertEqual(calls(evs), ["write"])
                        self.assertNotIn("<tool_call>", "".join(e.text or "" for e in evs if e.kind == "content"))

    def test_a_block_of_the_answer_then_a_call(self):
        # the answer does not go on in the thinking's block: it writes one of its own, whole, then calls
        text = ("so far\n```python\nx = 1\n" + THINK_END + "\n\nThe plan:\n```\nstep one\n```\n\n" + CALL)
        for width in WIDTHS:
            with self.subTest(width=width):
                self.assertEqual(calls(parse(text, width)), ["write"])

    def test_a_closing_fence_on_the_last_line_closes_it(self):
        # the thinking's last line is its block's closing fence, with no newline before the tag: nothing is left
        # open, so a call the answer quotes in a block of its own is still an example
        thinking = "the loop\n```python\nbreak\n```"
        for width in WIDTHS:
            with self.subTest(width=width):
                self.assertEqual(calls(parse(thinking + THINK_END + "\n\n" + CALL, width)), ["write"])
                self.assertEqual(calls(parse(thinking + THINK_END + "\n\nFor example:\n```\n" + RM + "\n```\n", width)), [])

    def test_a_call_quoted_in_a_block_of_the_answer_stays_text(self):
        # the thinking ends inside a block it never closes; the answer opens a block of its own and quotes a call in
        # it: that call is an example, as it is when the thinking closed its block
        open_backticks = "so far\n```\nx = 1\n" + THINK_END + "\n\n"
        open_tildes = "so far\n~~~\nx = 1\n" + THINK_END + "\n\n"
        for text in (open_backticks + "Example:\n~~~text\n" + RM + "\n~~~\nDone.",
                     open_backticks + "Example:\n```\n" + RM + "\n```\nDone.",
                     open_backticks + "Example:\n\n```\n" + RM + "\n```\nok",
                     open_tildes + "```python\n" + RM + "\n```\nok"):
            for width in WIDTHS:
                for st in (True, False):
                    with self.subTest(text=text[-40:], width=width, stream_tools=st):
                        evs = parse(text, width, SCHEMA, st)
                        self.assertEqual(calls(evs), [])
                        self.assertIn(RM, "".join(e.text or "" for e in evs if e.kind == "content"))


class OverHttp(unittest.TestCase):
    """The same rules through the real server: OpenAI chat (whole and streamed), Anthropic and Responses."""

    def ask(self, script, max_tokens=800):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, script, max_context=CTX), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        msgs = [{"role": "user", "content": "save my notes"}]
        reqs = {
            "openai": ("/v1/chat/completions", {"tools": [{"type": "function", "function": {
                "name": "write", "parameters": {"type": "object", "properties": PROPS}}}], "messages": msgs,
                "max_tokens": max_tokens}),
            "anthropic": ("/v1/messages", {"tools": [{"name": "write", "input_schema": {
                "type": "object", "properties": PROPS}}], "messages": msgs, "max_tokens": max_tokens}),
            "responses": ("/v1/responses", {"tools": [{"type": "function", "name": "write", "parameters": {
                "type": "object", "properties": PROPS}}], "input": "save my notes", "max_output_tokens": max_tokens}),
        }
        out = {}
        try:
            for api, (path, body) in reqs.items():
                for stream in (False, True):
                    req = urllib.request.Request(base + path, data=json.dumps(dict(body, model="basalt", stream=stream)).encode(),
                                                 headers={"Content-Type": "application/json",
                                                          "anthropic-version": "2023-06-01"})
                    with urllib.request.urlopen(req, timeout=30) as r:
                        raw = r.read().decode()
                    out[api, stream] = self.tool_uses(api, stream, raw)
        finally:
            httpd.shutdown()
            httpd.server_close()
        return out

    @staticmethod
    def tool_uses(api, stream, raw):
        """How many tool calls the answer carries."""
        if not stream:
            m = json.loads(raw)
            if api == "openai":
                return len(m["choices"][0]["message"].get("tool_calls") or [])
            if api == "anthropic":
                return sum(b["type"] == "tool_use" for b in m["content"])
            return sum(o["type"] == "function_call" for o in m["output"])
        evs = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
        if api == "openai":
            return len({tc["index"] for e in evs for c in e["choices"] for tc in c["delta"].get("tool_calls") or []})
        if api == "anthropic":
            return sum(e["type"] == "content_block_start" and e["content_block"]["type"] == "tool_use" for e in evs)
        return sum(e["type"] == "response.output_item.added" and e["item"]["type"] == "function_call" for e in evs)

    def test_visible_answer_fences_on_all_three_apis(self):
        for name, body, want in (("fence", "Format:\n```xml\n" + RM + "\n```\nDone.", 0),
                                 ("inline", "Use `" + RM + "` here.", 0),
                                 ("real", "Doing it.\n\n" + CALL, 1),
                                 ("two behind a code block", "So:\n```\nls\n```\n" + CALL + "\n" + RM, 2),
                                 ("shown in a list", "- a\n  - b:\n    ```xml\n    " + RM + "\n    ```\n", 0),
                                 ("behind a block on the item's line", "1. ```bash\n   ls\n   ```\n\n" + CALL, 1)):
            with self.subTest(name):
                a = self.ask("ok</think>\n\n" + body)
                self.assertEqual(set(a.values()), {want}, a)


if __name__ == "__main__":
    unittest.main()
