"""The streaming output parser: JSON prefixes, code tracking and OutputParser."""
from __future__ import annotations

import json
import re

from serve.tool_calls import (CALL_END, CALL_START, FUNC_END, FUNC_START, PARAM_END, PARAM_START, THINK_END,
                              THINK_QUOTE_WINDOW, Event, ToolCall, ValueEnd, _APOSTROPHE, _DQUOTE, _QUOTE_OPENERS,
                              _decode_param, _skip_space, _text_kinds, _tool_properties, bare_value, broken_off, call_span, call_tags, hold_back,
                              parse_tool_call, required_parameters, value_end)


class JsonPrefix:
    """A JSON value read as it streams. `safe` is the length of the longest prefix read so far that text appended after
    it closes into valid JSON without inventing a key or a value, and `closer` is that text: a point inside a string
    (not inside an escape), after a whole value, or right after an opening bracket. A dangling key, colon or comma and a
    number or literal not yet ended are not such points, so a value cut off there loses them (vLLM #53739). The value's
    own end is the last point: what follows it is not the value's."""

    _PLAIN = re.compile(r'[^"\\]*')
    _WORD = re.compile(r"[0-9A-Za-z.+-]*")

    def __init__(self):
        self.stack: list[str] = []      # the open containers, "{" or "["
        self.state = "value"            # value, first_key, first_value, key, colon, after, string, escape, unicode, end, bad
        self.key = False                # the string read is a key
        self.word = ""                  # a number or literal read so far
        self.hex = 0                    # digits of a \u escape read
        self.pos = 0                    # characters read
        self.safe = 0
        self.closer = ""

    def _mark(self, at: int, open_string: bool = False) -> None:
        self.safe = at
        self.closer = ('"' if open_string else "") + "".join("}" if c == "{" else "]" for c in reversed(self.stack))

    def _after_value(self, at: int) -> None:
        self.state = "after" if self.stack else "end"
        self._mark(at)

    def feed(self, text: str) -> None:
        base, i, n = self.pos, 0, len(text)
        self.pos += n
        while i < n and self.state not in ("end", "bad"):
            c, st = text[i], self.state
            if st == "string":
                j = self._PLAIN.match(text, i).end()
                if j > i:
                    i = j
                    if not self.key:
                        self._mark(base + i, True)
                elif c == '"':
                    i += 1
                    if self.key:
                        self.state = "colon"
                    else:
                        self._after_value(base + i)
                else:
                    self.state, i = "escape", i + 1
                continue
            if st == "escape":
                i += 1
                if c == "u":
                    self.state, self.hex = "unicode", 0
                    continue
                if c not in '"\\/bfnrt':
                    self.state = "bad"
                    continue
                self.state = "string"
                if not self.key:
                    self._mark(base + i, True)
                continue
            if st == "unicode":
                if c not in "0123456789abcdefABCDEF":
                    self.state = "bad"
                    continue
                i += 1
                self.hex += 1
                if self.hex == 4:
                    self.state = "string"
                    if not self.key:
                        self._mark(base + i, True)
                continue
            if st == "word":
                j = self._WORD.match(text, i).end()
                self.word += text[i:j]
                i = j
                if i < n:               # the word ended: a whole number or literal is a value
                    try:
                        json.loads(self.word)
                        self._after_value(base + i)
                    except ValueError:
                        self.state = "bad"
                continue
            if c in " \t\r\n":
                i += 1
                continue
            if st in ("value", "first_value"):
                if st == "first_value" and c == "]":
                    self.stack.pop()
                    self._after_value(base + i + 1)
                elif c in "{[":
                    self.stack.append(c)
                    self.state = "first_key" if c == "{" else "first_value"
                    self._mark(base + i + 1)
                elif c == '"':
                    self.state, self.key = "string", False
                    self._mark(base + i + 1, True)
                elif c in "-0123456789tfn":
                    self.state, self.word = "word", ""
                    continue
                else:
                    self.state = "bad"
                i += 1
            elif st in ("first_key", "key"):
                if st == "first_key" and c == "}":
                    self.stack.pop()
                    self._after_value(base + i + 1)
                elif c == '"':
                    self.state, self.key = "string", True
                else:
                    self.state = "bad"
                i += 1
            elif st == "colon":
                self.state = "value" if c == ":" else "bad"
                i += 1
            else:                       # after a value
                top = self.stack[-1]
                if c == ",":
                    self.state = "key" if top == "{" else "value"
                elif c == ("}" if top == "{" else "]"):
                    self.stack.pop()
                    self._after_value(base + i + 1)
                else:
                    self.state = "bad"
                i += 1


_BACKTICK_RUN = re.compile(r"`+")
_LIST_ITEM = re.compile(r"\s*(?:(?:[-*+]|\d{1,9}[.)])(?:\s+|$))+")     # the markers a list item's line starts with


class CodeTracker:
    """What the answer text that has gone out leaves open: a code fence, the current line, the backtick runs of the
    current paragraph, whether the current line is inside an indented code block, and the double quotes of the finished
    lines. A tag opening inside code is a quoted example, text."""

    fence, par_runs, par_open = "", 0, False
    _line_parts: list[str] | None = None
    _prev_blank, _indented = False, False
    fence_inherited = False       # the fence is the thinking's, still open where the answer began
    block_cont = False            # the answer wrote a line of that block (an indented one) since the thinking ended
    fence_reach = 3               # the last column a line can start in that closes the fence
    in_list = False               # the text is in a list, where a fence can stand at any column
    _lazy = False                 # the last line was text, which an unindented line behind it goes on with
    dquotes = 0                   # unescaped double quotes on the lines the text has finished

    @property
    def line(self) -> str:
        parts = self._line_parts
        if not parts:
            return ""
        if len(parts) > 1:
            joined = "".join(parts)
            parts[:] = [joined]
            return joined
        return parts[0]

    @line.setter
    def line(self, value: str) -> None:
        if self._line_parts is None:
            self._line_parts = [value] if value else []
        elif value:
            self._line_parts[:] = [value]
        else:
            self._line_parts.clear()

    def _reset_track(self, keep_fence: bool = False) -> None:
        """Forget the current line and the open spans; `keep_fence`: the fence the text is inside still holds, so the
        answer's fence lines pair up as the model wrote them. Such a fence is the thinking's and never hides a call. A list
        goes on behind a call; only the end of the thinking ends it."""
        self.fence = self.fence if keep_fence else ""
        self.fence_inherited = bool(self.fence)
        self._line_parts = []
        self.par_runs, self.par_open = 0, False
        self._prev_blank, self._indented = False, False
        self.block_cont = self._lazy = False
        self.in_list = self.in_list and not keep_fence
        self.dquotes = 0

    def _snap(self) -> tuple:
        return (self.fence, self.line, self.par_runs, self.par_open, self._prev_blank, self._indented,
                self.fence_inherited, self.block_cont, self.dquotes, self.fence_reach, self.in_list, self._lazy)

    def _restore(self, snap: tuple) -> None:
        self.fence, self.line, self.par_runs, self.par_open, self._prev_blank, self._indented, \
            self.fence_inherited, self.block_cont, self.dquotes, self.fence_reach, self.in_list, self._lazy = snap

    def _track(self, text: str) -> str:
        """Follow the answer text that has gone out: the open code fence (``` or ~~~), the current line, the runs of
        backticks the current paragraph holds, whether the run that opened the last one ended its line, and the
        unescaped double quotes of the finished lines. Returns the text."""
        if "\n" not in text:
            if text:
                buf_parts = self._line_parts
                if buf_parts is None:
                    self._line_parts = [text]
                else:
                    buf_parts.append(text)
            return text
        parts = text.split("\n")
        last = len(parts) - 1
        buf_parts = self._line_parts
        if buf_parts is None:
            buf_parts = self._line_parts = []
        for k in range(last):
            part = parts[k]
            if buf_parts:
                if part:
                    buf_parts.append(part)
                line = buf_parts[0] if len(buf_parts) == 1 else "".join(buf_parts)
                buf_parts.clear()
            else:
                line = part
            if line.endswith("\r"):
                line = line[:-1]
            if '"' in line:
                self.dquotes += len(_DQUOTE.findall(line))
            s = line.lstrip()
            was_fenced = bool(self.fence)
            item = _LIST_ITEM.match(line) if s and (not was_fenced or self.fence_inherited) else None
            if item:
                self.in_list = True
            elif s and not (was_fenced and not self.fence_inherited or self._lazy or line[0].isspace()):
                self.in_list = False                      # unindented text that goes on with no line ends the list
            # A fence is indented 0-3 spaces, counted from the text of the list item it stands in; it can also open on the item's own
            # line. Models put a block in a list a little off, so there it may open at any column. Elsewhere four columns are a code
            # block without a fence: behind a blank line and, as models mean it, right under a line of text when a marker begins it.
            fs = line[item.end():] if item else s
            column = len(line[:len(line) - len(fs)].expandtabs(4)) if fs[:1] in ("`", "~") else 0
            opener = self._opens_fence(fs)
            block = self._prev_blank or self._indented or column > 3 and bool(opener)
            opener = opener if self.in_list or column <= 3 else ""
            if self.fence:
                # CommonMark §4.5: a closing fence has at least as many of the same character as opened it and only
                # optional trailing whitespace (so ``` inside ```` or ```python cannot close it).
                run = len(s) - len(s.lstrip(self.fence[0]))
                closes = run >= len(self.fence) and column <= self.fence_reach and not s[run:].strip()
                if closes and (not self.fence_inherited or self.block_cont and column <= self.fence_reach - 3 * self.in_list):
                    # the thinking's block, picked up by the answer and closed where it wrote it. A bare marker after a
                    # line of the answer's own prose, or further in in its list, opens a block of its own instead.
                    self.fence, self.fence_inherited = "", False
                elif self.fence_inherited and opener:
                    # the answer opens a block of its own behind the thinking's abandoned fence: this one is the
                    # model's, so a call inside is an example. Inside the answer's own block such a line is its text
                    self.fence, self.fence_inherited, self.fence_reach = opener, False, column + 3 if self.in_list else 3
            elif opener:
                self.fence, self.fence_inherited, self.fence_reach = opener, False, column + 3 if self.in_list else 3
            elif not s:
                self.par_runs, self.par_open = 0, False   # a paragraph ends here
            elif block and line.startswith(("    ", "\t")):
                pass                                      # indented code block: backticks here are code, not inline spans
            elif "`" in line:
                # The runs of backticks pair up across the paragraph, and a span stays open only while the run that
                # opened it ENDED its line ("wrapped `example"). A run with text after it is a stray character:
                # counting every backtick of the paragraph read each later line as inline code and hid a real call.
                runs = self._backtick_runs(line)
                self.par_runs += runs
                if runs:                                  # a line without backticks does not move the last run
                    self.par_open = line.endswith("`")
            if self.fence_inherited and s:
                # a line of the block the answer picked up, or a line of the answer's own prose: only the first
                # lets a bare marker behind it close the thinking's block
                self.block_cont = line[:1].isspace()
            self._lazy = bool(s) and (self.fence_inherited or not (was_fenced or self.fence))
            # An indented (four spaces or a tab) code block starts after a blank line and runs until a line that is
            # not indented; a call written in one is an example, not a call.
            if was_fenced or self.fence:
                self._prev_blank = self._indented = False
            elif not s:
                self._prev_blank = True
            else:
                self._prev_blank, self._indented = False, block and line.startswith(("    ", "\t"))
        tail = parts[last]
        if tail:
            buf_parts.append(tail)
        return text

    def _end_line(self, broken: bool) -> None:
        """A call follows the text so far: it ends the line and its paragraph. `broken`: a line break stood before the call,
        so the line can also open a fence; one the call stands on cannot, or that fence would hide the next call."""
        fence = self.fence, self.fence_inherited, self.fence_reach
        self._track("\n")
        if self.fence and not broken:
            self.fence, self.fence_inherited, self.fence_reach = fence
        self.par_runs, self.par_open, self._prev_blank, self._indented, self._lazy = 0, False, False, False, False

    @staticmethod
    def _opens_fence(fs: str) -> str:
        """The opening fence marker if `fs` (behind its indentation) opens a CommonMark §4.5 fence, else ''."""
        if len(fs) < 3 or fs[0] not in ("`", "~"):
            return ""
        run = len(fs) - len(fs.lstrip(fs[0]))
        if run < 3 or (fs[0] == "`" and "`" in fs[run:]):
            return ""
        return fs[0] * run

    @staticmethod
    def _backtick_runs(line: str) -> int:
        """How many runs of backticks the line holds: "a `b` c" has two, "``x``" has two, "``x" has one."""
        return len(_BACKTICK_RUN.findall(line)) if "`" in line else 0

    def _in_indented_block(self) -> bool:
        """The current line is part of an indented code block: four spaces or a tab, after a blank line or another such line."""
        return (self._prev_blank or self._indented) and self.line.startswith(("    ", "\t"))

    def _in_code(self, fences: bool = True) -> bool:
        """The text so far leaves the next character inside a code fence, an indented code block, or inline code. A
        fence the thinking left open does not count: that one is for pairing the answer's fence lines, and a call after
        it is the model's own."""
        if (fences and self.fence and not self.fence_inherited) or self._in_indented_block():
            return True
        line_runs = self._backtick_runs(self.line)
        if self.par_runs % 2 == 1 and self.par_open:
            return line_runs % 2 == 0
        return line_runs % 2 == 1

def ends_in_a_quote(parser) -> bool:
    """The answer so far ends just inside a quote the model opened: one quote character whose count on its line is
    odd. A quote that closes one, as at the end of an answer wrapped in quotes, opens nothing: a quote right after `.`,
    `!` or `?`, or a double quote after other text or alone on its line that pairs the answer's unescaped double
    quotes. After a space, a tab, `(`, `[`, `{`, `:`, `=` or `,` the line's own count decides, whatever came before.
    From the parser's `line` and `dquotes` (a parser without a `line` never ends in a quote). A turn-end marker coming
    inside the quote is the text the model writes about, not the end of its turn. An apostrophe inside a word is no
    quote at all: `It's called 'strata'` ends after the pair of quotes, not inside a third one. Nor is a single or
    double quote right after a digit: it is a measure (`6'9"`)."""
    line = getattr(parser, "line", "")
    if not line or line[-1] not in ('"', "'", "`"):
        return False
    quote = line[-1]
    if len(line) - len(line.rstrip(quote)) != 1:
        return False                                          # ``` or "" is no opening quote
    before = line[-2:-1]
    if quote != "`" and (before in (".", "!", "?") or before.isdigit()):
        return False                                          # it closes the sentence's quote, or marks a measure
    if (quote == '"' and before not in (*_QUOTE_OPENERS, "=", ",")
            and (getattr(parser, "dquotes", 0) + len(_DQUOTE.findall(line))) % 2 == 0):
        return False                                          # it closes a quote an earlier line opened
    # an apostrophe inside a word is no quote: "it's called 'strata'" holds ONE pair of quotes and an apostrophe, so
    # the line does not end inside a quote, and a turn-end marker there ends the turn.  Single quotes after a word
    # ("print(f'", "James'") still open one, as the line's own count says.
    counted = _APOSTROPHE.sub("", line) if quote == "'" else line
    return counted.count(quote) % 2 == 1


class OutputParser(CodeTracker):
    """Incremental parser of model text: feed deltas, get events; a split tag is held until complete."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self.lead = False
        # A call written inside the thinking ends it (Qwen's own parsers take one). Text the model goes on to write
        # before its `</think>` is still its thinking, and that tag is not the answer's; the reply is past the thinking
        # all the same (the state is "content"), so a turn that ends on its call is not closed and written again.
        self.think_open = False      # a call ended the thinking before its `</think>`
        self.rtail = ""              # the last reasoning characters sent (the mention check's context)
        self.schemas = {t.get("name"): t for t in tools or []}
        self.openers = (self.call_open,) if self.schemas else ()    # no tools offered: a call is text as written
        # stream_tools: also report a call while it is written ("tool_start", "tool_args" pieces) before "tool_call"
        self.stream_tools = stream_tools
        self.tags = call_tags(self.call_close, self.call_open, self.think_close)    # an answer's call: _open_call
        self._reset_track()          # code fence, current line, backtick runs, indented-block state, double quotes
        self._reset_scan()

    trim_newlines = True        # newlines after </think> and before a call are not the answer's text (those after a call never are)
    think_close, call_open, call_close = THINK_END, CALL_START, CALL_END   # the tags as the fed text spells them
    # by_id: the tags are the Detokenizer's marks of control tokens, so each one is the model's token and text that
    # spells a tag is text: no tag is a mention (quoted or in code), a call opens on its tag and ends on the next close
    by_id = False
    capped = False              # the token cap ended the output: its end shows nothing about an open call
    calls_guarded = False       # the tool grammar holds the calls behind the thinking: none of their tags is left out
    # A call written inside the thinking is held until the output behind it says whether the thinking ends there or
    # goes on, which makes the call one the model only considered: thinking text.
    hold_thought_calls = False
    thought_call = False        # the open call is such a call: nothing of it has gone out (state "call")
    _bare = False               # only blanks stand behind the open call's tag so far (_skip_openers)

    _call_parts: list[str] | None = None
    _call_check: bool = False       # a tag arrived that may end the open call: look for its end
    _call_tail: str = ""
    _scan_tail: str | None = None
    _param_has_end: bool = False
    _param_wait_tags: bool = False
    _param_wait_call: bool = False      # ... and only the end of the call decides, not its next tag
    _value_check: bool = False          # a tag arrived that may end the open text value: look before more of it goes out
    _param_tail: str = ""

    def _reset_scan(self):
        self.sp = 0                  # consumed part of self.buf (the call body)
        self.ss = "name"             # name -> between -> str|raw -> ... -> done
        self.scall = None            # the ToolCall being streamed
        self.sfirst = True
        self.sjson = []              # the pieces of its arguments' JSON sent so far
        self.sowed = frozenset()     # the parameters the tool requires and the call did not have so far
        self.sspare = frozenset()    # all it takes and the call did not have
        self.snext = self.sheld = ()     # their opening tags, and all the tags that can end the value being written
        self.sval_started = False
        self.sdeclared = {}
        self.spname = ""
        self.svstart = 0
        self._call_parts = []
        self._call_check = False
        self._call_tail = ""
        self._scan_tail = None
        self._param_has_end = False
        self._param_wait_tags = False
        self._param_wait_call = False
        self._value_check = False
        self._param_tail = ""

    @property
    def buf(self) -> str:
        if self._call_parts:
            self._buf += "".join(self._call_parts)
            self._call_parts.clear()
        return self._buf

    @buf.setter
    def buf(self, value: str) -> None:
        self._buf = value
        if self._call_parts:
            self._call_parts.clear()
        if self.state == "call":
            self._look_for_end(value)
            self._scan_tail = None
            rem = value[self.sp:]
            self._param_has_end = PARAM_END in rem
            self._param_wait_tags = False
            self._param_tail = rem[-(len(PARAM_END) - 1):]

    def _value_held(self, rest: str) -> int:
        """How much of the end of `rest`, a string value still being written, may be the start of what ends it: its
        `</parameter>`, or the tags behind a value whose `</parameter>` was left out."""
        m = self.tags.held.search(rest)
        return max(len(rest) - m.start() if m else 0, self._hold(rest, self.sheld))

    def _value_end(self, at: int, final: bool, closed: bool) -> ValueEnd:
        """Where the value that starts at self.buf[at] ends (value_end). `closed`: self.buf ends with the call's close."""
        return value_end(self.buf[at:], self.spname.strip(), self.tags.one() if closed else self.tags,
                         self.sdeclared.get(self.spname), final=final, ended=(closed or not self.capped) if final else None,
                         owed=self.sowed, spare=self.sspare, tools=self.schemas, props=self.sdeclared)

    def _scan(self, final: bool = False, closed: bool = False) -> list[Event]:
        """Advance the streaming view of the call body. `closed`: it is the whole call, up to its close."""
        if not final and self._param_wait_tags:
            return []
        out = []

        def args(s):
            if s:
                self.sjson.append(s)
                out.append(Event("tool_args", s, call=self.scall))
        while True:
            if self.ss == "name":
                rest = self._scan_tail if self._scan_tail is not None else self.buf[self.sp:]
                a = len(rest) - len(rest.lstrip())
                if not rest.startswith(FUNC_START, a):
                    if not FUNC_START.startswith(rest[a:]):          # no call: parse_tool_call refuses it at its end
                        self.ss, self._scan_tail = "none", None
                    return out
                b = rest.find(">", a)
                if b < 0:
                    return out
                name = rest[a + len(FUNC_START):b]
                tool = self.schemas.get(name)
                self.scall = ToolCall(name=name, arguments={})
                self.sdeclared, self.sowed = _tool_properties(tool), required_parameters(tool)
                self.sspare = frozenset(self.sdeclared)
                out.append(Event("tool_start", call=self.scall))
                args("{")
                self.sp += b + 1
                self.ss = "between"
                if self._scan_tail is not None:
                    self._scan_tail = rest[b + 1:]
            elif self.ss == "between":
                rest = self._scan_tail if self._scan_tail is not None else self.buf[self.sp:]
                stripped = rest.lstrip()
                if not stripped.startswith((PARAM_START, FUNC_END)):
                    # text where a tag was left out is no argument: on to the next tag. The call's close and what
                    # follows a call are not the scan's: call_span ends the call there
                    m = self.tags.step.search(stripped)
                    if m is not None and m.group() in (PARAM_START, FUNC_END):
                        stripped = stripped[m.start():]
                    elif m is None and not final:
                        stripped = stripped[len(stripped) - self._hold(stripped, (PARAM_START, FUNC_END)):]
                self.sp += len(rest) - len(stripped)
                if self._scan_tail is not None:
                    self._scan_tail = stripped
                if stripped.startswith(PARAM_START):
                    b = stripped.find(">")
                    if b < 0:
                        return out
                    pname = stripped[len(PARAM_START):b]
                    args(("" if self.sfirst else ",") + json.dumps(pname) + ":")
                    self.sfirst = False
                    self.sp += b + 1
                    self.spname = pname
                    self.sowed, self.sspare = self.sowed - {pname.strip()}, self.sspare - {pname.strip()}
                    after_hdr = stripped[b + 1:]
                    text, null = _text_kinds(self.sdeclared.get(pname))
                    if text and not null:
                        args('"')
                        self.ss, self.sval_started = "str", False
                        self._param_has_end = False
                        self._param_wait_tags = False
                        self._scan_tail = after_hdr
                        self._value_check = not (self.by_id or self.tags.alone) and self.tags.news.search(after_hdr) is not None
                        self.snext = () if self.tags.guarded else tuple(f"{PARAM_START}{n}>" for n in sorted(self.sowed))
                        self.sheld = (PARAM_END, FUNC_END, *(() if self.by_id else (self.call_close,)), *self.snext)
                    else:
                        self.ss = "raw"
                        self._scan_tail = None
                        self._param_has_end = PARAM_END in after_hdr
                        self._param_wait_tags = False
                        self._param_tail = after_hdr[-(len(PARAM_END) - 1):]
                elif stripped.startswith(FUNC_END):
                    args("}")
                    self.sp += len(FUNC_END)
                    self.ss = "done"
                    self._scan_tail = None
                    self._param_has_end = False
                    self._param_wait_tags = False
                    self._param_tail = ""
                else:
                    return out          # a tag still arriving: wait
            elif self.ss == "str":
                if not final and self._scan_tail is not None and not self._param_has_end:
                    rest = self._scan_tail
                    if not self.sval_started:
                        if not rest:
                            return out
                        if rest[0] == "\n":          # the leading newline is not part of the value
                            self.sp += 1
                            rest = rest[1:]
                        self.sval_started = True
                        self.svstart = self.sp
                    tagged = "<" in rest
                    if not tagged or not self._value_check and PARAM_END not in rest and not any(tag in rest for tag in self.snext):
                        safe = len(rest) - self._value_held(rest) if tagged else len(rest)
                        if safe > 0 and rest[safe - 1] == "\n":   # maybe the newline before </parameter>
                            safe -= 1
                        if safe > 0:
                            args(json.dumps(rest[:safe])[1:-1])
                            self.sp += safe
                            rest = rest[safe:]
                        self._scan_tail = rest
                        return out
                buf = self.buf
                rest = buf[self.sp:]
                if not self.sval_started:
                    if not rest:
                        return out
                    if rest[0] == "\n":          # the leading newline is not part of the value
                        self.sp += 1
                        rest = rest[1:]
                    self.sval_started = True
                    self.svstart = self.sp
                sent = self.sp - self.svstart
                found = self._value_end(self.svstart, final, closed)
                if found.end >= 0:
                    value = rest[:max(found.end - sent, 0)]
                    if value.endswith("\n"):
                        value = value[:-1]
                    args(json.dumps(value)[1:-1] + '"')
                    self.sp = self.svstart + found.next
                    self.ss = "between"
                    self._param_has_end = False
                    self._param_wait_tags = False
                    self._scan_tail = buf[self.sp:]
                    continue
                safe = len(rest) - self._value_held(rest)
                if found.end == -2 and PARAM_END in rest:
                    safe = rest.find(PARAM_END)      # an undecided </parameter> is held from its start
                if found.end == -2 and found.next >= 0:     # the call may be over there, or its next parameter start
                    safe = min(safe, max(found.next - sent, 0))
                self._value_check = self._value_check and found.end == -2
                if safe > 0 and rest[safe - 1] == "\n":   # maybe the newline before </parameter>
                    safe -= 1
                if safe > 0:
                    args(json.dumps(rest[:safe])[1:-1])
                    self.sp += safe
                rem = buf[self.sp:]
                self._hold_scan(found, rem, final)
                self._scan_tail = None if self._param_has_end else rem
                return out
            elif self.ss == "raw":
                if not final and not self._param_has_end:
                    return out
                buf = self.buf
                found = self._value_end(self.sp, final, closed)
                if found.end < 0:
                    if not final and (found.end == -1 or found.wait):
                        self._hold_scan(found, buf[self.sp:], final)
                        self._param_has_end = found.end != -1
                    return out
                args(self._raw_json(buf[self.sp:self.sp + found.end]))
                self.sp += found.next
                self.ss = "between"
                self._param_has_end = False
                self._param_wait_tags = False
                self._scan_tail = buf[self.sp:]
            else:
                return out                  # done, or no call at all

    def _hold_scan(self, found: ValueEnd, rest: str, final: bool) -> None:
        """The value goes on with `rest`: what the scan waits for before it reads again."""
        self._param_has_end = PARAM_END in rest or found.wait == "call"
        self._param_wait_tags = bool(not final and found.wait)
        self._param_wait_call = found.wait == "call"
        self._param_tail = rest[-(len(PARAM_END) - 1):]

    def _raw_json(self, value: str) -> str:
        """The JSON of a value that is sent whole: read as its schema declares it."""
        return json.dumps(_decode_param(bare_value(value), self.sdeclared.get(self.spname)), ensure_ascii=False)

    def _close_scan(self) -> list[Event]:
        """Close the JSON of a streamed call that ended without a clean </function>; self.buf ends with its close."""
        if self.scall is None or self.ss == "done":
            return []
        rest = self.buf[self.sp:len(self.buf) - len(self.call_close)]
        tail = ""
        if self.ss == "str":                # nothing in the call ends the value: it is the rest of it
            tail = json.dumps(rest[:-1] if rest.endswith("\n") else rest)[1:]
        elif self.ss == "raw":
            tail = self._raw_json(rest)
        self.ss = "done"
        self.sjson.append(tail + "}")
        return [Event("tool_args", tail + "}", call=self.scall)]

    def _finished_call(self, body: str) -> ToolCall:
        """The finished call: the arguments the client was sent while it was written, else read from `body`. A
        ValueError when it is no call."""
        name = body.strip()[len(FUNC_START):].split(">", 1)[0]
        call = parse_tool_call(body, self.schemas.get(name), self.tags)
        if self.scall is not None:
            call.id = self.scall.id
            try:
                sent = json.loads("".join(self.sjson))
            except (ValueError, RecursionError):
                return call
            if isinstance(sent, dict):
                call.arguments = sent
        return call

    def _reasoning(self, text: str) -> Event:
        """A reasoning event for text going out; remembers its last characters for the mention check, and tracks its
        fences and inline spans: the thinking's own code decides whether a call opener in it is a quotation."""
        self.rtail = (self.rtail + text)[-THINK_QUOTE_WINDOW:] if text else self.rtail
        if text:
            self._track(text)
        return Event("reasoning", text)

    def _quoted_think_end(self, i: int) -> bool | None:
        """Whether the `</think>` at self.buf[i] is the model mentioning the tag while it thinks: inside a pair of
        quotes, right after a quote that opens a quotation, or after a typed `\\n` with a quote just before it, where
        the model writes about the tag and the real end is elsewhere. A quote that closes a sentence precedes the
        real end. None while the character after it has not arrived."""
        context = self.buf[:i] if i >= 2 else self.rtail + self.buf[:i]
        # A tag inside a quoted string the thinking opened on its line, as in a quoted test string, can sit far from
        # its opening quote. A backtick is no such sign: a real close often follows a stray one.
        line = (self.line + self.buf[:i]).split("\n")[-1]
        if line.strip(" \t") and not self.fence and any(line.count(q) % 2 == 1 for q in ('"', "'")):
            after_here = self.buf[i + len(self.think_close):]
            if not after_here or "\\n".startswith(after_here):
                return None                      # the typed escape, or the character behind it, has not arrived
            if after_here.startswith("\\n"):
                return True                      # a typed escape inside the string: the tag is the model writing about it
        before = context[-1:]
        if before not in ('"', "'", "`"):
            # a real end is followed by a line break, never by a typed escape
            if context[-2:] == "\\n" and any(c in ('"', "'", "`")
                                             for c in context[-THINK_QUOTE_WINDOW:]):
                after = self.buf[i + len(self.think_close):]
                if not after:
                    return None
                return after[0] not in "\r\n"
            return False
        after = self.buf[i + len(self.think_close):]
        if not after:
            return None
        if after[0] == before:                    # the tag inside a pair of quotes
            if before == "`":
                # a fence opening right behind the tag is the answer starting a code block, not a quotation:
                # "`30 2 * * 0 job`" + tag + "```" and "```" + tag + "```\n". While the run behind the tag is
                # shorter than three and nothing else has arrived, it may still be a pair of quotes.
                run = len(after) - len(after.lstrip("`"))
                if run == len(after) and run < 3:
                    return None
                if run >= 3:
                    return False
            return True
        # only a quote that opens a quotation quotes the tag; one that closes a sentence precedes the real end
        opens = context[-2:-1] in ("", "\n", *_QUOTE_OPENERS)
        return opens and after[0] not in "\r\n"

    def _hold(self, text: str, tags: tuple[str, ...]) -> int:
        return hold_back(text, tags)

    def _look_for_end(self, text: str) -> None:
        """The open call's text so far: whether a tag that may end the call is in it."""
        self._call_check = self.tags.news.search(text) is not None
        self._call_tail = self.tags.tail(text)

    def _open_call(self, i: int) -> None:
        """Enter the call whose opening tag is at self.buf[i]."""
        if not (self.think_open or self.thought_call):      # the thinking is over: its end tag ends no call any more
            self.tags = call_tags(self.call_close, self.call_open, "", False, self.calls_guarded)
        self.buf = self.buf[self._body_at(self.buf, i):]
        self.state = "call"
        self._skip_openers()

    def _body_at(self, text: str, at: int) -> int:
        """Where the call whose opening tag is at text[at] goes on. The same tag again with only blanks between opens nothing:
        the model wrote it twice (Qwen4 does, behind a sentence), and read as the call's text it cost the call. Up to eight
        more; a longer run is the text of a model that loops."""
        at += len(self.call_open)
        for _ in range(8):
            again = _skip_space(text, at)
            if not text.startswith(self.call_open, again):
                break
            at = again + len(self.call_open)
        return at

    def _skip_openers(self) -> None:
        """_body_at for a tag that arrives after the call was opened: tags read by their token open a call at once."""
        while (body := self.buf.lstrip()).startswith(self.call_open):
            self.buf = body[len(self.call_open):]
        self._bare = not body
        self._look_for_end(self._buf)
        self._scan_tail = self._buf

    def _awaits_call(self, rest: str) -> bool:
        """Whether `rest`, the text behind an opening tag, may still become a function's name or the tag again."""
        return any(len(rest) < len(tag) and tag.startswith(rest) for tag in (FUNC_START, self.call_open))

    def _dropped(self, final: bool) -> int | None:
        """How much of self.buf the thinking dropped: the held call, the calls right behind it and no more, because the
        thinking goes on after them. 0: it ends there -- `</think>` or the end of the output follows -- so they are
        calls. None: not known yet. The token cap shows no end: what would have followed is unknown."""
        text, at = self.buf, 0
        while True:
            span = call_span(text[at:], self.tags, final, self.capped, self.schemas)
            if span is None:                                # the output ends inside a call: settled as any other cut call
                self._call_check = self.tags.awaits_name(text)
                return 0 if final else None
            stop = at + span[1]
            rest = text[stop:].lstrip()
            if rest.startswith(self.call_open):
                body = self._body_at(rest, 0)
                name = rest[body:].lstrip()
                if name.startswith(FUNC_START):
                    at = len(text) - len(rest) + body
                    continue
                if self._awaits_call(name):
                    return 0 if final else None
            if rest.startswith(self.think_close) or final and not rest and not self.capped:
                return 0
            if not final and (self.think_close.startswith(rest) or self.call_open.startswith(rest)):
                return None
            return stop

    def _settle_thought(self, final: bool) -> list[Event] | None:
        """Go on with the held call as a call, or as the thinking's text; None while that is not known."""
        stop = self._dropped(final)
        if stop is None:
            return None
        self.thought_call = False
        if not stop:
            self.think_open = True
            self._reset_track()
            self._look_for_end(self.buf)
            self._scan_tail = None
            return []
        return self._drop_thought(stop)

    def _drop_thought(self, stop: int) -> list[Event]:
        """The held call, self.buf up to `stop`, is the thinking's text."""
        self.thought_call = False
        text = self.call_open + self.buf[:stop]
        self.state, self.buf = "content" if self.think_open else "reasoning", self.buf[stop:]
        self._reset_scan()
        # code the call's values hold is not the thinking's own: only the call's last line stands before what follows
        self._track(self.call_close)
        self.rtail = (self.rtail + text)[-THINK_QUOTE_WINDOW:]
        return [Event("reasoning", text)]

    def end_turn(self) -> list[Event]:
        """The model ended its turn. A held call the thinking dropped, or one that breaks off here, goes out as text before
        finish(), so that the server can close the thinking for an answer; everything else waits for finish()."""
        if not self.thought_call:
            return []
        if call_span(self.buf, self.tags, True, False, self.schemas) is None:
            return self._drop_thought(len(self.buf))
        return self.feed("", final=True) if self._dropped(True) else []

    def feed(self, delta: str, *, final: bool = False) -> list[Event]:
        if self.state == "call":
            if delta:
                chunk = self._call_tail + delta
                news = self.tags.news.search(chunk) is not None
                self._call_check = self._call_check or news
                self._call_tail = self.tags.tail(chunk)
                self._value_check = self._value_check or news and not (self.by_id or self.tags.alone)
                self._call_parts.append(delta)
                if self.stream_tools and not self.thought_call:
                    if self._param_wait_tags:
                        if not self._param_wait_call:
                            pchunk = self._param_tail + delta
                            self._param_tail = pchunk[-(len(PARAM_END) - 1):]
                            if news or PARAM_END in pchunk:
                                self._param_wait_tags = False
                    elif self.ss == "raw":
                        if not self._param_has_end:
                            pchunk = self._param_tail + delta
                            if PARAM_END in pchunk:
                                self._param_has_end = True
                            self._param_tail = pchunk[-(len(PARAM_END) - 1):]
                    elif self._scan_tail is not None:
                        self._scan_tail += delta
            if (self.thought_call or not self.stream_tools) and not final and not self._call_check:
                return []
        else:
            if self._call_parts:
                self._buf += "".join(self._call_parts)
                self._call_parts.clear()
            self._buf += delta
        out: list[Event] = []
        while True:
            if self.state == "reasoning" or (self.state == "content" and self.think_open):
                if self.lead:                                   # newlines after the call
                    stripped = self.buf.lstrip("\r\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                i = self.buf.find(self.think_close)
                c = self.buf.find(self.call_open) if self.openers else -1
                if 0 <= c and (i < 0 or c < i):
                    # A call the model wrote inside its thinking ends the thinking, as Qwen's own parsers take one:
                    # at the start of a line, outside code, with the `\n<function=` behind it. A tag the thinking
                    # mentions in a sentence, in code, or without a name behind it is text the model writes about.
                    snap = self._snap()
                    self._track(self.buf[:c])
                    opens = not self._in_code() and not self.line.strip()
                    self._restore(snap)
                    rest = self.buf[self._body_at(self.buf, c):].lstrip() if opens else ""
                    if opens and self._awaits_call(rest):
                        return out                  # the name has not arrived: hold until it does
                    if not (opens and rest.startswith(FUNC_START)):
                        out.append(self._reasoning(self.buf[:c + len(self.call_open)]))
                        self.buf = self.buf[c + len(self.call_open):]
                        continue
                    if c:
                        out.append(self._reasoning(self.buf[:c]))
                    self.lead, self.thought_call = False, self.hold_thought_calls
                    if not self.thought_call:
                        self.think_open = True
                        self._reset_track()
                    self._open_call(c)
                    continue
                if i < 0:
                    keep = self._hold(self.buf, (self.think_close, *self.openers))
                    if len(self.buf) > keep:
                        out.append(self._reasoning(self.buf[:len(self.buf) - keep]))
                        self.buf = self.buf[len(self.buf) - keep:]
                    return out
                quoted = False if self.by_id else self._quoted_think_end(i)
                if quoted is None:                   # held like a partial tag until the character after it is here
                    if i:
                        out.append(self._reasoning(self.buf[:i]))
                        self.buf = self.buf[i:]
                    return out
                if quoted:                           # a quoted tag is reasoning text
                    out.append(self._reasoning(self.buf[:i + len(self.think_close)]))
                    self.buf = self.buf[i + len(self.think_close):]
                    continue
                if i:
                    out.append(self._reasoning(self.buf[:i]))
                self.buf = self.buf[i + len(self.think_close):]
                self.state, self.lead, self.think_open = "content", self.trim_newlines, False
                # The answer's own text starts here; a fence the thinking ended inside still holds it, so the
                # answer's fence lines pair up as the model wrote them. `</think>` ends the thinking's last line: a
                # closing fence written right before it ("```</think>") closes.
                self._track("\n")
                self._reset_track(keep_fence=True)
            elif self.state == "content":
                if self.lead:                                   # newlines after </think> or a call
                    stripped = self.buf.lstrip("\r\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                i = self.buf.find(self.call_open) if self.openers else -1
                if i < 0:
                    # hold a partial tag and the newlines before it: a following tool call drops them
                    j = len(self.buf) - self._hold(self.buf, self.openers)
                    while self.trim_newlines and j > 0 and self.buf[j - 1] in "\r\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                # an opener inside a code fence or inline code is a quoted example: text, decided by the text before it.
                # A fence the thinking left open quotes nothing in the answer: a thinking cut inside a code block (at
                # its budget, or by the model) is followed by a real call far more often than the answer goes on in
                # that block to quote one, and the call went out as text (the agent stopped there). The answer's own
                # block, or a fence it closed after writing a line of the thinking's, counts again.
                if not self.by_id:
                    snap = self._snap()
                    self._track(self.buf[:i])
                    in_code = self._in_code()
                    self._restore(snap)
                    if in_code:
                        out.append(Event("content", self._track(self.buf[:i + len(self.call_open)])))
                        self.buf = self.buf[i + len(self.call_open):]
                        continue
                    rest = self.buf[self._body_at(self.buf, i):].lstrip()
                    if self._awaits_call(rest):
                        return out                  # the name has not arrived: hold until it does
                    if not rest.startswith(FUNC_START):
                        # a tag the answer names but no call follows: the text it writes, like a quoted one
                        out.append(Event("content", self._track(self.buf[:i + len(self.call_open)])))
                        self.buf = self.buf[i + len(self.call_open):]
                        continue
                if i and (self.buf[:i].strip() or not self.trim_newlines):
                    out.append(Event("content", self._track(self.buf[:i].rstrip("\r\n") if self.trim_newlines else self.buf[:i])))
                self._end_line(self.buf[:i].endswith("\n"))
                self._open_call(i)
            elif self.thought_call:
                settled = self._settle_thought(final)
                if settled is None:
                    return out
                out += settled
            else:
                if self._bare:
                    self._skip_openers()
                span = call_span(self.buf, self.tags, final, self.capped, self.schemas) if final or self._call_check else None
                if span is None:
                    if not final:               # look again at the next tag, or at once where a tag is still arriving
                        self._call_check = self._call_check and self.tags.awaits_name(self.buf)
                    if self.stream_tools:
                        out += self._scan(final=final)
                    return out
                whole, (end, after) = self.buf, span
                body = whole[:end]
                if self.think_open and self.scall is None and broken_off(whole, span):
                    out.append(Event("reasoning", self.call_open + body))
                    self._buf = whole[after:]
                    self._reset_scan()
                    self.state, self.lead = "content", True
                    continue
                if self.stream_tools:
                    # scan only the call, closed: its </tool_call> tells a quoted close inside a value
                    self._buf = body + self.call_close
                    self._scan_tail = None
                    out += self._scan(final=True, closed=True)
                    out += self._close_scan()
                self._buf = whole[after:]
                try:
                    out.append(Event("tool_call", call=self._finished_call(body)))
                except ValueError:
                    out.append(Event("reasoning" if self.think_open else "content", self.call_open + whole[:after]))
                self._reset_scan()
                self.state, self.lead = "content", True

    def finish(self, capped: bool = False) -> list[Event]:
        """End of generation: flush what is held (an unterminated call becomes content; an announced one is left
        unfinished with no "tool_call").  `capped`: the token cap ended the output, so an unterminated call is cut,
        not text, and is dropped as the other dialects' parsers drop one."""
        self.capped = capped
        out = self.feed("", final=True)
        if self.state == "call" and (capped or self.stream_tools and self.scall is not None):
            self.buf, self.state = "", "content"
            self._reset_scan()
            return out
        thinks = self.state == "reasoning" or (self.state == "content" and self.think_open)
        if capped and self.schemas and self.state == "content" and not thinks:
            # an opener still held for the function's name: the cap cut the call before the parser entered it
            at = self.buf.find(self.call_open)
            if at >= 0 and self._awaits_call(self.buf[self._body_at(self.buf, at):].lstrip()):
                self.buf = self.buf[:at].rstrip("\r\n") if self.trim_newlines else self.buf[:at]
        if thinks and self.buf == self.think_close:     # the output ends on a held tag: the thinking's end
            self.buf, self.state, self.think_open = "", "content", False
        if self.buf:
            kind = "reasoning" if thinks else "content"
            text = self.buf if self.state != "call" else self.call_open + self.buf
            out.append(Event(kind, text))
            self.buf = ""
        return out
