"""Tool-call markup in the answer that never became a call: detected, reported, and written once more.

A reply can end in `<tool_call>` markup the parser read as text: a name that is no tool, a block cut off, or a block
inside a code fence the reply left open.  The client then gets markup where it expected a call, and an agent loop stops
there.  The hold below keeps the answer's text from such an opener until the reply shows whether it was a call, so the
reply's end can be written again in place of it (`tool_retry_note`), and the tail is named in the request's done line
when it cannot be. If the retry stops or reaches its token limit without an answer or a call, the server sends
the original tail as text.
"""
from __future__ import annotations

import re

from serve.frontend import CALL_END, CALL_START, FUNC_END, FUNC_START, Event

TOOL_RETRY_MIN_ROOM = 64        # output tokens the retry needs after its note
_OPENER = re.compile(r"<tool_call>|<function=")
_DSML = "<\uff5cDSML\uff5c"
# What stands on the line of a `<tool_call>` the answer writes about, as in "<tool_call> opens a call" or "<tool_call>: the tag":
# a mark or a letter that begins neither a call nor a tool's name, or a word with more words behind it.
_PROSE = re.compile(r"""[ \t]*(?:[^\s\w<{\["'`*]|(?=[^\x00-\x7f])\S|(?<=[ \t])\w[^\s<>{}()\[\]="]*[ \t]+[^\s<{\["'`*])""")
# its start: not known yet which of the two it is
_PROSE_OR_NAME = re.compile(r'[ \t]*|[ \t]+\w[^\s<>{}()\[\]="]*[ \t]*')
_PROSE_WITHIN = 80              # characters behind the tag that are looked at for it
# What a call begins with behind the tag, however wrong: a tag, JSON, a code fence, or a name with its arguments right behind it.
_CALL_BEGINS = re.compile(r"""\s*(?:<(?![-!=\s])|\{|\[\s*[{"]|```|["'`]?[\w.-]+(?:\(|["'`]?\s*(?:[:=,]\s*)?\{\s*["}]))""")
_LEAD = re.compile(r"""\s*["'`*]*(?:call|use|run|invoke|function|tool|name)\b["'`*]*\s*[:=]?\s*["'`*]*""", re.IGNORECASE)   # before a tool's name
# what follows a tool's name where the answer writes about the tag after all: plain words up to the line's end, then a blank line and
# a paragraph that begins with a word and holds the end of a sentence. No path, option, value or code is such a line.
_PROSE_GOES_ON = re.compile(r"""["'`*]*(?:[ \t]+[^\W\d_][^\W\d_'\u2019-]*[,;"'`*]*)+[.:!?]?[ \t]*\r?\n[ \t]*\r?\n\s*[^\W\d_]+,?[ \t][^\n]*\w[.!?:](?:\s|\Z)""")
# a call with both its ends, as an answer shows one
_WHOLE_CALL = re.compile(r"<tool_call>\s*<function=[^<>\n]+>.*?</function>\s*</tool_call>", re.DOTALL)
_BLANKS = re.compile(r"\s*")
_CLOSE_TAIL = max(len(CALL_END), len(FUNC_END)) - 1


def _line_start(text: str, at: int) -> bool:
    if at > len(text):
        at = len(text)
    if at <= 0:
        return True
    prev = text[at - 1]
    if prev == "\n":
        return True
    if prev != " " and prev != "\t":
        return False
    nl = text.rfind("\n", 0, at)
    start = nl + 1
    if text[start] != " " and text[start] != "\t":
        return False
    return not text[start:at].strip(" \t")


def _advance_code_span(text: str, start: int, end: int, span: int, tick_run: int) -> tuple[int, int]:
    """Update inline Markdown code-span state over `text[start:end]`.
    `span` is the delimiter length of the open span (0 when outside one); `tick_run` carries a trailing backtick run
    across chunk boundaries so split delimiters such as double backticks match as one run."""
    i = start
    while i < end:
        ch = text[i]
        if ch == "\n":
            if tick_run:
                span = tick_run if span == 0 else (0 if tick_run == span else span)
                tick_run = 0
            span = 0
            i += 1
        elif ch == "`":
            tick_run += 1
            i += 1
        else:
            if tick_run:
                span = tick_run if span == 0 else (0 if tick_run == span else span)
                tick_run = 0
            i += 1
    return span, tick_run


def _inline_backticks(text: str, at: int) -> bool:
    """True when `at` sits inside an unclosed inline Markdown backtick span on its line."""
    nl = text.rfind("\n", 0, at)
    span, run = _advance_code_span(text, nl + 1, at, 0, 0)
    if run:
        span = run if span == 0 else (0 if run == span else span)
    return span != 0


def _call_behind(text: str, at: int, end: int) -> bool | None:
    """Whether a call follows the `<tool_call>` at text[at], which stands inside a line: DSML markup, or a `<function=` on a line of
    its own. None while what has arrived up to `end` may still become one."""
    pos = _BLANKS.match(text, at + len(CALL_START), end).end()
    rest = text[pos:min(end, pos + len(FUNC_START))]
    for tag, may in ((_DSML, True), (FUNC_START, _line_start(text, pos))):
        if may and rest.startswith(tag):
            return True
        if not rest or may and tag.startswith(rest):
            return None
    return False


def _last_opener(text: str, needle: str, start: int, end: int) -> int:
    """Rightmost index in [start, end) where `needle` starts a block: at a line start, or (for `<tool_call>`) mid-line
    outside inline backticks when a call follows it (-1: none)."""
    pos = text.rfind(needle, start, end)
    while pos >= 0:
        if _line_start(text, pos):
            return pos
        if needle == CALL_START and _call_behind(text, pos, end) and not _inline_backticks(text, pos):
            return pos
        pos = text.rfind(needle, start, pos)
    return -1


def _names_a_tool(behind: str, tools, whole: bool = False) -> bool:
    """Whether the text behind a `<tool_call>` begins with a tool the request offers, as a call written in words does:
    `bash ls -la`, `bash: ls`, `call bash`, "function: bash". `whole`: the reply ends with `behind`. Then it does not where only
    words follow the name on its line and whole paragraphs behind that: "bash is what the tag needs" is about the tag."""
    lead = _LEAD.match(behind)
    for rest in {behind.lstrip("\"'`* \t\r\n"), behind[lead.end():] if lead else ""}:
        if any(rest.startswith(name) and not re.match(r"[\w-]", rest[len(name):len(name) + 1])
               and not (whole and _PROSE_GOES_ON.match(rest, len(name))) for name in tools):
            return True
    return False


def _clear_prose(behind: str, tools) -> bool:
    """Whether the start of a line behind a `<tool_call>` shows already that the answer writes about the tag."""
    if _PROSE.match(behind) is None or _LEAD.match(behind) or _names_a_tool(behind, tools):
        return False
    first = behind.lstrip(" \t")[:1]
    return first.isascii() or not any(name.startswith(first) for name in tools)


def _names_the_tag(text: str, at: int, end: int, tools=()) -> bool:
    """True when the `<tool_call>` at `at` is one the answer writes about: up to `end` words follow that begin neither like a
    call nor with the name of a tool, and no closer (a closed block around words is a call that cannot be read, unless
    the tag's own line says otherwise)."""
    behind = text[at + len(CALL_START):end]
    if not behind.strip() or _CALL_BEGINS.match(behind) or _names_a_tool(behind, tools, CALL_END not in behind):
        return False
    return CALL_END not in behind or _clear_prose(behind[:_PROSE_WITHIN], tools)


def markup_names(text: str) -> list[str]:
    """The tool names written in `<function=NAME>` openers of a piece of text."""
    return [m.group(1).strip() for m in re.finditer(r"<function=([^<>\n]+?)>", text)]


def dead_markup_tail(text: str, tools=()) -> tuple[int, str] | None:
    """The tool-call markup a reply's text ends in: (where the run of blocks at the end starts, why it is no call), or
    None when the text does not end in one.  A block opens with `<tool_call>` (or a bare `<function=`) at the start of a
    line; the reason is "cut_off" (no closer), "unreadable" (it closed and the parser read no call), or "fence" (a code
    fence the reply left open around it, so the parser took it for an example).  Text after a block's closer means the
    reply went on, and so do words about the tag: None.  `tools`: the names the request offers, which tell the two apart."""
    s = text.rstrip()
    start, reason, end = None, None, len(s)
    while True:
        if reason is not None and _line_start(s, start) and not (s.endswith(CALL_END, 0, end) or s.endswith(FUNC_END, 0, end)):
            break
        iw = _last_opener(s, CALL_START, 0, end)
        ib = _last_opener(s, FUNC_START, iw + 1, end)
        named = iw >= 0 and _names_the_tag(s, iw, end, tools)
        bare = ib >= 0 and (iw < 0 or named or s.find(CALL_END, iw, ib) >= 0)
        i = ib if bare else iw
        if i < 0 or named and not bare:
            break
        closer = FUNC_END if bare else CALL_END
        k = s.find(closer, i, end)
        if k >= 0 and k + len(closer) < end:
            break                                   # the block closed and text follows it: not the reply's end
        closed = k >= 0
        if reason is None:
            reason = "unreadable" if closed or s.endswith(FUNC_END, i, end) else "cut_off"
        elif not closed and _line_start(s, start):
            break                                   # an unclosed block before the last one: the run starts after it, but not inside its text
        start = i
        end = i
        while end > 0 and s[end - 1].isspace():
            end -= 1
    if start is None:
        return None
    if s.count("```", 0, start) % 2:
        return start, "fence"                       # the reply left a code fence open: the block is inside it
    return start, reason


def tool_retry_note(reason: str, names: list[str], declared: list[str]) -> str:
    """The user turn the one retry reads: why the call was not run, the tools that exist, and the form to write."""
    what = {"rejected": "it names " + ", ".join(f"`{x}`" for x in names) + ", which is not one of the tools you can call",
            "fence": "it was written inside a code fence that was never closed, so it was read as an example",
            "cut_off": "it was cut off before its end",
            "unreadable": "it is not in a form that can be read"}.get(reason, "it is not in a form that can be read")
    listed = ", ".join(declared[:40]) + (f" and {len(declared) - 40} more" if len(declared) > 40 else "")
    example = f"{CALL_START}\n{FUNC_START}TOOL_NAME>\n<parameter=PARAMETER_NAME>\nvalue\n</parameter>\n{FUNC_END}\n{CALL_END}\n"
    return (f"[Basalt server] Your last reply ended with a tool call that was not run: {what}. The tools you can call "
            f"are: {listed}. Write the call again, on a line of its own and outside any code fence, in this form:\n"
            f"{example}"
            "or answer in plain text if no tool is needed.")


class ToolMarkupHold:
    """The answer's text from a tool-call opener at the start of a line is held back until the reply goes on past the
    block, or on the opener's line with words about the tag (then it goes out as it is), or ends in it (then the server
    may write the reply's end again, once, in place of it).  Disarmed it holds nothing; it always keeps the text it sent,
    for the done line's report."""

    def __init__(self, armed: bool, tools=(), by_id: bool = False):
        self.armed = armed
        self.by_id = by_id                 # the model calls with the tag's own token (OutputParser.by_id)
        self.shown = False                 # the reply ends in a call it only shows (dead_tail)
        self.tools = tuple(tools)          # the names a call may begin with
        self.held: list[Event] = []
        self._text_parts: list[str] = []
        self._close_tail = ""
        self.closed = False                # a closer is in the held text
        self.sent: list[str] = []
        self.prev = ""                     # the last characters sent (a line start at the reply's start)
        self.fences = 0                    # ``` marks sent so far
        self._code_span = 0                # open inline backtick delimiter length on this line (0: outside)
        self._tick_run = 0                 # trailing backtick count carried across chunk boundaries
        self._probing = False              # possible <tool_call> held until confirmed as line-start or call
        self._probe_line_start = False     # True when the probed opener began at a line start
        self._opened = False               # the held opener is no `<tool_call>` the answer only writes about
        self.calls = False                 # a tool call came out: the reply does not end in dead markup

    @property
    def text(self) -> str:
        parts = self._text_parts
        if not parts:
            return ""
        if len(parts) > 1:
            joined = "".join(parts)
            parts[:] = [joined]
            return joined
        return parts[0]

    @text.setter
    def text(self, value: str) -> None:
        if value:
            self._text_parts[:] = [value]
            self._close_tail = value[-_CLOSE_TAIL:]
        else:
            self._text_parts.clear()
            self._close_tail = ""

    @property
    def mention(self) -> bool:
        """The held text is a `<tool_call>` inside a line, and no call has begun behind it: at the reply's end it is text."""
        return self._probing and not self._probe_line_start

    def dead_tail(self, unread: bool = False) -> tuple[int, str] | None:
        """dead_markup_tail of the held text at the reply's end; None when a call came out, or it is text. With `by_id` a whole
        call behind words on its line is text too, and so are two or more in a row: the parser would have read those the model
        made, so their tags are spelled out, as in "a call has this form: ...". Written again, the call it shows would run. Not so
        when a tag's token went out as text (`unread`): the parser took all behind it for one call, a whole one too."""
        if not self.held or self.calls or self.mention:
            return None
        end, calls = 0, 0
        while self.by_id and not unread and (whole := _WHOLE_CALL.match(self.text, _BLANKS.match(self.text, end).end())):
            end, calls = whole.end(), calls + 1
        if calls < (2 if self._probe_line_start else 1):
            return dead_markup_tail(self.text, self.tools)
        dead = dead_markup_tail(self.text[end:], self.tools)
        self.shown = dead is None
        return dead and (end + dead[0], dead[1])

    def _send(self, ev: Event) -> Event:
        if ev.text:
            self.sent.append(ev.text)
            self.prev = (self.prev + ev.text)[-16:]
            self.fences += ev.text.count("```")
            self._code_span, self._tick_run = _advance_code_span(
                ev.text, 0, len(ev.text), self._code_span, self._tick_run)
        return ev

    def _in_code_span_at(self, text: str, at: int) -> bool:
        span, run = _advance_code_span(text, 0, at, self._code_span, self._tick_run)
        if run:
            span = run if span == 0 else (0 if run == span else span)
        return span != 0

    def _opener(self, text: str) -> tuple[int, bool, bool]:
        """(at, probing, line_start) for a call opener outside a fence in `text`, or (-1, False, False).
        `probing` is True for a partial `<tool_call>` suffix across chunks or a mid-line `<tool_call>` outside inline
        backticks whose following text may still turn out to be a call."""
        if "<" not in text:
            return -1, False, False
        for m in _OPENER.finditer(text):
            at = m.start()
            if (self.fences + text.count("```", 0, at)) % 2 != 0:
                continue
            seen = self.prev + text[:at] if at else self.prev
            if _line_start(seen, len(seen)):
                return at, False, True
            if m.group() != CALL_START:
                continue
            if self._in_code_span_at(text, at):
                continue
            follows = _call_behind(text, at, len(text))
            if follows is not False:            # Cascade-3's parser takes the line breaks before the tag away
                return at, follows is None, False
        max_p = min(len(CALL_START) - 1, len(text))
        for k in range(max_p, 0, -1):
            if not text.endswith(CALL_START[:k]):
                continue
            at = len(text) - k
            if (self.fences + text.count("```", 0, at)) % 2 != 0:
                continue
            seen = self.prev + text[:at] if at else self.prev
            if _line_start(seen, len(seen)):
                return at, True, True
            if not self._in_code_span_at(text, at):
                return at, True, False
        return -1, False, False

    def _clear_held(self) -> None:
        self.held = []
        self.closed = False
        self._probing = False
        self._probe_line_start = False
        self._opened = False
        self._text_parts.clear()
        self._close_tail = ""

    def _push_content(self, text: str, out: list) -> None:
        while text:
            if not self.held:
                at, probing, line_start = self._opener(text) if self.armed else (-1, False, False)
                if at < 0:
                    out.append(self._send(Event("content", text)))
                    return
                if at:
                    out.append(self._send(Event("content", text[:at])))
                text = text[at:]
                self._probing = probing
                self._probe_line_start = line_start
            self.held.append(Event("content", text))
            self._text_parts.append(text)
            if self._probing:
                held = self.text
                if len(held) < len(CALL_START):
                    if CALL_START.startswith(held):
                        return
                elif held.startswith(CALL_START):
                    if self._probe_line_start:
                        self._probing = False
                    else:
                        follows = _call_behind(held, 0, len(held))
                        if follows is None:
                            return
                        self._probing = not follows
                if self._probing:
                    nxt = held.find("<", 1)
                    if nxt < 0:
                        out += self.release()
                        return
                    self._clear_held()
                    out.append(self._send(Event("content", held[:nxt])))
                    text = held[nxt:]
                    continue
            if not self._opened:
                held = self.text
                behind = held[len(CALL_START):][:_PROSE_WITHIN]
                if held.startswith(CALL_START) and _clear_prose(behind, self.tools):     # the tag is text, and on behind it
                    self._clear_held()
                    out.append(self._send(Event("content", CALL_START)))
                    text = held[len(CALL_START):]
                    continue
                self._opened = (not held.startswith(CALL_START) or len(behind) == _PROSE_WITHIN
                                or _PROSE_OR_NAME.fullmatch(behind) is None)
            if not self.closed:                         # until a closer arrives the block is open: held, no scan
                near = self._close_tail + text
                self.closed = CALL_END in near or FUNC_END in near
                self._close_tail = near[-_CLOSE_TAIL:]
            if self.closed and text.strip() and dead_markup_tail(self.text, self.tools) is None:
                held, at = self.text, self.text.rfind(CALL_START)
                tag = held[held.rfind("<"):]            # a tag that comes in pieces right behind the block
                begins = (CALL_START.startswith(tag) or FUNC_START.startswith(tag)) and \
                    held[:-len(tag)].rstrip().endswith((CALL_END, FUNC_END))
                # else a tag right behind it: its call may follow
                if not begins and (at <= 0 or _call_behind(held, at, len(held)) is not None):
                    out += self.release()               # text after the block: the reply goes on
            return

    def push(self, evs: list) -> list:
        out = []
        for ev in evs:
            if ev.kind != "content":
                if ev.kind in ("tool_start", "tool_call"):
                    self.calls = True
                out += self.release()
                out.append(ev)
                continue
            text = ev.text or ""
            if not text:
                if not self.held:
                    out.append(self._send(ev))
                continue
            self._push_content(text, out)
        return out

    def split(self, at: int) -> list:
        """Release the held text up to `at` (the answer's own prose before the markup that is no call) and keep the rest
        held, for the retry that writes the reply's end again."""
        out, taken, rest = [], 0, []
        for i, ev in enumerate(self.held):
            text = ev.text or ""
            if taken + len(text) <= at:
                out.append(self._send(ev))
                taken += len(text)
                continue
            head, tail = text[:at - taken], text[at - taken:]
            if head:
                out.append(self._send(Event("content", head)))
            rest = ([Event("content", tail)] if tail else []) + self.held[i + 1:]
            break
        self.held = rest
        self.text = self.text[at:]
        self.closed = CALL_END in self.text or FUNC_END in self.text
        return out

    def release(self) -> list:
        evs = self.held
        self._clear_held()
        return [self._send(ev) for ev in evs]

    def drop(self) -> str:
        """The held text, dropped: the reply's end is written again in its place."""
        text = self.text
        self._clear_held()
        return text

    def reply_text(self) -> str:
        return "".join(self.sent)
