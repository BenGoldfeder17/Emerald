"""Tool calls in model output: the call tags, tool_choice, parameter decoding and parse_tool_call."""
from __future__ import annotations

import functools
import json
import re
import uuid
from dataclasses import dataclass, field
from typing import NamedTuple

from serve.util.text import READ_LEVELS, read_json


# ------------------------------------------------------------------------------------------------ output parser
@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:24])


@dataclass
class Event:
    kind: str                     # "reasoning" | "content" | "tool_call"
    text: str = ""
    call: ToolCall | None = None


THINK_END = "</think>"
# How far back the quote of an escaped mention ("`\n</think>\n\n`") can sit from the tag.
THINK_QUOTE_WINDOW = 4
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"


PARAM_END = "</parameter>"
# Match the raw tool grammar when deciding whether a parameter close is literal.
_PAST_GAP = re.compile(r"[^ \t\r\n\v\f]|\Z")
FUNC_END = "</function>"
PARAM_START = "<parameter="
FUNC_START = "<function="
_QUOTED_OPEN = re.compile(r"<function=[^<>\s]+>\s*(?:<parameter=|</function>)")
_QUOTED_CALL = re.compile(rf"{CALL_START}\s*{FUNC_START}")
_PARAM_LINE = re.compile(rf"(?:\A|\n){PARAM_START}([^<>\n]+)>")
_JSON_STRING = r'"(?:[^"\\]+|\\.)*(?:"|\\?\Z)'      # one the text ends in counts to the end
_NOT_SPACE = re.compile(r"\S|\Z")
_DQUOTE = re.compile(r'(?<!\\)(?:\\\\)*"')        # a double quote behind an even run of backslashes
_QUOTE_OPENERS = (" ", "\t", "(", "[", "{", ":")      # a quote right after one of these opens a quotation
_APOSTROPHE = re.compile(r"(?<=\w)'(?=\w)")           # the apostrophe INSIDE a word ("it's", "don't")


def _tail(text: str, tag: str) -> str:
    """The end of `text` that may still be the start of `tag`: its last len(tag) - 1 characters."""
    return text[max(len(text) - len(tag) + 1, 0):] if len(tag) > 1 else ""


class CallTags:
    """The tags around a call as a dialect's text spells them, and what follows a call that is over. `by_token`: they
    are marks of control tokens, so a close is always the call's own; as plain text it can stand inside a value.
    `think_end` is empty for a call behind the thinking: nothing ends there any more. `alone`: only the end of the text ends
    a value left unclosed, not a next call or the thinking's end. `guarded`: the tool grammar holds the call, so no tag of it
    is left out."""

    def __init__(self, close: str, opener: str, think_end: str, alone: bool = False, guarded: bool = False):
        self.close, self.opener, self.think_end = close, opener, think_end
        self.alone, self.guarded = alone or guarded, guarded
        self.by_token = close != CALL_END
        shut, follows = re.escape(close), rf"(?:{re.escape(opener)}\s*){{1,9}}{FUNC_START}"     # the model may write the tag twice (body_at)
        if think_end:
            follows += f"|{re.escape(think_end)}"
        self._follows = re.compile(rf"\s*(?:{follows})")
        self.bound = re.compile(rf"{shut}|{follows}")                       # what ends a call after its </function>
        self.step = re.compile(rf"{PARAM_START}|{FUNC_END}|{shut}|{follows}")       # the next tag between two values
        # what can end a value left unclosed: with nothing behind it or the first character of one of these tags
        ahead = rf"(?=\s*(?:[{re.escape(''.join({t[0] for t in (close, opener, think_end) if t}))}]|\Z))"
        self.last = re.compile(rf"{FUNC_END}{ahead}|{shut}{'' if self.by_token else ahead}")
        self.news = re.compile("|".join(re.escape(t) for t in (close, opener, think_end) if t))  # what can end an open call
        # the tags of a call outside the strings of a JSON value, where only a tag that ends the value can stand
        self.outside = re.compile(rf"{_JSON_STRING}|({PARAM_END}|{PARAM_START}[^<>\n]+>|{FUNC_END}|{shut}|{follows})", re.DOTALL)
        self._longest = max(close, opener, think_end, key=len)
        # the end of a text that may still turn out to be the end of an unclosed value
        self.held = re.compile(rf"(?:{FUNC_END}|{shut})(?:\s|{shut}|{re.escape(opener)})*(?:<[/\w=]{{0,12}})?\Z")
        self._awaits = re.compile(rf"{re.escape(opener)}\s*(?:<[a-z=]*)?\Z")

    def is_over(self, text: str, pos: int, ended: bool | None) -> bool | None:
        """Whether what follows `pos` shows that the call before it is over: another call, the end of the thinking or
        the end of the output. None while such a tag may still be arriving. `ended`: the output ended by itself (True),
        was cut (False) or is still being written (None)."""
        at = _skip_space(text, pos)
        if at == len(text):
            return ended
        if self.alone:
            return False
        if self._follows.match(text, pos):
            return True
        if ended is not None:
            return False
        if text.startswith(self.opener, at):
            at = _skip_space(text, self.body_at(text, at))
            rest = text[at:at + len(FUNC_START)]
            return None if FUNC_START.startswith(rest) or self.opener.startswith(text[at:at + len(self.opener)]) else False
        rest = text[at:at + len(self.opener) + len(self.think_end)]
        return None if self.opener.startswith(rest) or self.think_end.startswith(rest) else False

    def body_at(self, text: str, at: int) -> int:
        """Where the call whose opening tag is at text[at] goes on. The same tag again with only blanks between opens nothing:
        the model wrote it twice (Qwen4 does, behind a sentence), and read as the call's text it cost the call. Up to eight
        more; a longer run is the text of a model that loops."""
        at += len(self.opener)
        for _ in range(8):
            again = _skip_space(text, at)
            if not text.startswith(self.opener, again):
                break
            at = again + len(self.opener)
        return at

    def one(self) -> CallTags:
        """These tags for a text that is one call and no more: what stands in it does not end it."""
        return call_tags(self.close, self.opener, self.think_end, True, self.guarded)

    def ends_call(self, text: str, pos: int, ended: bool | None) -> bool | None:
        """is_over for a call with a tag left out, whose close may be missing too. In plain text a value can quote such
        an end, so only the end of the output does without the close."""
        at = _skip_space(text, pos)
        if text.startswith(self.close, at):
            return True if self.by_token else self.is_over(text, at + len(self.close), ended)
        if ended is None and self.close.startswith(text[at:at + len(self.close)]):
            return None
        return self.is_over(text, at, ended) if self.by_token or at == len(text) else False

    def tail(self, text: str) -> str:
        """The end of `text` in which one of the tags that can end an open call may have begun."""
        return _tail(text, self._longest)

    def awaits_name(self, text: str) -> bool:
        """The text ends on an opening tag whose `<function=` may still be arriving."""
        return self._awaits.search(text, max(0, len(text) - 64)) is not None or not text[-64:].strip()


call_tags = functools.lru_cache(maxsize=8)(CallTags)
PLAIN_TAGS = call_tags(CALL_END, CALL_START, THINK_END)          # the tags written as text


def _skip_space(text: str, pos: int) -> int:
    return _NOT_SPACE.search(text, pos).start()


class _OpenQuotes:
    """How many calls quoted in a value are open at a closing tag: more than none, and the tag is theirs. A close that
    nothing opened is text and closes none that comes later. Asked about the tags in the order they stand, so that one
    pass over the text up to `limit` answers for all of them."""

    def __init__(self, text: str, limit: int, opened: re.Pattern, close: str):
        self.text, self.limit, self.close, self.depth = text, limit, close, 0
        self._opens = (m.start() for m in opened.finditer(text, 0, limit))
        self._open = next(self._opens, limit)
        self._shut = self._find(self._open)

    def _find(self, pos: int) -> int:
        at = self.text.find(self.close, pos, self.limit)
        return at if at >= 0 else self.limit

    def at(self, at: int) -> int:
        while min(self._open, self._shut) < at:
            if self._open < self._shut:
                self.depth, self._open = self.depth + 1, next(self._opens, self.limit)
            else:
                self.depth, self._shut = max(self.depth - 1, 0), self._find(self._shut + 1)
        return self.depth


def _full_close_end(text: str, at: int, close: str = CALL_END) -> int:
    """For the `</parameter>` at `at`: the index just past the `</function>` and `</tool_call>` (`close`) that follow
    it (whitespace between), or -1 when the three are not all there."""
    at = _PAST_GAP.search(text, at + len(PARAM_END)).start()
    if not text.startswith(FUNC_END, at):
        return -1
    at = _skip_space(text, at + len(FUNC_END))
    return at + len(close) if text.startswith(close, at) else -1


def _closes_again(text: str, pos: int, final: bool, close: str = CALL_END, opener: str = CALL_START) -> bool | None:
    """The output from `pos` on, after a whole `</parameter></function></tool_call>`: True when it reaches another whole close
    before any `<tool_call>` opens. The first close was then text inside the value: a string that holds the three
    tags on their own lines, whose real end comes later. False for a real end (output that ends, prose that never
    closes, a next call that opens first); None while the output so far cannot tell."""
    at = _skip_space(text, pos)
    if at == len(text):
        return False if final else None
    if text.startswith(PARAM_END, at):
        return True                                 # the value's own close: nothing after a call starts with one
    opens = text.find(opener, pos)
    at = text.find(PARAM_END, pos)
    while at >= 0 and (opens < 0 or at < opens):
        if _full_close_end(text, at, close) >= 0:
            return True
        at = text.find(PARAM_END, at + 1)
    return False if final or opens >= 0 else None


def _param_end_info(text: str, final: bool = False, name: str | None = None, tags: CallTags = PLAIN_TAGS,
                    ended: bool | None = None, behind: Behind | None = None) -> tuple[int, bool, int]:
    """Like param_end, also returning whether a -2 result can only resolve on a future tag (<tool_call>,
    </tool_call>, or </parameter>) or final=True, and where the `</parameter>` that decides stands (-1: there is
    none). `ended`: as in CallTags.is_over, for a close whose </function> was left out; `behind`: what decides there."""
    close, opener = tags.close, tags.opener
    at = text.find(PARAM_END)
    fallback, quoted, counted = -1, 0, 0            # quoted: the functions open in the text up to `counted`
    arriving = False                                # what follows a close in a quoted function is still being written
    while at >= 0:
        pos = _PAST_GAP.search(text, at + len(PARAM_END)).start()
        after = text[pos:pos + len(PARAM_START) + 1]        # enough to tell a tag that is still arriving
        candidate = -1
        wait_tags = False
        if after.startswith(PARAM_START):
            gt = text.find(">", pos)
            if gt < 0:
                candidate = at if final else -2
            elif name is None or text[pos + len(PARAM_START):gt].strip() != name:
                candidate = at
        elif text.startswith(FUNC_END, pos):
            end = _full_close_end(text, at, close)
            if end >= 0:
                again = _closes_again(text, end, final, close, opener)
                if again is None:
                    candidate = -2
                    wait_tags = True
                else:
                    candidate = -1 if again else at
            else:
                pos = _skip_space(text, pos + len(FUNC_END))
                tail = text[pos:pos + max(len(CALL_END), len(close)) + 1]
                if tags.by_token and tail.startswith(CALL_END):
                    # the tag spelled as text, not the token: a quoted call. It ends the value only when the output
                    # is over and nothing follows it
                    if fallback < 0 and not (final and text[pos + len(CALL_END):].replace(close, "", 1).strip()):
                        fallback = at
                else:
                    # the </tool_call> may still be arriving: what follows it decides
                    candidate = -2 if not final and (not tail or close.startswith(tail) or CALL_END.startswith(tail)) else at
        elif not after or PARAM_START.startswith(after) or FUNC_END.startswith(after):
            candidate = at if final else -2
        else:                                       # </function> left out: the call ends right here, or it is text
            over = tags.ends_call(text, at + len(PARAM_END), ended)
            if over and behind is not None:
                over, wait = behind.ends(at + len(PARAM_END))
                wait_tags = bool(wait)
            candidate = -1 if over is False else at if over else -2
        if candidate != -1:
            quoted += len(_QUOTED_OPEN.findall(text, counted, at)) - text.count(FUNC_END, counted, at)
            counted = at
            if quoted <= 0:
                return candidate, wait_tags, at
            arriving = arriving or candidate == -2 and not wait_tags
            if fallback < 0:
                fallback = at
        at = text.find(PARAM_END, at + 1)
    # An unclosed quoted function must not hide the enclosing call at end of output.
    if final:
        return fallback, False, fallback
    return (-2, not arriving, fallback) if fallback >= 0 else (-1, False, -1)


def param_end(text: str, final: bool = False, name: str | None = None) -> int:
    """Find a structural parameter close, keeping quoted calls, a reopened parameter and a quoted whole call close
    inside its value. -1: none yet; -2: candidate awaiting more output. `final` falls back to the plain structural
    close."""
    return _param_end_info(text, final, name, ended=final or None)[0]


class ValueEnd(NamedTuple):
    """Where a parameter's value ends: the value is text[:end] and the reading goes on at text[next]. end -1: not in this
    text; -2: undecided, and `wait` says until when ("": more text, "tags": a tag of the call, "call": the call's end);
    `next`, where it is not -1, is then the first character held for it."""
    end: int
    next: int = -1
    wait: str = ""


class Behind:
    """What stands behind a place where a call may end although the tag that closes its value (or its function) was left
    out: the next call, or the end of the thinking. As plain text both can be a part of the value -- a file that shows
    two calls in a row, a pattern that holds `</tool_call></think>` -- so the end is taken only when the two readings of
    the output say so: not when the value goes on to a close of its own that makes the call whole, unless what follows
    reads just as whole as calls of the offered tools."""

    def __init__(self, text: str, name: str, tags: CallTags, schema, final: bool, ended: bool | None, tools: dict | None,
                 props: dict | None):
        self.text, self.name, self.tags, self.schema, self.final, self.ended = text, name, tags, schema, final, ended
        self.tools, self.props = tools or {}, props or {}
        self._own: bool | None = None

    def ends(self, pos: int) -> tuple[bool | None, str]:
        """(whether the call ends before `pos`, None: not known yet; until when, as in ValueEnd.wait). `pos`: just past the
        value's last tag, and is_over or ends_call found something behind it that ends a call."""
        text, tags = self.text, self.tags
        at = _skip_space(text, pos)
        if text.startswith(tags.close, at):
            at = _skip_space(text, at + len(tags.close))
        if tags.by_token or at == len(text):            # a control token is no text; nothing follows
            return True, ""
        thought = bool(tags.think_end) and text.startswith(tags.think_end, at)
        may = self._thinking_ends(at) if thought else self._call_opens(at)
        if may is False:
            return False, ""
        if not self.final:                              # known at the end of the output: whether it all reads as calls
            return None, "" if may is None else "tags" if thought else "call"
        if self.ended is False:                         # cut by the token cap: half a value is never sent as a whole one
            return not thought and self._calls_only(at), ""
        return self._calls_only(at) or not self._goes_on(), ""

    def _thinking_ends(self, at: int) -> bool:
        """Not when a whole close comes before any call opens: that close is the value's."""
        return _closes_again(self.text, at + len(self.tags.think_end), self.final, self.tags.close, self.tags.opener) is not True

    def _call_opens(self, at: int) -> bool | None:
        """Whether the opening tag at `at` starts a call of an offered tool; None: not all there yet."""
        text = self.text
        head = _skip_space(text, self.tags.body_at(text, at)) + len(FUNC_START)
        stop = text.find(">", head)
        if stop < 0:
            return None
        tool = self.tools.get(text[head:stop])
        if tool is None and self.tools:
            return False
        at = _skip_space(text, stop + 1)
        if text.startswith(FUNC_END, at):
            return True
        if text.startswith(PARAM_START, at):
            stop = text.find(">", at)
            props = _tool_properties(tool)
            return None if stop < 0 else not props or text[at + len(PARAM_START):stop].strip() in props
        rest = text[at:]
        return None if FUNC_END.startswith(rest) or PARAM_START.startswith(rest) else False

    def _calls_only(self, at: int) -> bool:
        """The output from `at` on holds whole calls of the offered tools, and no tag of a call besides them."""
        text, tags = self.text, self.tags
        marks = re.compile(rf"{re.escape(tags.opener)}\s*{FUNC_START}([^<>\n]*)>|{PARAM_END}|{FUNC_END}|{re.escape(tags.close)}")
        while m := marks.search(text, at):
            tool = self.tools.get(m.group(1))
            if m.group(1) is None or tool is None and self.tools:
                return False
            at = _rest_of_call(text, m.end(), tags.one(), _tool_properties(tool), required_parameters(tool))
            if at < 0:
                return False
        return True

    def _goes_on(self) -> bool:
        """The value reaches a `</parameter>` of its own behind which the call is whole."""
        if self._own is None:
            one = self.tags.one()
            found = value_end(self.text, self.name, one, self.schema, final=True, ended=True)
            self._own = (found.end >= 0 and found.next == found.end + len(PARAM_END)
                         and _rest_of_call(self.text, found.next, one, self.props) >= 0)
        return self._own


def _rest_of_call(text: str, pos: int, tags: CallTags, props: dict, owed: frozenset = frozenset()) -> int:
    """The index behind a call that is read on from `pos`, between two of its values, when every tag it needs is there and
    so are the parameters `owed`; else -1."""
    while text.startswith(PARAM_START, pos := _skip_space(text, pos)):
        head = text.find(">", pos)
        if head < 0:
            return -1
        name = text[pos + len(PARAM_START):head].strip()
        found = value_end(text[head + 1:], name, tags, props.get(name), final=True, ended=True)
        if found.end < 0 or found.next != found.end + len(PARAM_END):
            return -1
        pos, owed = head + 1 + found.next, owed - {name}
    if owed or not text.startswith(FUNC_END, pos):
        return -1
    pos = _skip_space(text, pos + len(FUNC_END))
    return pos + len(tags.close) if text.startswith(tags.close, pos) else -1


def _unclosed_end(text: str, limit: int, tags: CallTags, ended: bool | None, behind: Behind) -> ValueEnd:
    """For a value whose `</parameter>` was left out: where the tag that ends its call starts, looking up to `limit`
    -- the call's own `</function>`, or its close when that is missing too, with the end of the call behind it. A tag
    that closes a call quoted in the value ends nothing, nor does one that Behind finds to be the value's text."""
    start = 0
    if tags.alone and not tags.by_token:                # only a tag the text ends on counts
        m = tags.held.search(text)
        if m is None:
            return ValueEnd(-1)
        start = m.start()
    quotes = {}
    for m in tags.last.finditer(text, start, limit):
        at, wait, close = m.start(), "", m.group()
        over = tags.ends_call(text, m.end(), ended) if close == FUNC_END else tags.by_token or tags.is_over(text, m.end(), ended)
        if over is False:
            continue
        if close == FUNC_END or not tags.by_token:
            if close not in quotes:
                quotes[close] = _OpenQuotes(text, limit, _QUOTED_OPEN if close == FUNC_END else _QUOTED_CALL, close)
            if quotes[close].at(at):
                continue
        if over:
            over, wait = behind.ends(m.end())
        if over is not False:
            return ValueEnd(at, at) if over else ValueEnd(-2, at, wait)
    return ValueEnd(-1)


def _json_end(text: str, tags: CallTags, schema, final: bool) -> tuple[ValueEnd | None, int]:
    """The end of a list, an object, a number or a word: at the first tag outside its strings, whichever tag that is,
    because JSON holds none there. A tag inside a string is text. None: what stands before that tag is no whole JSON
    value, so it is read as text is. Where the schema does not rule a string out, the value may be plain text that begins
    like JSON ("3 </function> tags are missing"): there only its own `</parameter>` with the next tag of the call behind it
    shows that it is JSON, and else it is read as text, with the length of the whole JSON it starts with (or 0)."""
    for m in tags.outside.finditer(text):
        if m.group(1) is None:
            continue
        at = m.start()
        whole = _whole_json(text[:at])
        if "string" not in (_json_kinds(schema) or ("string",)):
            return (ValueEnd(at, m.end() if m.group(1) == PARAM_END else at) if whole or not text[:at].strip() else None), 0
        if whole and m.group(1) == PARAM_END:
            behind = text[_skip_space(text, m.end()):][:len(PARAM_START)]
            if behind.startswith((FUNC_END, PARAM_START)):
                return ValueEnd(at, m.end()), 0
            if not final and (FUNC_END.startswith(behind) or PARAM_START.startswith(behind)):
                return ValueEnd(-2, at), 0
        return None, at if whole else 0
    return None if final else ValueEnd(-1), 0


def _lost_parameter(text: str, found: ValueEnd, final: bool, owed: frozenset, spare: frozenset, whole: int) -> ValueEnd:
    """The end of a text value that ran into the next parameter because its own `</parameter>` was left out: at a line
    `<parameter=NAME>` when the tool requires NAME and the call has it nowhere else (`owed`), or when it takes NAME, the call
    has it nowhere else (`spare`) and what stands before the line is a whole JSON value (`whole`: its length). Any other such
    line is text. Which of the two it is is known at the end of the call only."""
    for m in _PARAM_LINE.finditer(text, 0, found.end if found.end >= 0 else found.next if found.next >= 0 else len(text)):
        name, at = m.group(1).strip(), m.end() - len(m.group().lstrip("\n"))
        if name in owed or 0 < whole == at and name in spare:
            if not final:
                return ValueEnd(-2, m.start(), "call")
            if found.end >= 0 and f"{PARAM_START}{m.group(1)}>" not in text[found.next:]:
                return ValueEnd(at, at)
    return found


def value_end(text: str, name: str, tags: CallTags, schema=None, final: bool = False, ended: bool | None = None,
              owed: frozenset = frozenset(), spare: frozenset = frozenset(), tools: dict | None = None,
              props: dict | None = None) -> ValueEnd:
    """Where the value of parameter `name` ends in `text`, the output from behind its opening tag on: the one rule for
    the arguments that are streamed, for the finished call and for finding the call's end. The value ends at its own
    `</parameter>` (param_end), or, where the model left that out, where its call ends or its next parameter starts.
    `final`: no more text comes; `ended` as in CallTags.is_over; `owed`: the parameters the tool requires and the call
    did not have so far, `spare`: all it takes and the call did not have; `tools`: the offered ones by name, `props`: the
    parameters of this one."""
    reopens = _may_reopen(schema, text)
    whole = 0
    if not reopens:
        found, whole = _json_end(text, tags, schema, final)
        if found is not None:
            return found
        if whole:                                       # a tag in the strings of whole JSON is none to the rules for text
            text = " " * (whole - 1) + text[whole - 1:]
    behind = Behind(text, name, tags, schema, final, ended, tools, props)
    end, wait_tags, at = _param_end_info(text, final, name if reopens else None, tags, ended, behind)
    found = _unclosed_end(text, at if at >= 0 else len(text), tags, ended, behind)
    if found.end == -1:
        found = ValueEnd(end, end + len(PARAM_END) if end >= 0 else -1, "tags" if wait_tags else "")
    lost = (owed or whole and spare) and not tags.guarded and PARAM_START in text
    return _lost_parameter(text, found, final, owed, spare, whole) if lost else found


def call_span(text: str, tags: CallTags, final: bool = False, capped: bool = False,
              tools: dict | None = None) -> tuple[int, int] | None:
    """Where the call whose body `text` starts with ends, and where the output goes on behind it; None: not in this
    text. A call ends at its close; without one, at its `</function>` when the next call, the end of the thinking or
    the end of the output follows. `final`: no more text comes, `capped`: because the token cap cut it. `tools`: the
    offered ones by name, for the types of their parameters."""
    at = text.find(tags.close) if tags.by_token else -1
    if at >= 0:                                     # the first close is the call's, unless the call was over before it
        first = (at, at + len(tags.close))
        found = _call_span(text, tags, final, capped, tools) if tags.news.search(text, 0, at) else None
        return found if found is not None and found[0] < at else first
    return _call_span(text, tags, final, capped, tools)


def _call_span(text: str, tags: CallTags, final: bool, capped: bool, tools: dict | None) -> tuple[int, int] | None:
    ended = not capped if final else None
    pos = _skip_space(text, 0)
    if not text.startswith(FUNC_START, pos):        # not in the call format: up to the first close
        at = -1 if FUNC_START.startswith(text[pos:]) else text.find(tags.close)
        return (at, at + len(tags.close)) if at >= 0 else None
    name = text.find(">", pos)
    if tags.think_end and any(t[0] in text[pos + 1:name if name >= 0 else len(text)] for t in (tags.think_end, tags.opener)):
        cut = tags.bound.search(text, pos)              # a call of the thinking that stops inside its own name
        if cut is not None and (name < 0 or cut.start() < name):
            return cut.start(), cut.end() if cut.group() == tags.close else cut.start()
        if not final and tags.awaits_name(text):
            return None
    pos = name + 1
    if not pos:
        return None
    props = _tool_properties((tools or {}).get(text[_skip_space(text, 0) + len(FUNC_START):name]))
    while m := tags.step.search(text, pos):         # stray text before the next tag is skipped
        if m.group() == PARAM_START:
            head = text.find(">", m.end())
            if head < 0:
                return None
            pname = text[m.end():head]
            value = value_end(text[head + 1:], pname.strip(), tags, props.get(pname), final, ended, tools=tools, props=props)
            if value.end < 0:
                return None
            pos = head + 1 + value.next
            continue
        if m.group() != FUNC_END:                   # </function> left out
            return m.start(), m.end() if m.group() == tags.close else m.start()
        pos = m.end()
        at = _skip_space(text, pos)
        if text.startswith(tags.close, at):
            return at, at + len(tags.close)
        over = tags.is_over(text, pos, True if final else None)
        if over:
            return pos, pos
        if over is None or not final and tags.close.startswith(text[at:at + len(tags.close)]):
            return None
        rest = tags.bound.search(text, pos)         # text between the </function> and the close is dropped
        if rest is not None and rest.group() == tags.close:
            return rest.span()
        if rest is None and not final:
            return None
        cut = rest is None and tags.close.startswith(text[pos:].strip())    # the output ended inside the close
        return pos, len(text) if cut else pos
    return None


def broken_off(text: str, span: tuple[int, int]) -> bool:
    """Whether the call `text` starts with, which ends at `span`, stopped behind its header: no argument, no `</function>`
    and no close. In the thinking the model gave such a call up: it asked for nothing."""
    body = text[:span[0]]
    return span[0] == span[1] and body.lstrip().startswith(FUNC_START) and PARAM_START not in body and FUNC_END not in body


def call_end(text: str, final: bool = False) -> int:
    """Where the body of a call written in plain text ends (call_span); -1: incomplete."""
    found = call_span(text, PLAIN_TAGS, final=final)
    return found[0] if found is not None else -1


def tool_choice_of(tool_choice) -> tuple[str, str | None]:
    """A client's `tool_choice` in any API's shape -> ("auto" | "none" | "required" | "named", name).
    OpenAI: "auto" / "none" / "required", {"type": "function", "function": {"name": N}} or the flat
    {"type": "function", "name": N} (Responses, with an optional "namespace"); Anthropic: {"type": "auto" | "any" |
    "none"} and {"type": "tool", "name": N}.  A value it does not know is a ValueError."""
    if tool_choice is None:
        return "auto", None
    if isinstance(tool_choice, str):
        if tool_choice in ("auto", "none", "required"):
            return tool_choice, None
    elif isinstance(tool_choice, dict):
        kind = tool_choice.get("type")
        if kind in ("auto", "none"):
            return kind, None
        if kind in ("any", "required"):
            return "required", None
        if kind in ("function", "tool", "custom"):
            fn = tool_choice.get("function")
            name = (fn.get("name") if isinstance(fn, dict) else None) or tool_choice.get("name")
            if isinstance(name, str) and name:
                space = tool_choice.get("namespace")
                return "named", f"{space}.{name}" if isinstance(space, str) and space else name
            raise ValueError("tool_choice: a named choice needs the tool's name")
    raise ValueError(f"tool_choice: unsupported value {json.dumps(tool_choice)[:120]}; use auto, none, required "
                     "(Anthropic: any) or a named tool")


def forced_call(tool_choice, tools: list[dict] | None, opening=None) -> tuple[list[dict] | None, str | None]:
    """`tool_choice` -> (the tools to offer, the text that opens the call the reply must make or None).
    "none" offers no tools.  There is no grammar: the server writes the opening itself, so the model can only go on
    with a call.  "required" / Anthropic "any": any tool (the only one is named); a named tool: that one.  A forced
    choice with no tools, or naming a tool the request lacks, is a ValueError."""
    kind, name = tool_choice_of(tool_choice)
    if kind == "none":
        return None, None
    if kind == "auto":
        return tools, None
    names = [t.get("name") for t in tools or []]
    if kind == "required":
        if not names:
            raise ValueError("tool_choice: required needs at least one tool in the request")
        if len(names) == 1:
            name = names[0]
    elif name not in names:
        raise ValueError(f"tool_choice: the request has no tool named {name!r}")
    if opening is not None:
        return tools, opening(name)
    return tools, CALL_START + (f"\n<function={name}>\n" if name else "\n")


def _is_string_choice_union(schema: dict) -> bool:
    """Match schema_tool_params.cpp's finite string choices that can be written as raw tool text."""
    forms = schema.keys() & {"oneOf", "anyOf"}
    if len(forms) != 1 or schema.keys() - {"oneOf", "anyOf", "title", "description"}:
        return False
    form = next(iter(forms))
    branches = schema[form]
    if not isinstance(branches, list) or not branches:
        return False
    seen = set()
    for branch in branches:
        if (not isinstance(branch, dict) or branch.keys() - {"type", "enum", "const", "title", "description"}
                or branch.get("type", "string") != "string" or ("enum" in branch) == ("const" in branch)):
            return False
        values = branch["enum"] if "enum" in branch else [branch["const"]]
        if not isinstance(values, list) or not values:
            return False
        for value in values:
            if (not isinstance(value, str) or not value or any(ord(c) < 32 or c in "\x7f<" for c in value)
                    or (form == "oneOf" and value in seen)):
                return False
            seen.add(value)
    return True


def _is_bare_type_union(schema: dict) -> tuple[bool, bool]:
    """Match schema_tool_params.cpp's bare_type_union(): a oneOf/anyOf union whose branches carry only type/title/description
    and include "string", returning (True, null) like the type list it spells."""
    forms = schema.keys() & {"oneOf", "anyOf"}
    if len(forms) != 1 or any(k in schema for k in ("type", "enum", "const", "properties", "items", "allOf")):
        return False, False
    branches = schema[next(iter(forms))]
    if not isinstance(branches, list) or not branches:
        return False, False
    text = null = False
    for b in branches:
        if not isinstance(b, dict) or (b.keys() - {"type", "title", "description"}):
            return False, False
        bt = b.get("type")
        if isinstance(bt, str):
            types = [bt]
        elif isinstance(bt, list) and bt and all(isinstance(x, str) for x in bt):
            types = bt
        else:
            return False, False
        text = text or "string" in types
        null = null or "null" in types
    return (True, null) if text else (False, False)


def _text_kinds(schema) -> tuple[bool, bool]:
    """(text, null) for a parameter schema: whether the grammar lets the model write it as raw text (an all-string
    enum, finite string choices, type "string", a type list naming "string", or a union of plain strings and null),
    and whether null is one of its types."""
    if not isinstance(schema, dict):
        return False, False
    enum = schema.get("enum")
    if isinstance(enum, list) and enum:
        return all(isinstance(v, str) for v in enum), False
    t = schema.get("type")
    if isinstance(t, str):
        return t == "string", t == "null"
    if isinstance(t, list):
        return "string" in t, "null" in t
    if t is not None or any(k in schema for k in ("enum", "const", "properties", "items")):
        return False, False
    if _is_string_choice_union(schema):
        return True, False
    bare_text, bare_null = _is_bare_type_union(schema)
    if bare_text:
        return True, bare_null
    union = [schema[k] for k in ("anyOf", "oneOf", "allOf") if isinstance(schema.get(k), list)]
    if len(union) != 1 or not union[0] or ("allOf" in schema and len(union[0]) != 1):
        return False, False
    text = null = False
    for b in union[0]:
        bt = b.get("type") if isinstance(b, dict) else None
        types = bt if isinstance(bt, list) else [bt]
        if (not types or any(x not in ("string", "null") for x in types)
                or any(k in b for k in ("enum", "const", "anyOf", "oneOf", "allOf", "properties", "items", "$ref"))):
            return False, False
        text = text or "string" in types
        null = null or "null" in types
    return text, null


_PYTHON_WORDS = {"True": "true", "False": "false", "None": "null"}
_PYTHON_WORD = re.compile(r'"(?:\\.|[^"\\])*"|\b(True|False|None)\b', re.DOTALL)   # a JSON string is stepped over
_JSON_KINDS = {bool: "boolean", type(None): "null", str: "string", dict: "object", list: "array", int: "number",
               float: "number"}


def _json_kinds(schema, depth: int = 0) -> set[str] | None:
    """The JSON types a parameter schema takes ("number" for integers too); None when it does not say."""
    if not isinstance(schema, dict) or depth > 8:
        return None
    if "const" in schema:
        return {_JSON_KINDS[type(schema["const"])]}
    enum = schema.get("enum")
    if isinstance(enum, list) and enum:
        return {_JSON_KINDS[type(v)] for v in enum}
    t = schema.get("type")
    if t is not None:
        types = t if isinstance(t, list) else [t]
        return {"number" if x == "integer" else x for x in types} if all(isinstance(x, str) for x in types) else None
    for key in ("anyOf", "oneOf", "allOf"):
        branches = schema.get(key)
        if isinstance(branches, list) and branches:
            kinds = [_json_kinds(b, depth + 1) for b in branches]
            return None if any(k is None for k in kinds) else (
                set.intersection(*kinds) if key == "allOf" else set().union(*kinds))
    return None


def _json_words(value: str) -> str:
    """`value` with Python's True, False and None spelled as JSON's, outside its strings."""
    return _PYTHON_WORD.sub(lambda m: _PYTHON_WORDS.get(m.group(1), m.group(0)), value)


def _python_words(value: str, schema) -> object:
    """A value that is no JSON, with Python's spelling of true, false and null read as JSON's (a model writes `True` for a
    boolean where no grammar holds it): only where the schema says its types, takes no string and takes the type that comes
    out. Anything else stays the text it is."""
    kinds = _json_kinds(schema)
    if not kinds or "string" in kinds and value.strip() not in _PYTHON_WORDS:
        return value
    if "string" in kinds:                               # an enum can hold both a boolean and texts, and says which
        enum = schema.get("enum")
        if not isinstance(enum, list) or value.strip() in enum:
            return value
        word = json.loads(_PYTHON_WORDS[value.strip()])
        return word if any(v is word for v in enum) else value
    try:
        decoded = read_json(_json_words(value), READ_LEVELS)
    except ValueError:
        return value
    return decoded if _JSON_KINDS[type(decoded)] in kinds else value


def _decode_param(value: str, schema) -> object:
    """A parameter's raw text as its declared value: kept as text when the schema allows a string (`null` is None only
    where null is a type), else JSON-decoded when it parses, Python's True, False and None read as JSON's where the
    schema takes no string (text when it does not parse)."""
    text, null = _text_kinds(schema)
    if text:
        return None if null and value.strip() == "null" else value
    try:
        decoded = read_json(value, READ_LEVELS)
    except ValueError:
        return _python_words(value, schema)
    if _string_object_union(schema) and not isinstance(decoded, (dict, str)):
        # Only a JSON object or quoted string has a typed interpretation in this mixed form.
        return value
    return decoded


def _starts_json_object(value: str) -> bool:
    """Whether a parameter value begins a JSON object (`{` followed by `"` or `}`, whitespace aside)."""
    s = value.lstrip(" \t\r\n")
    return s.startswith("{") and s[1:].lstrip(" \t\r\n")[:1] in ('"', "}")


def _may_reopen(schema, value: str) -> bool:
    """Text may contain a repeated parameter tag; a JSON object may not."""
    return (schema is None or _text_kinds(schema)[0]
            or _string_object_union(schema) and not _starts_json_object(value))


def _deref(root: dict, schema):
    """Follows local $ref links ("#/a/b") to the schema they name; None if one does not resolve."""
    for _ in range(32):
        ref = schema.get("$ref") if isinstance(schema, dict) else None
        if not isinstance(ref, str):
            return schema
        if not ref.startswith("#/"):
            return None
        cur = root
        for part in ref[2:].split("/"):
            if isinstance(cur, dict):
                cur = cur.get(part.replace("~1", "/").replace("~0", "~"))
            elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
                cur = cur[int(part)]
            else:
                return None
        schema = cur
    return schema


def _object_text_types(root, schema, depth=0):
    """Resolve refs in a string-or-object union and collect its leaf types; empty for an ambiguous branch."""
    schema = _deref(root, schema)
    if not isinstance(schema, dict) or depth > 16:
        return schema, set()
    t = schema.get("type")
    if t == "object":
        return schema, {"object"}
    structural = ("enum", "const", "anyOf", "oneOf", "allOf", "properties", "items")
    if t == "string" and not any(k in schema for k in structural):
        return schema, {"string"}
    if (isinstance(t, list) and "string" in t and all(v in ("string", "object") for v in t)
            and not any(k in schema for k in ("enum", "const", "anyOf", "oneOf", "allOf"))):
        return schema, set(t)
    if t is not None or any(k in schema for k in ("enum", "const", "properties", "items")):
        return schema, set()
    for k in ("oneOf", "anyOf", "allOf"):
        branches = schema.get(k)
        if not isinstance(branches, list) or not branches or (k == "allOf" and len(branches) != 1):
            continue
        found = [_object_text_types(root, b, depth + 1) for b in branches]
        if all(types for _, types in found):
            return dict(schema, **{k: [b for b, _ in found]}), set().union(*(types for _, types in found))
        return schema, set()
    return schema, set()


def _string_object_union(schema) -> bool:
    _, types = _object_text_types({}, schema)
    return types == {"string", "object"} and not _text_kinds(schema)[0]


def _resolve_mixed_parameter(root, schema):
    """Resolve refs where the grammar writes text or a string-or-object union, retaining the union's structure."""
    mixed, types = _object_text_types(root, schema)
    if types == {"string", "object"} and not _text_kinds(mixed)[0]:
        return mixed
    for k in ("oneOf", "anyOf", "allOf"):
        if isinstance(mixed, dict) and isinstance(mixed.get(k), list):
            branches = [_deref(root, b) for b in mixed[k]]
            # The grammar reads string choices as text only where the union spells them itself, not through a ref.
            if not any(isinstance(b, dict) and ("enum" in b or "const" in b) for b in branches):
                mixed = dict(mixed, **{k: branches})
    if _text_kinds(mixed)[0]:
        return mixed
    if isinstance(schema, dict) and "$ref" in schema:   # a named type that takes no string: its types decide too
        named = _deref(root, schema)
        kinds = _json_kinds(named)
        if kinds and "string" not in kinds:
            return named
    return schema


def _union_variants(root: dict, schema, out: list, depth: int = 0) -> None:
    """The object variants of a oneOf/anyOf union, nested unions flattened."""
    schema = _deref(root, schema)
    if not isinstance(schema, dict) or depth > 8:
        return
    unions = [schema[k] for k in ("oneOf", "anyOf") if isinstance(schema.get(k), list)]
    for alts in unions:
        for alt in alts:
            _union_variants(root, alt, out, depth + 1)
    if not unions and isinstance(schema.get("properties"), dict):
        out.append(schema)


def _tool_properties(tool: dict | None) -> dict:
    """A tool's parameter schemas by name. Parameters sent as a union ({"properties": {}, "oneOf": [...]}) take the
    properties of every variant, string enums united, as the tool-call grammar does."""
    params = (tool or {}).get("parameters") or {}
    if not isinstance(params, dict):
        return {}
    props = params.get("properties")
    if isinstance(props, dict) and props:
        return {k: _resolve_mixed_parameter(params, v) for k, v in props.items()}
    if props is not None and not isinstance(props, dict):
        return {}
    variants = []
    for k in ("oneOf", "anyOf"):
        for alt in params.get(k) if isinstance(params.get(k), list) else []:
            _union_variants(params, alt, variants)
    merged = {}
    for v in variants:
        for name, prop in v["properties"].items():
            value = _deref(params, prop)
            value = value if value is not None else {}
            cur = merged.get(name)
            if cur is None:
                merged[name] = value
            elif cur == value:
                continue
            elif all(isinstance(s, dict) and isinstance(s.get("enum"), list)
                     and all(isinstance(e, str) for e in s["enum"]) for s in (cur, value)):
                merged[name] = dict(cur, enum=cur["enum"] + [e for e in value["enum"] if e not in cur["enum"]])
            elif isinstance(cur, dict) and list(cur) == ["anyOf"]:
                merged[name] = {"anyOf": cur["anyOf"] + ([value] if value not in cur["anyOf"] else [])}
            else:
                merged[name] = {"anyOf": [cur, value]}
    # The grammar's flattened variants keep the definitions but not the union: a ref into it is any JSON value there.
    root = {k: params[k] for k in ("$defs", "definitions") if k in params}
    return {k: _resolve_mixed_parameter(root, v) for k, v in merged.items()}


def _whole_json(value: str) -> bool:
    """The text is a JSON value from its start to its end (Python's True, False and None count)."""
    try:
        read_json(value)
        return True
    except ValueError:
        pass
    try:
        read_json(_json_words(value))
        return True
    except ValueError:
        return False


def required_parameters(tool: dict | None) -> frozenset:
    """The names of the parameters a tool cannot be called without."""
    params = (tool or {}).get("parameters")
    names = params.get("required") if isinstance(params, dict) else None
    return frozenset(n for n in names if isinstance(n, str)) if isinstance(names, list) else frozenset()


def bare_value(value: str) -> str:
    """A value without the line breaks its tags stand behind."""
    value = value[1:] if value.startswith("\n") else value
    return value[:-1] if value.endswith("\n") else value


def parse_tool_call(body: str, schema: dict | None = None, tags: CallTags = PLAIN_TAGS) -> ToolCall:
    """`<function=NAME>...</function>` -> ToolCall. Values are JSON-decoded when the schema says non-string
    (without a schema: when they parse as JSON objects, arrays, numbers or booleans). Reads a call with a tag left out as OutputParser streams it (value_end)."""
    body = body.lstrip()
    if not body.startswith("<function=") or ">" not in body:
        raise ValueError("malformed tool call: " + body.strip()[:80])
    pos = body.index(">")
    name = body[len("<function="):pos]
    props, owed = _tool_properties(schema), required_parameters(schema)
    spare = frozenset(props)
    # the body stops before its </tool_call>: put it back, so a quoted whole close inside a value is told from
    # the real one the same way as in the output
    text = body + tags.close
    args = {}
    while (m := tags.step.search(text, pos)) and m.group() == PARAM_START:
        head = body.find(">", m.end())
        if head < 0:
            break
        pname = body[m.end():head]
        owed, spare = owed - {pname.strip()}, spare - {pname.strip()}
        # non-string schema types cannot contain a reopened tag, so a repeated <parameter=X> ends the first one
        # instead of merging them into a string (#523)
        found = value_end(text[head + 1:], pname.strip(), tags.one(), props.get(pname), final=True, ended=True, owed=owed,
                          spare=spare)
        value = body[head + 1:head + 1 + found.end] if found.end >= 0 else body[head + 1:]
        pos = head + 1 + found.next if found.end >= 0 else len(body)
        args[pname] = _decode_param(bare_value(value), props.get(pname))
    return ToolCall(name=name, arguments=args)


@functools.lru_cache(maxsize=64)
def _hold_prefixes(tags: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """Proper non-empty prefixes of `tags`, grouped by their last character and ordered longest first."""
    buckets: dict[str, set[str]] = {}
    for tag in tags:
        for n in range(1, len(tag)):
            p = tag[:n]
            buckets.setdefault(p[-1], set()).add(p)
    return {ch: tuple(sorted(ps, key=len, reverse=True)) for ch, ps in buckets.items()}


def hold_back(text: str, tags: tuple[str, ...]) -> int:
    """Length of the longest suffix of `text` that is a proper prefix of one of `tags`: what a streaming parser holds
    back until it knows whether a tag follows."""
    if not text or not tags:
        return 0
    if not isinstance(tags, tuple):
        tags = tuple(tags)
    prefixes = _hold_prefixes(tags).get(text[-1])
    if prefixes is None:
        return 0
    for p in prefixes:
        if text.endswith(p):
            return len(p)
    return 0
