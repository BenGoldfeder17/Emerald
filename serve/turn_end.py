"""Whether the answer ends inside a quote the model opened: a turn-end marker that comes there is the text it writes about."""
from __future__ import annotations

import re

from serve.output_parser import _BACKTICK_RUN, LIST_ITEM, LONE_TICK, open_ticks
from serve.tool_calls import _APOSTROPHE, _DQUOTE, _QUOTE_OPENERS

_SPAN_AT_END = re.compile(r"(?:^|[\s(\[{:=,])`(?=[^\s`])[^`]*`$")     # `${` behind a blank or at the line's start


def _opens_a_span(parser, line: str) -> bool:
    """Whether the backtick `line` ends with opens a code span. It closes one that an earlier line opened ("`git commit" + a line
    break + "-m x`") when the runs of its paragraph, or of its list item, pair up with it. One that pairs with none opens a
    span behind a character that a quotation opens behind; elsewhere, and alone on its line, only when no single one before it
    is left open either: a template string goes on over blank lines. In a code block the single backticks are counted.
    A stray backtick before it breaks the pairs, so the line has a say: behind a blank an odd count of its own is enough, and
    with an even one the backtick closes what looks like a span on the line itself."""
    odd, lone = line.count("`") % 2 == 1, line.strip() == "`"
    behind = "" if lone else line[-2:-1]
    fence = getattr(parser, "fence", "") and not getattr(parser, "fence_inherited", False)
    spans, before = getattr(parser, "spans", ""), getattr(parser, "ticks", 0)
    if fence:
        unpaired = (before + len(LONE_TICK.findall(line))) % 2 == 1
        return unpaired or odd if behind in (*_QUOTE_OPENERS, "=", ",") else unpaired and odd
    if LIST_ITEM.match(line):
        before, spans = before + len(open_ticks(spans.split())), ""
    runs = spans.split() + _BACKTICK_RUN.findall(line)
    left = open_ticks(runs)
    if not odd and (behind not in (*_QUOTE_OPENERS, "=", ",") or _SPAN_AT_END.search(line)):
        return False
    if not left or left[-1] != len(runs) - 1:
        return odd and behind in (" ", "\t")
    return behind in (*_QUOTE_OPENERS, "=", ",") or (before + len(left)) % 2 == 1


def ends_in_a_quote(parser) -> bool:
    """The answer so far ends just inside a quote the model opened: one quote character whose count on its line is
    odd. A quote that closes one, as at the end of an answer wrapped in quotes, opens nothing: a quote right after `.`,
    `!` or `?`, a backtick that closes a code span of an earlier line, or a double quote after other text or alone on its
    line that pairs the answer's unescaped double quotes. After a space, a tab, `(`, `[`, `{`, `:`, `=` or `,` the line's
    own count decides, whatever came before; for a backtick see _opens_a_span. From the parser's `line`, `spans`,
    `ticks` and `dquotes` (a parser without a `line` never ends in a quote). A turn-end marker coming inside the quote is
    the text the model writes about, not the end of its turn. An apostrophe inside a word is no quote at all: `It's called
    'strata'` ends after the pair of quotes, not inside a third one. Nor is a single or double quote right after a digit:
    it is a measure (`6'9"`)."""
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
    if quote == "`":
        return _opens_a_span(parser, line)
    # an apostrophe inside a word is no quote: "it's called 'strata'" holds ONE pair of quotes and an apostrophe, so
    # the line does not end inside a quote, and a turn-end marker there ends the turn.  Single quotes after a word
    # ("print(f'", "James'") still open one, as the line's own count says.
    counted = _APOSTROPHE.sub("", line) if quote == "'" else line
    return counted.count(quote) % 2 == 1
