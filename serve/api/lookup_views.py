"""Text a reply may repeat that is not in the prompt's tokens as written: a second source for prompt lookup.

Prompt lookup drafts the tokens that followed an earlier occurrence of what the reply is writing. That needs the same
TOKENS, and the same text spelled another way has other tokens: a file a tool returned inside a JSON object carries
`\\n` and `\\"` where the model, writing the file back through a tool call's raw parameter, writes line breaks and
quotes. Measured on Qwen4-35B-A3B at 64-row windows (RTX Spark N1X, 2026-12-19): a 200-line file rewritten at
830-850 tok/s as a plain reply ran at 200-250 tok/s when it had come from a JSON tool result, and at 735-760 tok/s
with this module's view of it; a file returned as numbered lines went from 220-260 to 750-770 tok/s with the client's
`prediction`.

`views_of(messages, prediction, mode)` returns such text for the engine to index beside the conversation (never read
by the model, no context used). `mode` is the server's `--lookup-views`:
  * `json` (the default): the strings inside JSON message contents, as the raw text they spell, and an OpenAI
    `prediction` (the reply the client expects: for an edit, the file as it is), as given;
  * `all`: also the JSON spelling of long raw texts (for a reply that writes them into a JSON string);
  * `off`: nothing.
Drafts only: the model verifies every token, so a reply's text cannot change.
"""
from __future__ import annotations

import json
import re

from serve.util.text import read_json, whole_text

REQUEST_KEY = "_lookup_views"   # in the request dict handed to the engine
TOKENIZER_KEY = "_lookup_tokenizer"   # beside it once the prompt is ids: a reply's later passes, after its first was a text
MIN_CHARS = 200                 # shorter strings are not worth a source
MAX_CHARS = 512 << 10           # of all views together: the newest texts first (the engine tokenizes them per request)
TEXT_KEYS = ("content", "text", "output", "input")
# Numbered-line prefixes emitted by cat -n, nl, read_file, grep -n, etc.: e.g. "  12: code", "  12\tcode", " 12 | code",
# and with an arrow (U+2192), "  12\u2192code"
_LINE_NUM_RE = re.compile(r"^[ \t]*(\d+)(?:\t|:[ \t]?|[ \t]*\|[ \t]?|\u2192)(.*)$")


def _strip_line_numbers(text: str) -> str | None:
    """If `text` looks like a numbered-line file listing (>= 10 monotonically numbered lines covering >= 75% of
    non-empty lines), return the prefix-stripped text so prompt lookup matches unnumbered rewrites directly."""
    if "\n" not in text:
        return None
    lines = text.splitlines()
    if len(lines) < 10:
        return None
    non_empty = 0
    matched = 0
    prev = -1
    stripped: list[str] = []
    for ln in lines:
        if not ln.strip():
            stripped.append("")
            continue
        non_empty += 1
        m = _LINE_NUM_RE.match(ln)
        if m:
            num = int(m.group(1))
            if prev < 0 or (prev < num <= prev + 50):
                prev = num
                matched += 1
                stripped.append(m.group(2))
                continue
        stripped.append(ln)
    if matched < 10 or non_empty == 0 or matched * 4 < non_empty * 3:
        return None
    res = "\n".join(stripped)
    return res if len(res) >= MIN_CHARS else None


def _strings(v, out: list) -> None:
    """Every long string inside a decoded JSON value."""
    if isinstance(v, str):
        if len(v) >= MIN_CHARS:
            out.append(v)
    elif isinstance(v, dict):
        for x in v.values():
            _strings(x, out)
    elif isinstance(v, list):
        for x in v:
            _strings(x, out)


def _texts(v, out: list, depth: int = 0) -> None:
    """The texts of messages in any of the three APIs' shapes: strings under content, text, output or input, at any
    depth. A data: URL (a picture) is no text."""
    if depth > 8:
        return
    if isinstance(v, str):
        if len(v) >= MIN_CHARS and not v.startswith("data:"):
            out.append(v)
    elif isinstance(v, list):
        for x in v:
            _texts(x, out, depth + 1)
    elif isinstance(v, dict):
        for k in TEXT_KEYS:
            if k in v:
                _texts(v[k], out, depth + 1)


def views_of(messages, prediction=None, mode: str = "json") -> str:
    if mode not in ("json", "all"):
        return ""
    out: list = []
    if isinstance(prediction, dict):                # OpenAI: {"type": "content", "content": "..." | [{"type": "text", "text": "..."}]}
        _texts(prediction.get("content"), out)
    elif isinstance(prediction, str) and len(prediction) >= MIN_CHARS:
        out.append(prediction)
    if mode == "all":
        for t in list(out):
            if "\n" in t or '"' in t:
                out.append(json.dumps(t, ensure_ascii=False)[1:-1])
    n_pred = len(out)                               # the prediction's texts come first
    texts: list = []
    _texts(messages, texts)
    for t in texts:
        if t.lstrip()[:1] in ("{", "["):
            extracted: list = []
            try:
                v = read_json(t)
                _strings(v, extracted)              # a JSON value's strings, as the raw text they spell
            except (ValueError, RecursionError):    # no JSON, or nested too deeply to look for strings in it
                v = None
            if v is not None:
                for s in extracted:
                    out.append(s)
                    un = _strip_line_numbers(s)
                    if un is not None:
                        out.append(un)
                        if mode == "all":
                            out.append(json.dumps(un, ensure_ascii=False)[1:-1])
                continue
        un = _strip_line_numbers(t)
        if un is not None:
            out.append(un)
            if mode == "all":
                out.append(json.dumps(un, ensure_ascii=False)[1:-1])
        if mode == "all" and ("\n" in t or '"' in t):
            out.append(json.dumps(t, ensure_ascii=False)[1:-1])
    # the prediction, then the conversation's texts from the newest back, as far as the cap goes: a reply repeats
    # what it has just been shown far more often than something from many turns ago
    out[n_pred:] = out[n_pred:][::-1]
    kept, total, seen = [], 0, set()
    for i, t in enumerate(out):
        if t in seen:
            continue
        if total + len(t) > MAX_CHARS:
            if i < n_pred or not kept:
                t = t[:MAX_CHARS - total]           # a text longer than the cap: its start
                if len(t) < MIN_CHARS:
                    break
            else:
                break
        seen.add(t)
        kept.append((i, t))
        total += len(t)
    kept.sort()                                     # in the order they stood
    head = [t for i, t in kept if i < n_pred]
    rest = [t for i, t in kept if i >= n_pred][::-1]
    return whole_text("\n\n".join(head + rest))
