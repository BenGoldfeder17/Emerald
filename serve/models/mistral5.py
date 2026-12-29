"""The Mistral 5 dialect: prompts as the release's v15 instruct tokenizer writes them (mistral_common has no Jinja
template), `[THINK]` reasoning the model opens itself, and calls written `[TOOL_CALLS]NAME[ARGS]{json}`.

A conversation renders as

    <s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS][tools json][/AVAILABLE_TOOLS]
    [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]user[/INST][THINK]T[/THINK]answer</s>
    [INST]user[/INST][TOOL_CALLS]f[ARGS]{"a": 1}</s>[TOOL_RESULTS]result[/TOOL_RESULTS]

the tools and the settings ahead of the first user turn. Consecutive user messages are one turn and consecutive
assistant messages one reply, their texts a blank line apart, as the release's request normalizer aggregates them. Each
piece of text is tokenized on its own, as the instruct tokenizer encodes each, and control-token text inside it is
text. A picture in a user turn is one `[IMG]` the server expands to the engine's rows (the engine hands back the whole
block, its breaks and its end included); a turn of text and then one picture renders the picture first, as the instruct
tokenizer orders them.
"""
from __future__ import annotations

import json
import math
import re

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect
from serve.prompt import PromptText
from serve.tool_calls import required_parameters
from serve.util.text import READ_LEVELS, read_json

BOS, EOS = "<s>", "</s>"
INST, INST_END = "[INST]", "[/INST]"
SYSTEM, SYSTEM_END = "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"
TOOLS, TOOLS_END = "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]"
RESULTS, RESULTS_END = "[TOOL_RESULTS]", "[/TOOL_RESULTS]"
SETTINGS, SETTINGS_END = "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"
THINK, THINK_END = "[THINK]", "[/THINK]"
CALL, ARGS = "[TOOL_CALLS]", "[ARGS]"
# Only the tokens' ids can produce these marks. UTF-8 never decodes to surrogates.
_CALL, _ARGS, _THINK, _THINK_END = "\udc00", "\udc01", "\udc02", "\udc03"
_MARKS = {CALL: _CALL, ARGS: _ARGS, THINK: _THINK, THINK_END: _THINK_END}
_ANY_MARK = re.compile(f"[{''.join(_MARKS.values())}]")
_EMBEDDED_CALL = re.compile(_CALL + r"\s*[\w.-]+\s*" + _ARGS)
IMAGE = "[IMG]"
EFFORTS = ("low", "high", "max")      # the settings' reasoning_effort values; `high` is the release's default
TURN_JOIN = "\n\n"                    # between the texts of consecutive messages of one role
JSON_VALUE = {"anyOf": [{"type": "object"}, {"type": "array"}]}      # the settings' schema for a json_object format
HOLD = (THINK, THINK_END, CALL, ARGS, EOS)
_CALL_HOLD = (CALL, EOS)
BARE_CALL_NOTE = (EOS + INST + "Automatic note, not a message from the user: your last reply was a tool call written as plain text, so "
                  "nothing ran. All earlier instructions still hold. If you mean to call the tool, call it now. If you only wanted to "
                  "show the call, or were told not to make it, answer in words." + INST_END)
# Behind a system message, which then stands right before the reply: the model takes it for a part of its own reply unless it is named.
BARE_CALL_NOTE_SYSTEM = BARE_CALL_NOTE.replace("still hold.", "still hold, also those of the system message right before your reply: that "
                                               "message comes from the operator of this program, not from you.")


def ends_in_system(prompt, tokenizer) -> bool:
    """Whether the prompt's last message is a system message: its closing token, not the same characters typed in a message."""
    if isinstance(prompt, PromptText):
        return prompt.body.endswith(SYSTEM_END) and all(b != len(prompt.body) for _, b in prompt.plain)
    end = tokenizer.encode(SYSTEM_END, parse_special=True)
    return list(prompt[-len(end):]) == end


def _text(content) -> list:
    """A message's content as its pieces: text strings and None for each picture."""
    if content is None:
        return []
    if isinstance(content, str):
        return [str(content)] if content else []
    out: list = []
    for part in content:
        if part.get("type") == "image":
            out.append(None)
        elif part.get("text"):
            out.append(part["text"])
    return _joined(out, "")


def _joined(pieces: list, separator: str) -> list:
    """One tokenization span per text run. Parts touch within a message, messages have a blank
    line between them, and a picture or thinking block ends a run."""
    if len(pieces) < 2:
        return pieces
    out, pending = [], []
    for p in pieces:
        if isinstance(p, str):
            pending.append(p)
        else:
            if pending:
                out.append(separator.join(pending))
                pending.clear()
            out.append(p)
    if pending:
        out.append(separator.join(pending))
    return out


def _tool(t: dict) -> dict:
    return {"type": "function", "function": {"name": t.get("name", ""), "description": t.get("description", ""),
                                             "parameters": t.get("parameters", {})}}


def _arguments(a):
    if isinstance(a, str):
        try:
            return read_json(a)
        except ValueError:
            return a
    return a


class Mistral5Template:
    """Renders messages as the v15 instruct tokenizer encodes them. `reasoning_effort` is low, high or max; thinking
    off renders as low, the least the release knows (it has no switch)."""

    source = "mistral5 encoder (serve/models/mistral5.py)"

    def render(self, messages, tools=None, **kwargs):
        return self.render_spans(messages, tools, **kwargs)[0]

    def render_spans(self, messages, tools=None, add_generation_prompt=True, enable_thinking=None, reasoning_effort=None,
                     preserve_thinking=True, json_schema=None, **_) -> tuple[str, list, list]:
        effort = "low" if enable_thinking is False else (reasoning_effort or "high")
        if effort not in EFFORTS:
            raise frontend.TemplateRequestError(f"reasoning_effort {effort!r}: use one of {', '.join(EFFORTS)}")
        segs: list[tuple[str, bool]] = [(BOS, True)]       # (text, special): special text is the template's own

        def ctl(t):
            segs.append((t, True))

        def data(t):
            if t:
                segs.append((t, False))
        if not any(m.get("role") == "user" for m in messages):      # the tools and settings lead a user turn: without one,
            messages = frontend.place_late_system(messages, False)  # the system messages after the first are it
        users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
        last_user = users[-1] if users else -1
        head_done = False
        i = 0
        while i < len(messages):
            m = messages[i]
            role = m.get("role")
            end = i + 1
            while role in ("user", "assistant") and end < len(messages) and messages[end].get("role") == role:
                end += 1
            run, first, i = messages[i:end], i, end
            if role == "system":
                ctl(SYSTEM)
                for p in _text(m.get("content")):
                    data(p or "")
                ctl(SYSTEM_END)
            elif role == "user":
                if not head_done:
                    if tools:
                        ctl(TOOLS)
                        data(json.dumps([_tool(t) for t in tools], ensure_ascii=False))
                        ctl(TOOLS_END)
                    ctl(SETTINGS)
                    settings = {"reasoning_effort": effort}
                    if json_schema is not None:          # the settings' names in order, as the instruct tokenizer sorts them
                        settings = {"json_schema": json_schema, **settings}
                    data(json.dumps(settings, ensure_ascii=False))
                    ctl(SETTINGS_END)
                    head_done = True
                pieces = _joined([p for u in run for p in _text(u.get("content"))], TURN_JOIN)
                if len(pieces) > 1 and pieces[-1] is None and all(isinstance(p, str) for p in pieces[:-1]):
                    pieces = [None, *pieces[:-1]]       # text and then its one picture: the picture leads
                ctl(INST)
                for p in pieces:
                    if p is None:
                        ctl(IMAGE)
                    else:
                        data(p)
                ctl(INST_END)
            elif role == "assistant":
                pieces = []                             # text, and (thinking,) for a block kept in the prompt
                for n, a in enumerate(run, first):
                    rc = a.get("reasoning_content")
                    if rc and (preserve_thinking is not False or n > last_user):
                        pieces.append((rc,))
                    parts = _text(a.get("content"))
                    if None in parts:
                        raise frontend.TemplateRequestError("an assistant message cannot hold an image")
                    pieces.extend(parts)
                pieces = _joined(pieces, TURN_JOIN)
                if pieces and isinstance(pieces[-1], str):
                    pieces[-1] = pieces[-1].rstrip(" ")
                for p in pieces:
                    if isinstance(p, tuple):
                        ctl(THINK)
                        data(p[0])
                        ctl(THINK_END)
                    else:
                        data(p)
                for a in run:
                    for c in a.get("tool_calls") or []:
                        f = c.get("function", c)
                        ctl(CALL)
                        data(f.get("name", ""))
                        ctl(ARGS)
                        data(json.dumps(_arguments(f.get("arguments", {})), ensure_ascii=False))
                ctl(EOS)
            elif role == "tool":
                ctl(RESULTS)
                for p in _text(m.get("content")):
                    if p is None:
                        ctl(IMAGE)               # a picture in a result keeps its place
                    else:
                        data(p)
                ctl(RESULTS_END)
            else:
                raise frontend.TemplateRequestError(f"unknown role {role!r}")
        texts, plain, cuts, at = [], [], [], 0
        for text, special in segs:
            if not special:
                plain.append((at, at + len(text)))
            texts.append(text)
            at += len(text)
            cuts.append(at)
        return "".join(texts), plain, cuts[:-1]


def _finite_number(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("non-finite tool argument")
    return value


def _unique_object(pairs: list) -> dict:
    # A duplicate key at any depth makes the object ambiguous: reject it rather than silently keep the last value.
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate tool argument key")
    return obj


def _read_arguments(raw: str) -> dict | None:
    """A call's arguments, or None when the text is not one JSON object."""
    try:
        args = read_json(raw, READ_LEVELS, parse_float=_finite_number, parse_constant=_finite_number,
                         object_pairs_hook=_unique_object)
    except ValueError:
        return None
    return args if isinstance(args, dict) else None


def _unmark(text: str) -> str:
    """The text as a client reads it: every mark left in it is its token's own characters."""
    for tag, mark in _MARKS.items():
        text = text.replace(mark, tag)
    return text


class Mistral5Parser:
    """Incremental parser of the model's text. `state` is "reasoning", "content" or "call". The model opens its thinking
    with [THINK] and closes it with [/THINK]; a call is [TOOL_CALLS]NAME[ARGS] then its arguments as one JSON object,
    up to the next call or the reply's end. The server feeds it `marked` text, in which the Detokenizer has written each of
    these four tokens as one mark: the same characters typed as ordinary text are text, and nothing is held back for them.
    In unmarked text the characters are the markers, and text that may still grow into one is held back.

    The model can leave [TOOL_CALLS] out and open its reply with NAME[ARGS]{json}, mostly behind a late system message. It writes
    the same tokens for a call it means and for one it was only asked to show, or forbidden to make, so such a reply never runs as
    it stands. In marked text the opening is held to the reply's end: when the whole answer is one offered tool's name, the [ARGS]
    token and one object with every required argument (`bare_call`), `call_retry_prompt` asks the model what it meant. The events are
    the text it wrote, for a server that cannot ask. With anything behind the object, a proper call included, nothing is asked."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True, *, marked: bool = False):
        self.state = "content"
        self.buf = ""
        self._opener, self._separator = (_CALL, _ARGS) if marked else (CALL, ARGS)
        self._think, self._think_end = (_THINK, _THINK_END) if marked else (THINK, THINK_END)
        # A mark is one character and arrives whole. A literal '[' already belongs to the text or the arguments.
        self._hold, self._call_hold = ((), ()) if marked else (HOLD, _CALL_HOLD)
        self.tools_offered = {t["name"] for t in tools or [] if t.get("name")}  # none offered: a call is text as written
        self.stream_tools = stream_tools
        self.call: ToolCall | None = None
        self.name_done = False
        self.call_retry_prompt: str | None = None
        self._args: list[str] = []
        self._pending: tuple[str, list[str]] | None = None
        self._in_str = False              # inside a JSON string of the call's arguments (its text is data, never a marker)
        self._esc = False
        self.lead = True                  # nothing of the answer written yet: leading newlines are format
        self._tools = {t["name"]: t for t in tools or [] if t.get("name")} if marked else {}
        self._bare: list[str] = []        # the answer's opening, held while it may be a call without its [TOOL_CALLS]
        self._bare_args = False           # its [ARGS] is written
        self.after_system = False         # the prompt ends in a system message (Mistral5.parser_for_prompt)

    @property
    def may_open(self) -> bool:
        """Nothing of the reply is written yet: the model's [THINK] may still come first."""
        return self.state == "content" and self.lead and not self._bare

    def _emit(self, out: list, kind: str, text: str) -> None:
        if not text:
            return
        if kind == "content" and self.lead:
            text = text.lstrip("\n")
            if not text:
                return
            self.lead = False
        out.append(Event(kind, _unmark(text)))

    def pending_tool_call(self, limit: int) -> dict | None:
        """The monitor can read the tail while the parser buffers the call. Only _end_call validates it."""
        pending = self._pending
        if pending is None:
            return None
        name, pieces = pending
        if not pieces:
            return None
        # Pieces are only appended. Read one extra character to detect truncation without joining the whole call.
        tail, left = [], limit + 1
        for piece in reversed(pieces):
            tail.append(piece[-left:])
            left -= len(tail[-1])
            if not left:
                break
        text = _unmark("".join(reversed(tail)))
        return {"name": name, "arguments": text[-limit:], "truncated": len(text) > limit, "unvalidated": True}

    def _end_call(self, out: list, cut: bool = False) -> None:
        """The call in flight ends here. `cut`: the token cap ended the output inside it, and a call that is not whole
        is dropped."""
        self._pending = None
        marked = "".join(self._args).strip()
        raw = _unmark(marked)
        args = _read_arguments(raw)
        # A missing quote can swallow another call header and accidentally form valid JSON.
        # Leave the whole span as text rather than executing either fragment.
        embedded = _EMBEDDED_CALL.search(marked)
        if isinstance(args, dict) and not embedded and self.call.name in self.tools_offered:
            self.call_retry_prompt = None
            # A client cannot retract a streamed call if the arguments later turn out to be plain text.
            if self.stream_tools:
                out.append(Event("tool_start", call=self.call))
                out.append(Event("tool_args", raw, call=self.call))
            out.append(Event("tool_call", call=ToolCall(name=self.call.name, arguments=args, id=self.call.id)))
        elif not cut:                     # not a valid call: the text as the model wrote it
            if embedded:
                # The server may ask for a fresh call at a normal stop. Neither fragment is a tool result.
                self.call_retry_prompt = (EOS + INST + "Your last tool call contained another call inside its arguments. "
                                          "Nothing ran. Close every JSON string and write one object per call, "
                                          "or answer directly if no tool is needed." + INST_END)
            self._emit(out, "content", CALL + self.call.name + ARGS + raw)
        self.call, self.name_done, self._args = None, False, []
        self._in_str = self._esc = False

    def _hold_bare(self) -> bool:
        """Hold the text just read while the answer may still be a call without its [TOOL_CALLS]. False: it is none, and
        `buf` has the held text back."""
        if self._bare_args:
            ok = not _ANY_MARK.search(self.buf)
            if ok:
                rest = "".join((*self._bare, self.buf)).partition(self._separator)[2].lstrip()
                if rest and not rest.startswith("{"):
                    ok = False
        else:
            name, args, rest = "".join((*self._bare, self.buf)).lstrip("\n").partition(self._separator)
            rest_stripped = rest.lstrip()
            self._bare_args = ok = (bool(args) and name.rstrip() in self._tools and not _ANY_MARK.search(rest)
                                    and (not rest_stripped or rest_stripped.startswith("{")))
            if name and not args:
                ok = name.rstrip() in self._tools or any(t.startswith(name) for t in self._tools)
        if ok:
            self._bare.append(self.buf)
            self.buf = ""
        else:
            self._drop_bare()
        return ok

    def _drop_bare(self) -> None:
        self.buf = "".join((*self._bare, self.buf))
        self._bare, self._bare_args = [], False

    @property
    def bare_call(self) -> bool:
        """The answer so far is one whole call without its [TOOL_CALLS]."""
        if not self._bare_args:
            return False
        name, _, raw = "".join(self._bare).partition(self._separator)
        name, raw = name.strip(), raw.strip()
        args, tool = _read_arguments(raw), self._tools.get(name)
        if args is None or tool is None or not required_parameters(tool) <= args.keys():
            return False
        params = tool.get("parameters")
        return not (isinstance(params, dict) and params.get("additionalProperties") is False
                    and not args.keys() <= set(params.get("properties") or ()))

    def _next_call(self, buf: str) -> int:
        """Where the next call starts in a call's arguments: the first [TOOL_CALLS] outside a JSON string (-1: none).
        The same characters inside a string are the arguments' own text, as when a tool is given code that quotes them.
        Keeps the string state across calls of this method for the text it has passed."""
        in_str, esc = self._in_str, self._esc
        for i, c in enumerate(buf):
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == self._opener[0] and buf.startswith(self._opener, i):
                self._in_str, self._esc = False, False
                return i
        self._in_str, self._esc = in_str, esc
        return -1

    def _step(self, out: list) -> bool:
        buf = self.buf
        if not buf:
            return False
        if self.state == "reasoning":
            end = buf.find(self._think_end)
            if end >= 0:
                self._emit(out, "reasoning", buf[:end])
                self.buf, self.state = buf[end + len(self._think_end):], "content"
                return True
            keep = frontend.hold_back(buf, self._hold)
            self._emit(out, "reasoning", buf[:len(buf) - keep])
            self.buf = buf[len(buf) - keep:]
            return False
        if self.state == "content":
            if self._tools and self.lead and self._hold_bare():
                return False
            buf = self.buf
            think, call = buf.find(self._think), buf.find(self._opener) if self.tools_offered else -1
            if think >= 0 and (call < 0 or think < call):
                self._emit(out, "content", buf[:think])
                self.buf, self.state = buf[think + len(self._think):], "reasoning"
                return True
            if call >= 0:
                self._emit(out, "content", buf[:call].rstrip("\n") if self.lead else buf[:call])
                self.buf, self.state = buf[call + len(self._opener):], "call"
                return True
            keep = frontend.hold_back(buf, self._hold)
            self._emit(out, "content", buf[:len(buf) - keep])
            self.buf = buf[len(buf) - keep:]
            return False
        # a call: its name up to [ARGS], then the arguments up to the next call
        if not self.name_done:
            at = buf.find(self._separator)
            if at < 0:
                return False
            self.call = ToolCall(_unmark(buf[:at].strip()), {})
            # Publish the name and its own append-only argument list together, even across consecutive calls.
            self._pending = (self.call.name, self._args)
            self.name_done = True
            self.buf = buf[at + len(self._separator):]
            return True
        nxt = self._next_call(buf)
        piece = buf[:nxt] if nxt >= 0 else buf[:len(buf) - frontend.hold_back(buf, self._call_hold)]
        if piece:
            self._args.append(piece)
        self.buf = buf[len(piece):]
        if nxt >= 0:
            self._end_call(out)
            self.buf = self.buf[len(self._opener):]
            return True
        return False

    def feed(self, delta: str) -> list:
        self.buf += delta
        out: list = []
        while self._step(out):
            pass
        return out

    def finish(self, capped: bool = False) -> list:
        """End of generation. `capped`: the token cap ended the output, so a call it cut is dropped, not sent as text."""
        out: list = []
        while self._step(out):
            pass
        if self._bare:
            if not capped and self.bare_call:
                self.call_retry_prompt = BARE_CALL_NOTE_SYSTEM if self.after_system else BARE_CALL_NOTE
            self._drop_bare()
            self._tools = {}
            self._step(out)
        if self.state == "call":
            if self.name_done:
                self._args.append(self.buf)
                self._end_call(out, cut=capped)
            elif not capped:
                self._emit(out, "content", CALL + self.buf)
            self.buf = ""
            self.state = "content"
        if self.buf:
            self._emit(out, self.state if self.state != "call" else "content", self.buf)
            self.buf = ""
        return out


class Mistral5(Dialect):
    name = "mistral5"
    marked_controls = tuple(_MARKS)
    uses_template_source = False
    stop_texts = (EOS,)
    thinking_open = THINK             # no prompt writes it: the engine counts a limit on thinking from here (think_cap=)
    reasoning_close = THINK_END
    reasoning_ban = THINK
    call_newlines = 0
    image_pad = IMAGE
    image_start = ""                  # every [IMG] the template writes is a picture: the server expands it to its rows
    in_engine_vision = True
    vision_layers_key = "mistral5.vision.block_count"
    picture_rows = 3080               # 1,540 pixels a side: 55 rows of 55 cells and a break
    picture_s = 1.2                   # measured 1.03 s a picture of 420 rows: 3.1 GiB of weights from the file for each
    none_effort = True                # thinking off renders as the lowest level, and the model still opens its block
    capped_finish = True
    late_system = True                # the instruct tokenizer writes a system prompt wherever the conversation holds one
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def effort_level(self, level):
        """The frontend's level as the settings name it: low, high (also medium, the release's default) and max."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return {"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}.get(level, level)

    def format_kwargs(self, response_format):
        """The schema the settings state for a JSON response format: the request's own, or any object or array."""
        kind = response_format.get("type") if isinstance(response_format, dict) else None
        if kind == "json_schema":
            return {"json_schema": response_format["json_schema"]["schema"]}
        return {"json_schema": JSON_VALUE} if kind == "json_object" else {}

    def template(self, source):
        return Mistral5Template()

    def control_mark(self, tag):
        return _MARKS[tag]

    def parser(self, thinking, tools, stream_tools=True):
        return Mistral5Parser(thinking=thinking, tools=tools, stream_tools=stream_tools, marked=True)

    def parser_for_prompt(self, prompt, tokenizer, thinking, tools, stream_tools=True, grammar=None):
        parser = self.parser(thinking, tools, stream_tools=stream_tools)
        parser.after_system = ends_in_system(prompt, tokenizer)
        return parser

    def literal_tags(self, controls):
        return frontend.literal_tags(controls)

    def forced_opening(self, name):
        return CALL + (f"{name}{ARGS}" if name else "")
