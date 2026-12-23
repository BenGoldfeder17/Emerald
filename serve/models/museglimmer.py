"""The Muse Glimmer dialect: the model's Jinja chat template, and a reply made of messages to recipients.

The prompt ends with `<|start|>assistant`; the model writes each message's header ` to=RECIPIENT<|message|>`, its body,
then `<|eom|>` (more messages follow, each opened with `<|start|>assistant`) or `<|eot|>` (the turn is over). Recipient
`self` is reasoning, `user` the answer, `commentary` text shown while the model goes on working, and any other name a
tool call whose body is

    <atem:function_calls>
    <atem:invoke name="NAME">
    <atem:parameter name="KEY">VALUE</atem:parameter>
    </atem:invoke>
    </atem:function_calls>

a string value written as it is, any other as JSON. The template takes `reasoning_effort` as low, medium, high or xhigh
(a reasoning strength of 8, 32, 256 or 512) and has no switch that turns the reasoning off.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from json.encoder import encode_basestring as _encode_str

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect
from serve.prompt import PromptText

BOS = "<|begin_of_text|>"
START = "<|start|>"
MESSAGE = "<|message|>"
EOM = "<|eom|>"
EOT = "<|eot|>"
END_TEXT = "<|end_of_text|>"
ROLE = "assistant"
CALLS = "<atem:function_calls>"
CALLS_END = "</atem:function_calls>"
INVOKE_END = "</atem:invoke>"
PARAM_END = "</atem:parameter>"
IMAGE_PAD = "<|patch|>"
VIDEO_PAD = "<|video|>"
IMAGE_START, IMAGE_END = "<|image_start|>", "<|image_end|>"
VID_START, VID_END, VID_SEP = "<|vid_start|>", "<|vid_end|>", "<|vid_frame_separator|>"
OWN_TOKENS = (BOS, END_TEXT, START, MESSAGE, EOM, EOT, IMAGE_PAD, VIDEO_PAD)
ANSWER_OPEN = " to=user" + MESSAGE       # the header of the answer's message
NO_THOUGHT = " to=self" + MESSAGE + EOM  # a reasoning message with nothing in it
CALL_ROOM = 8                           # below this limit no call fits, and the headers before an answer would take most of it
MARK0 = 0xF2600                         # the marks of the dialect's own tokens while a message is rendered
# the template writes "< |", "< image>" and "< video>" in every text so that none reads as a marker; marked, the text is
# encoded as text anyway, so these arrive as written
MARKUP = ("<|", "<image>", "<video>")
FRAMING = (START, MESSAGE, EOM, EOT)    # the reply's framing tokens, which its parser reads by id
MARK = {tag: chr(MARK0 + OWN_TOKENS.index(tag)) for tag in FRAMING}   # each as the Detokenizer writes it
M_START, M_MESSAGE, M_EOM, M_EOT = (MARK[tag] for tag in FRAMING)
EFFORTS = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
_INVOKE = re.compile(r'<atem:invoke\b[^>]*?\bname="([^"]+)">')
_PARAM = re.compile(r'<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>(.*?)</atem:parameter>', re.S)
_PARAM_HEAD = re.compile(r'^<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>')
_INVOKE_START = "<atem:invoke"
_PARAM_START = "<atem:parameter"
_JSON_ENCODE = json.JSONEncoder(ensure_ascii=False).encode
_ENDS = (M_EOM, M_EOT, M_START)          # a message ends at one of these


def _unattr(s: str) -> str:
    """A name as the template's esc_attr wrote it, back to its text."""
    return (s.replace("&quot;", '"').replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">")
            .replace("&amp;", "&"))


def parse_calls(body: str, tools: dict) -> list[tuple[str, dict]] | None:
    """The calls of a tool message's body: [(name, arguments)], or None when it holds no whole invoke."""
    calls = []
    for m in _INVOKE.finditer(body):
        end = body.find(INVOKE_END, m.end())
        if end < 0:
            break
        name = _unattr(m.group(1))
        props = frontend._tool_properties(tools.get(name))
        args = {}
        for p in _PARAM.finditer(body[m.end():end]):
            key = _unattr(p.group(1))
            args[key] = frontend._decode_param(p.group(2), props.get(key))
        calls.append((name, args))
    return calls or None


class GlimmerParser:
    """The reply's messages. `state` is "header" (a message's header is arriving), "reasoning" or "content" (a text
    message's body) or "call" (a tool message's body, streamed incrementally per invoke and parameter). Fed the
    Detokenizer's marks for the framing tokens (MuseGlimmer.marked_controls): the same characters written as ordinary
    text are text, so a message that quotes a marker keeps it."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "header"
        self.buf = ""
        self.stream_tools = stream_tools
        self.tools = {t.get("name"): t for t in tools or [] if isinstance(t, dict) and t.get("name")}
        self.recipient = ""
        self.json_answer = False        # a JSON format: the answer is the value alone, so an update is not part of it
        self.capped = False             # the token cap ended the output: what is unfinished is cut, not text
        self._reset_call()

    def _reset_call(self) -> None:
        self.sub = "between"            # inside a call message: between | invoke | value
        self.call: ToolCall | None = None
        self.args: dict = {}
        self.props: dict = {}
        self.first = True
        self.pname = ""
        self.pstring = False
        self._pvalue_parts: list[str] = []
        self._raw_prefix: list[str] = []
        self._raw_msg: list[str] = []
        self.msg_called = False
        self.msg_completed = False

    def _args(self, out: list, piece: str) -> None:
        if piece and self.stream_tools and self.call is not None:
            out.append(Event("tool_args", piece, call=self.call))

    def _abort_truncated_call(self, out: list, tail: str = "") -> None:
        # Leave an announced streamed call unfinished (no synthetic closing quote/brace) so clients and the server's
        # own collector recognize the truncated JSON; in non-stream mode, fall back to emitting the raw message as
        # content when no complete invoke was parsed and the model, not the token cap, left the call unfinished.
        if self.call is None:
            return
        if not self.stream_tools and not self.msg_completed and not self.capped:
            raw = "".join(self._raw_msg) + tail
            if raw:
                out.append(Event("content", raw))
        self.call = None
        self._pvalue_parts = []

    def _header(self, out: list) -> bool:
        b = self.buf
        if b.startswith(M_START):
            self.buf = b[1:]
            return True
        at = b.find(M_MESSAGE)
        if at < 0:
            # a header that cannot be one (an end, or too long): the text is the answer's
            stray = min((i for i in (b.find(M_EOM), b.find(M_EOT)) if i >= 0), default=-1)
            if stray >= 0 or len(b) > 512:
                self.state, self.recipient = "content", "user"
                return True
            return False
        head = b[:at].strip()
        if head.startswith(ROLE):
            head = head[len(ROLE):].strip()
        recipient = head[3:].strip() if head.startswith("to=") else head
        self.buf = b[at + 1:]
        self.recipient = recipient
        if recipient == "self" or recipient == "commentary" and self.json_answer:
            self.state = "reasoning"
        elif recipient in ("user", "commentary", "") or not self.tools:
            self.state = "content"
        else:
            self.state = "call"
            self._reset_call()
        return True

    def _end(self) -> tuple[int, int]:
        """Where the current message ends: (index, marker length), or (-1, 0) while it goes on."""
        ends = [i for m in _ENDS if (i := self.buf.find(m)) >= 0]
        if not ends:
            return -1, 0
        i = min(ends)
        return i, (0 if self.buf[i] == M_START else 1)

    def _body(self) -> None:
        """A header's end token inside a message's body frames nothing there: it is written out as its text."""
        if M_MESSAGE in self.buf:
            i = self._end()[0]
            i = len(self.buf) if i < 0 else i
            self.buf = self.buf[:i].replace(M_MESSAGE, MESSAGE) + self.buf[i:]

    def _text(self, out: list) -> bool:
        i, n = self._end()
        kind = self.state
        if i >= 0:
            if i:
                out.append(Event(kind, self.buf[:i]))
            self.buf, self.state = self.buf[i + n:], "header"
            return True
        if self.buf:
            out.append(Event(kind, self.buf))
            self.buf = ""
        return False

    def _call(self, out: list) -> bool:
        if self.sub == "value":
            buf = self.buf
            if "<" not in buf and self._end()[0] < 0:
                if buf:
                    self._pvalue_parts.append(buf)
                    if not self.stream_tools and not self.msg_completed:
                        self._raw_msg.append(buf)
                    if self.pstring and self.stream_tools:
                        out.append(Event("tool_args", _encode_str(buf)[1:-1], call=self.call))
                    self.buf = ""
                return False
            end = buf.find(PARAM_END)
            msg_i, msg_n = self._end()
            if end >= 0 and (msg_i < 0 or end < msg_i):
                text = buf[:end]
                if not self.stream_tools and not self.msg_completed:
                    self._raw_msg.append(buf[:end + len(PARAM_END)])
                if text:
                    self._pvalue_parts.append(text)
                raw = "".join(self._pvalue_parts)
                self._pvalue_parts = []
                if self.pstring:
                    self.args[self.pname] = raw
                    self._args(out, _encode_str(text)[1:-1] + '"')
                else:
                    val = frontend._decode_param(raw, self.props.get(self.pname))
                    self.args[self.pname] = val
                    self._args(out, _JSON_ENCODE(val))
                self.buf, self.sub = buf[end + len(PARAM_END):], "invoke"
                return True
            if msg_i >= 0:
                self._abort_truncated_call(out, buf[:msg_i])
                self.buf, self.state = buf[msg_i + msg_n:], "header"
                self._reset_call()
                return True
            keep = frontend.hold_back(buf, (PARAM_END,))
            cut = len(buf) - keep
            if cut:
                text = buf[:cut]
                self.buf = buf[cut:]
                self._pvalue_parts.append(text)
                if not self.stream_tools and not self.msg_completed:
                    self._raw_msg.append(text)
                if self.pstring and self.stream_tools:
                    out.append(Event("tool_args", _encode_str(text)[1:-1], call=self.call))
            return False

        if self.sub == "invoke":
            msg_i, msg_n = self._end()
            s = self.buf.lstrip()
            lead_n = len(self.buf) - len(s)
            if s.startswith(INVOKE_END):
                self._args(out, "}")
                out.append(Event("tool_call", call=ToolCall(name=self.call.name, arguments=self.args, id=self.call.id)))
                self.call = None
                self.msg_completed = True
                self._raw_msg.clear()
                self.buf, self.sub = s[len(INVOKE_END):], "between"
                return True
            m = _PARAM_HEAD.match(s)
            if m:
                if not self.stream_tools and not self.msg_completed:
                    self._raw_msg.append(self.buf[:lead_n + m.end()])
                self.pname = _unattr(m.group(1))
                text_kind, null_kind = frontend._text_kinds(self.props.get(self.pname))
                self.pstring = text_kind and not null_kind
                self._pvalue_parts = []
                self._args(out, ("" if self.first else ",") + _encode_str(self.pname) + ":")
                self.first = False
                if self.pstring:
                    self._args(out, '"')
                self.buf, self.sub = s[m.end():], "value"
                return True
            if msg_i >= 0:
                self._abort_truncated_call(out, self.buf[:msg_i])
                self.buf, self.state = self.buf[msg_i + msg_n:], "header"
                self._reset_call()
                return True
            if (not s or INVOKE_END.startswith(s) or _PARAM_START.startswith(s)
                    or (s.startswith(_PARAM_START) and ">" not in s)):
                return False
            nxt = s.find("<", 1)
            if nxt < 0:
                if not self.stream_tools and not self.msg_completed:
                    self._raw_msg.append(self.buf)
                self.buf = ""
                return False
            if not self.stream_tools and not self.msg_completed:
                self._raw_msg.append(self.buf[:lead_n + nxt])
            self.buf = s[nxt:]
            return True

        # between invokes (or before the first invoke in a tool message)
        msg_i, msg_n = self._end()
        scope = self.buf[:msg_i] if msg_i >= 0 else self.buf
        m = _INVOKE.search(scope)
        if m:
            if not self.stream_tools and not self.msg_completed:
                self._raw_msg.extend(self._raw_prefix)
                self._raw_msg.append(self.buf[:m.end()])
            name = _unattr(m.group(1))
            self.call = ToolCall(name=name, arguments={})
            self.props = frontend._tool_properties(self.tools.get(name))
            self.args, self.first, self.sub, self.msg_called = {}, True, "invoke", True
            self._raw_prefix.clear()
            self.buf = self.buf[m.end():]
            if self.stream_tools:
                out.append(Event("tool_start", call=self.call))
            self._args(out, "{")
            return True
        if msg_i >= 0:
            if not self.msg_called:
                raw = "".join(self._raw_prefix) + scope
                if raw:
                    out.append(Event("content", raw))
            self.buf, self.state = self.buf[msg_i + msg_n:], "header"
            self._reset_call()
            return True
        if self.msg_called:
            keep = frontend.hold_back(self.buf, (_INVOKE_START,))
            if _INVOKE_START in self.buf:
                keep = max(keep, len(self.buf) - self.buf.rfind(_INVOKE_START))
            if len(self.buf) > keep:
                self.buf = self.buf[len(self.buf) - keep:]
        return False

    def feed(self, delta: str) -> list[Event]:
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state == "header":
                more = self._header(out)
            else:
                self._body()
                more = self._call(out) if self.state == "call" else self._text(out)
            if not more:
                return out

    def finish(self, capped: bool = False) -> list[Event]:
        """End of generation: the message in flight ends here. A tool message whose invoke is whole is still a call.
        `capped`: the token cap ended the output, so a call it cut, and a header it cut, are dropped, not text."""
        self.capped = capped
        out: list[Event] = []
        if self.state == "call":
            while self._call(out):
                pass
            if self.call is not None:
                self._abort_truncated_call(out, self.buf)
            elif not self.msg_called and not capped:
                raw = "".join(self._raw_prefix) + self.buf
                if raw:
                    out.append(Event("content", raw))
            self._reset_call()
        elif self.state in ("reasoning", "content"):
            if self.buf:
                out.append(Event(self.state, self.buf))
        elif self.buf.strip() and M_MESSAGE not in self.buf:
            text = self.buf
            if text.startswith(M_START):
                text = text[1:]
            head = text.strip()
            # a header the cap cut may hold only the first letters of "to=" or of the role
            cut_head = capped and ("to=".startswith(head) or ROLE.startswith(head))
            if head and not cut_head and not head.startswith(("to=", ROLE)):
                out.append(Event("content", text))
        self.buf = ""
        return out


def image_ids(tok, pad: int, rows: int) -> list[int]:
    """One picture as MuseGlimmerProcessor writes it in place of the template's <|patch|>: <|image_start|>, a <|patch|>
    per row, <|image_end|>. Two pictures back to back stay two runs."""
    start, end = (tok.encode(t, parse_special=True)[0] for t in (IMAGE_START, IMAGE_END))
    return [start] + [pad] * rows + [end]


def video_text(times: list[float], rows: int) -> str:
    """One video in place of the template's <|video|>: <|vid_start|>, per two-frame group "Time: {t:.1f}s" and a
    <|video|> per row, the groups joined by <|vid_frame_separator|>, then <|vid_end|>. `times`: each group's first
    frame's time in seconds."""
    return VID_START + VID_SEP.join(f"Time: {t:.1f}s" + VIDEO_PAD * rows for t in times) + VID_END


class _Renderer:
    """The pack's template, with the template's own `bos_token`, transformers' `strftime_now` (the template writes the day's
    date with it unless the render names `current_date`), each tool result named after its call (the server
    orders a turn's results by their calls and drops the ids, so the n-th result of a run answers the turn's n-th call),
    and each call's arguments as an object (the template has no JSON parser)."""

    def __init__(self, source: str):
        self.inner = frontend.ChatTemplate(source)
        self.source = source

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        out, calls, n = [], [], 0
        for m in messages:
            if m.get("role") == "tool":
                if not m.get("name") and n < len(calls):
                    name = (calls[n].get("function") or {}).get("name")
                    if name:
                        m = dict(m, name=name)
                if not m.get("name"):
                    m = dict(m, name="tool")
                n += 1
            elif m.get("role") == "assistant" and m.get("tool_calls"):
                calls, n = [], 0
                for c in m["tool_calls"]:
                    fn = dict(c.get("function") or {})
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"] or "{}")
                        except ValueError:
                            pass
                    calls.append(dict(c, function=fn))
                m = dict(m, tool_calls=calls)
            else:
                calls, n = [], 0
            out.append(m)
        kwargs.setdefault("strftime_now", lambda fmt: datetime.now().strftime(fmt))
        return self.inner.render(out, tools=tools, add_generation_prompt=add_generation_prompt, bos_token=BOS, **kwargs)


class MuseGlimmer(Dialect):
    name = "museglimmer"
    stop_texts = (EOT, END_TEXT)
    # reasoning that reached its budget ends its message; the next message opens and the model names its recipient
    reasoning_close = EOM + START + ROLE
    thinking_open, thinking_end = " to=self" + MESSAGE, EOM
    closes_message_for_call = True      # a call is a message of its own: the open one (commentary) ends first
    marked_controls = FRAMING
    # the template writes a message's text parts one after the other: joined first, a marker split over two is seen whole
    joins_text_parts = True
    capped_finish = True
    # thinking off renders the lowest strength (template_kwargs), at which the model still writes a reasoning message first:
    # off_lead ends the prompt past it. (Not none_effort: the listed tiers keep `none`, which a request may still name.)
    off_still_thinks = True
    grammar_bans_thinking = True        # a prompt that opened the answer's message: a JSON grammar holds the first token
    late_system = True                  # the template writes a system turn wherever the conversation holds one
    answer_lead = ""
    call_newlines = 0
    image_pad = IMAGE_PAD
    image_start = ""
    video_pad = VIDEO_PAD
    video_marker = VIDEO_PAD
    in_engine_vision = True
    vision_layers_key = "museglimmer.vision.block_count"   # the tower is stored with the text tensors (v.*)
    # chat_template.jinja: tools and several calls per turn, four effort levels, system messages, and every assistant
    # message's reasoning_content kept in the prompt
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def effort_level(self, level):
        """The frontend's level as the template takes it: low, medium and high are its own, max is its xhigh; a number
        is the level of the nearest reasoning strength (8, 32, 256, 512)."""
        if isinstance(level, int):
            return min(EFFORTS, key=lambda k: abs(EFFORTS[k] - level))
        if level in ("max", "xhigh"):
            return "xhigh"
        if level in ("none", "minimal"):
            return "low"
        return level

    def template_kwargs(self, kwargs):
        """The template has no switch that turns the reasoning off: off is its lowest strength."""
        out = dict(kwargs)
        if out.pop("enable_thinking", True) is False:
            out["reasoning_effort"] = "low"
        out.pop("preserve_reasoning", None)    # the template keeps every message's reasoning_content
        return out

    def off_lead(self, tools, begun, room):
        """Without tools the prompt opens the answer's message itself, as the template writes a past reply without reasoning.
        With tools it closes an empty reasoning message and the model names the next recipient, the user or a tool; the
        model writes that message's `<|start|>assistant` too, so that the reply's own is the prompt's last (the engine's
        checkpoint for the next turn is there). Measured at temperature 0 against the lowest strength, which thinks first:
        36 of 36 short questions right with either, and 37 of 37 requests with tools (36 when it thinks)."""
        if tools and not begun and not (room and 0 < room < CALL_ROOM):
            return NO_THOUGHT, True
        return ANSWER_OPEN, False

    def format_kwargs(self, response_format):
        """A json_schema format goes to the template, which states its schema in the system message."""
        kind = response_format.get("type") if isinstance(response_format, dict) else None
        return {"response_format": response_format} if kind == "json_schema" else {}

    def template(self, source):
        return _Renderer(source)

    def image_ids(self, tok, pad, rows):
        return image_ids(tok, pad, rows)

    def video_text(self, times, rows):
        return video_text(times, rows)

    def control_mark(self, tag):
        return MARK[tag]

    def parser(self, thinking, tools, stream_tools=True):
        return GlimmerParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def parser_for_prompt(self, prompt, tokenizer, thinking, tools, stream_tools=True, grammar=None):
        parser = self.parser(thinking, tools, stream_tools=stream_tools)
        parser.json_answer = isinstance(grammar, dict) and grammar.get("kind") in ("json_schema", "json_object")
        if not thinking and self.opened_answer(prompt, tokenizer):
            parser.state, parser.recipient = "content", "user"
        return parser

    @staticmethod
    def opened_answer(prompt, tokenizer) -> bool:
        """Whether the prompt opened the answer's message (off_lead), with or without the start of the answer after it."""
        if isinstance(prompt, PromptText):
            text, plain = prompt.text, prompt.plain
            return (text[:plain[-1][0]] if plain and plain[-1][1] == len(text) else text).endswith(START + ROLE + ANSWER_OPEN)
        if not prompt:
            return False
        start = tokenizer.encode(START, parse_special=True)[0]
        at = next((i for i in range(len(prompt) - 1, -1, -1) if prompt[i] == start), len(prompt))
        return tokenizer.decode(prompt[at:]).startswith(START + ROLE + ANSWER_OPEN)

    def literal_tags(self, controls):
        own = {tok: chr(MARK0 + k) for k, tok in enumerate(OWN_TOKENS + MARKUP)}
        tags = {**frontend.literal_tags(controls), **own}
        return dict(sorted(tags.items(), key=lambda kv: -len(kv[0])))

    def forced_opening(self, name):
        """After the prompt's (or a closed reasoning's) `<|start|>assistant`: the header of a message to the tool."""
        if name is None:
            return " to="
        return " to=" + name + MESSAGE + CALLS + '\n<atem:invoke name="' + name + '">\n'
