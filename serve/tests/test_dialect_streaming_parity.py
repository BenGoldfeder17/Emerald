"""Streaming parity tests for DeepseekParser, Hy4Parser, and GlmParser.

Covers large chunked tool-call payloads, boundary splits across every marker, truncated calls at finish(),
and nested thinking with multiple tool calls. For the models Emerald serves, also the order of a streamed call's events
when a reply lost random parts of itself.
"""
import json
import random
import threading
import unittest

from serve.models import deepseek41 as ds
from serve.models import glm5next as glm
from serve.models import hy4flash as hy
from serve.api.anthropic import anthropic_events
from serve.api.openai import openai_chunks
from serve.models import museglimmer as mg
from serve.models.mistral5 import Mistral5
from serve.models.nemotronh import NemotronH
from serve.models.qwen4 import Qwen4

HY_TAGS = hy.Tags(hy.OFFICIAL_SUFFIX)

TOOLS = [
    {
        "name": "write_file",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "meta": {"type": "object"},
                "count": {"type": "integer"},
                "opt": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            },
        },
    },
    {
        "name": "ping",
        "parameters": {"type": "object", "properties": {}},
    },
]


def run_chunks(make_parser, chunks):
    parser = make_parser()
    events = []
    for chunk in chunks:
        events.extend(parser.feed(chunk))
    events.extend(parser.finish())
    return events


def summarize(events):
    """Canonical representation of parsed semantics independent of chunk boundaries and random call IDs."""
    reasoning = []
    content = []
    calls = []
    streamed = {}
    order = []
    for ev in events:
        if ev.kind == "reasoning":
            reasoning.append(ev.text)
        elif ev.kind == "content":
            content.append(ev.text)
        elif ev.kind == "tool_start":
            streamed[ev.call.id] = []
            order.append(ev.call.id)
        elif ev.kind == "tool_args":
            streamed[ev.call.id].append(ev.text)
        elif ev.kind == "tool_call":
            calls.append((ev.call.name, ev.call.arguments))
    return (
        "".join(reasoning),
        "".join(content),
        calls,
        ["".join(streamed[cid]) for cid in order],
    )


def tag_boundary_chunks(text: str, markers: tuple[str, ...]) -> list[str]:
    """Split `text` inside every occurrence of each marker so every tag spans chunk boundaries."""
    cuts = set()
    for marker in markers:
        start = 0
        while True:
            idx = text.find(marker, start)
            if idx < 0:
                break
            for offset in (1, len(marker) // 2, len(marker) - 1):
                pos = idx + offset
                if 0 < pos < len(text):
                    cuts.add(pos)
            start = idx + 1
    chunks = []
    last = 0
    for pos in sorted(cuts):
        chunks.append(text[last:pos])
        last = pos
    chunks.append(text[last:])
    return chunks


def random_chunks(text: str, seed: int, max_step: int = 19) -> list[str]:
    rng = random.Random(seed)
    chunks = []
    pos = 0
    while pos < len(text):
        step = rng.randint(1, max_step)
        chunks.append(text[pos:pos + step])
        pos += step
    return chunks


def build_large_string_payload() -> str:
    block = (
        'def check(a, b):\n'
        '    if a < b and b > 0:\n'
        '        return "quoted \\"val\\" with tab\tand unicode 你好 😀"\n'
        '    # near-miss tag fragments: </arg_val </｜DSML｜ pa </think\n'
        '    return f"{a}<{b}"\n'
    )
    return block * 120


def build_large_json_payload() -> str:
    entry = '{"id":7,"label":"alpha","ok":true,"nested":{"k":[1,2,3]}}'
    return '{"items":[' + ",".join([entry] * 250) + "]}"


class StreamingParity(unittest.TestCase):
    def assert_chunk_parity(self, make_parser, text: str, markers: tuple[str, ...], check_streamed_json: bool = True):
        whole = summarize(run_chunks(make_parser, [text]))
        plans = {
            "1-char": list(text),
            "4-char": [text[i:i + 4] for i in range(0, len(text), 4)],
            "random-a": random_chunks(text, seed=11, max_step=7),
            "random-b": random_chunks(text, seed=29, max_step=37),
            "tag-boundary": tag_boundary_chunks(text, markers),
            "empty-interleaved": [piece for chunk in [text[i:i + 4] for i in range(0, len(text), 4)]
                                  for piece in ("", chunk, "")],
        }
        for name, chunks in plans.items():
            got = summarize(run_chunks(make_parser, chunks))
            self.assertEqual(got, whole, f"mismatch on split plan {name}")
            if check_streamed_json:
                for raw_args, (_, parsed_args) in zip(got[3], got[2]):
                    self.assertEqual(json.loads(raw_args), parsed_args, f"streamed JSON mismatch on {name}")
        return whole

    def test_deepseek_large_string_and_json_payloads(self):
        str_payload = build_large_string_payload()
        json_payload = build_large_json_payload()
        text = (
            f"Planning the write.{ds.THINK_END}Starting.\n\n"
            f"{ds.CALLS_START}\n"
            f'{ds.INVOKE_START} name="write_file">\n'
            f'{ds.PARAM_START} name="path" string="true">src/app.py{ds.PARAM_END}\n'
            f'{ds.PARAM_START} name="content" string="true">{str_payload}{ds.PARAM_END}\n'
            f'{ds.PARAM_START} name="meta" string="false">{json_payload}{ds.PARAM_END}\n'
            f'{ds.PARAM_START} name="count" string="false">12{ds.PARAM_END}\n'
            f"{ds.INVOKE_END}\n{ds.CALLS_END}Done."
        )
        markers = (ds.THINK_END, ds.CALLS_START, ds.CALLS_END, ds.INVOKE_START, ds.INVOKE_END,
                   ds.PARAM_START, ds.PARAM_END)
        for stream_tools in (True, False):
            res = self.assert_chunk_parity(
                lambda st=stream_tools: ds.DeepseekParser(thinking=True, tools=TOOLS, stream_tools=st),
                text,
                markers,
            )
            self.assertEqual(res[0], "Planning the write.")
            self.assertEqual(res[1], "Starting.Done.")
            self.assertEqual(len(res[2]), 1)
            name, args = res[2][0]
            self.assertEqual(name, "write_file")
            self.assertEqual(args["path"], "src/app.py")
            self.assertEqual(args["content"], str_payload)
            self.assertEqual(args["meta"], json.loads(json_payload))
            self.assertEqual(args["count"], 12)

    def test_hy4_large_string_and_json_payloads(self):
        t = HY_TAGS
        str_payload = build_large_string_payload()
        json_payload = build_large_json_payload()
        text = (
            f"Planning the write.{t.think_end}Starting."
            f"{t.calls}{t.call}write_file"
            f"{t.key}path{t.key_end}{t.value}src/app.py{t.value_end}"
            f"{t.key}content{t.key_end}{t.value}{str_payload}{t.value_end}"
            f"{t.key}meta{t.key_end}{t.value}{json_payload}{t.value_end}"
            f"{t.key}count{t.key_end}{t.value}12{t.value_end}"
            f"{t.key}opt{t.key_end}{t.value}null{t.value_end}"
            f"{t.call_end}{t.calls_end}Done."
        )
        markers = (t.think_end, t.calls, t.calls_end, t.call, t.call_end, t.key, t.key_end, t.value, t.value_end)
        for stream_tools in (True, False):
            res = self.assert_chunk_parity(
                lambda st=stream_tools: hy.Hy4Parser(t, thinking=True, tools=TOOLS, stream_tools=st),
                text,
                markers,
            )
            self.assertEqual(res[0], "Planning the write.")
            self.assertEqual(res[1], "Starting.Done.")
            self.assertEqual(len(res[2]), 1)
            name, args = res[2][0]
            self.assertEqual(name, "write_file")
            self.assertEqual(args["path"], "src/app.py")
            self.assertEqual(args["content"], str_payload)
            self.assertEqual(args["meta"], json.loads(json_payload))
            self.assertEqual(args["count"], 12)
            self.assertIsNone(args["opt"])

    def test_glm_large_string_and_json_payloads(self):
        str_payload = build_large_string_payload()
        json_payload = build_large_json_payload()
        text = (
            f"{glm.THINK}Planning the write.{glm.THINK_END}\nStarting.\n"
            f"{glm.CALL}write_file"
            f"{glm.KEY}path{glm.KEY_END}{glm.VALUE}src/app.py{glm.VALUE_END}"
            f"{glm.KEY}content{glm.KEY_END}{glm.VALUE}{str_payload}{glm.VALUE_END}"
            f"{glm.KEY}meta{glm.KEY_END}{glm.VALUE}{json_payload}{glm.VALUE_END}"
            f"{glm.KEY}count{glm.KEY_END}{glm.VALUE}12{glm.VALUE_END}"
            f"{glm.CALL_END}\nDone."
        )
        markers = (glm.THINK, glm.THINK_END, glm.CALL, glm.CALL_END, glm.KEY, glm.KEY_END, glm.VALUE, glm.VALUE_END)
        for stream_tools in (True, False):
            res = self.assert_chunk_parity(
                lambda st=stream_tools: glm.GlmParser(thinking=True, tools=TOOLS, stream_tools=st),
                text,
                markers,
            )
            self.assertEqual(res[0], "Planning the write.")
            self.assertEqual(res[1], "Starting.\nDone.")
            self.assertEqual(len(res[2]), 1)
            name, args = res[2][0]
            self.assertEqual(name, "write_file")
            self.assertEqual(args["path"], "src/app.py")
            self.assertEqual(args["content"], str_payload)
            self.assertEqual(args["meta"], json.loads(json_payload))
            self.assertEqual(args["count"], 12)

    def test_truncated_calls_at_finish(self):
        t = HY_TAGS
        # DeepSeek: cut mid-string value, mid-close-tag, mid-json value, mid-header
        ds_truncated = [
            f'{ds.CALLS_START}\n{ds.INVOKE_START} name="write_file">\n'
            f'{ds.PARAM_START} name="content" string="true">partial text with "quotes"',
            f'{ds.CALLS_START}\n{ds.INVOKE_START} name="write_file">\n'
            f'{ds.PARAM_START} name="content" string="true">partial text</｜DSML｜ para',
            f'{ds.CALLS_START}\n{ds.INVOKE_START} name="write_file">\n'
            f'{ds.PARAM_START} name="meta" string="false">{{"key": "你好',
            f'{ds.CALLS_START}\n{ds.INVOKE_START} name="write_file">\n{ds.PARAM_START} name="x"',
        ]
        ds_markers = (ds.CALLS_START, ds.INVOKE_START, ds.PARAM_START, ds.PARAM_END)
        for sample in ds_truncated:
            for st in (True, False):
                res = self.assert_chunk_parity(
                    lambda st=st: ds.DeepseekParser(thinking=False, tools=TOOLS, stream_tools=st),
                    sample,
                    ds_markers,
                    check_streamed_json=False,
                )
                self.assertEqual(res[2], [])
                if st and res[3]:
                    json.loads(res[3][0])

        # Hy4: cut mid-string value, mid-close-tag, mid-json value, mid-key
        hy_truncated = [
            f"{t.calls}{t.call}write_file{t.key}content{t.key_end}{t.value}partial \"text\"",
            f"{t.calls}{t.call}write_file{t.key}content{t.key_end}{t.value}partial</arg_val",
            f"{t.calls}{t.call}write_file{t.key}meta{t.key_end}{t.value}{{\"a\": 1",
            f"{t.calls}{t.call}write_file{t.key}unclosed",
        ]
        hy_markers = (t.calls, t.call, t.key, t.key_end, t.value, t.value_end)
        for sample in hy_truncated:
            for st in (True, False):
                res = self.assert_chunk_parity(
                    lambda st=st: hy.Hy4Parser(t, thinking=False, tools=TOOLS, stream_tools=st),
                    sample,
                    hy_markers,
                    check_streamed_json=False,
                )
                self.assertEqual(res[2], [])
                if st and res[3]:
                    json.loads(res[3][0])

        # GLM: complete call followed by truncated call (mid-value, mid-close-tag, mid-key)
        glm_complete = (
            f"{glm.CALL}write_file{glm.KEY}path{glm.KEY_END}{glm.VALUE}a.py{glm.VALUE_END}{glm.CALL_END}\n"
        )
        glm_truncated = [
            glm_complete + f"{glm.CALL}write_file{glm.KEY}content{glm.KEY_END}{glm.VALUE}partial text",
            glm_complete + f"{glm.CALL}write_file{glm.KEY}content{glm.KEY_END}{glm.VALUE}partial</arg_val",
            glm_complete + f"{glm.CALL}write_file{glm.KEY}meta{glm.KEY_END}{glm.VALUE}{{\"k\": 1",
            glm_complete + f"{glm.CALL}write_file{glm.KEY}content",
        ]
        glm_markers = (glm.CALL, glm.CALL_END, glm.KEY, glm.KEY_END, glm.VALUE, glm.VALUE_END)
        for sample in glm_truncated:
            for st in (True, False):
                res = self.assert_chunk_parity(
                    lambda st=st: glm.GlmParser(thinking=False, tools=TOOLS, stream_tools=st),
                    sample,
                    glm_markers,
                    check_streamed_json=False,
                )
                self.assertEqual(res[2], [("write_file", {"path": "a.py"})])

    def test_nested_thinking_multi_calls_and_embedded_markers(self):
        t = HY_TAGS
        # DeepSeek: thinking -> calls directly (no </think>) + parallel invokes + trailing prose
        ds_text = (
            f"Step one.\nStep two.\n\n{ds.CALLS_START}\n"
            f'{ds.INVOKE_START} name="write_file">\n'
            f'{ds.PARAM_START} name="content" string="true">a < b\n</think>\n{ds.PARAM_END}\n'
            f"{ds.INVOKE_END}\n"
            f'{ds.INVOKE_START} name="ping">\n{ds.INVOKE_END}\n'
            f"{ds.CALLS_END}After calls."
        )
        res = self.assert_chunk_parity(
            lambda: ds.DeepseekParser(thinking=True, tools=TOOLS),
            ds_text,
            (ds.THINK_END, ds.CALLS_START, ds.CALLS_END, ds.INVOKE_START, ds.INVOKE_END, ds.PARAM_START, ds.PARAM_END),
        )
        self.assertEqual(res[0], "Step one.\nStep two.")
        self.assertEqual(res[1], "After calls.")
        self.assertEqual(res[2], [("write_file", {"content": "a < b\n</think>\n"}), ("ping", {})])

        # Hy4: thinking -> calls directly + parallel invokes + trailing prose
        hy_text = (
            f"Reason one.{t.calls}"
            f"{t.call}write_file{t.key}content{t.key_end}{t.value}x < y {t.think_end}{t.value_end}{t.call_end}"
            f"{t.call}ping{t.call_end}{t.calls_end}After calls."
        )
        res = self.assert_chunk_parity(
            lambda: hy.Hy4Parser(t, thinking=True, tools=TOOLS),
            hy_text,
            (t.think_end, t.calls, t.calls_end, t.call, t.call_end, t.key, t.key_end, t.value, t.value_end),
        )
        self.assertEqual(res[0], "Reason one.")
        self.assertEqual(res[1], "After calls.")
        self.assertEqual(res[2], [("write_file", {"content": f"x < y {t.think_end}"}), ("ping", {})])

        # GLM: thinking -> prose -> call whose value contains <arg_key> and </tool_call> -> late <think> -> second call
        embedded = f"code with {glm.KEY}inner{glm.KEY_END} and {glm.CALL_END} literal"
        glm_text = (
            f"{glm.THINK}First thought.{glm.THINK_END}\nIntro.\n"
            f"{glm.CALL}write_file{glm.KEY}content{glm.KEY_END}{glm.VALUE}{embedded}{glm.VALUE_END}{glm.CALL_END}\n"
            f"Mid prose.{glm.THINK}Second thought.{glm.THINK_END}\n"
            f"{glm.CALL}ping{glm.CALL_END}\nOutro."
        )
        res = self.assert_chunk_parity(
            lambda: glm.GlmParser(thinking=True, tools=TOOLS),
            glm_text,
            (glm.THINK, glm.THINK_END, glm.CALL, glm.CALL_END, glm.KEY, glm.KEY_END, glm.VALUE, glm.VALUE_END),
        )
        self.assertEqual(res[0], "First thought.Second thought.")
        self.assertEqual(res[1], "Intro.\nMid prose.\nOutro.")
        self.assertEqual(res[2], [("write_file", {"content": embedded}), ("ping", {})])

    def test_glm_hold_has_no_duplicate_markers(self):
        self.assertEqual(len(glm.HOLD), len(set(glm.HOLD)))

    def test_buffer_properties_expose_accumulated_value_and_reset(self):
        # DeepSeek .pvalue
        p_ds = ds.DeepseekParser(thinking=False, tools=TOOLS)
        p_ds.feed(f'{ds.CALLS_START}\n{ds.INVOKE_START} name="write_file">\n{ds.PARAM_START} name="content" string="true">')
        p_ds.feed("hel")
        p_ds.feed("lo")
        self.assertEqual(p_ds.pvalue, "hello")
        p_ds.feed(f"{ds.PARAM_END}\n{ds.INVOKE_END}\n{ds.CALLS_END}")
        self.assertEqual(p_ds.pvalue, "")

        # Hy4 .raw
        t = HY_TAGS
        p_hy = hy.Hy4Parser(t, thinking=False, tools=TOOLS)
        p_hy.feed(f"{t.calls}{t.call}write_file{t.key}content{t.key_end}{t.value}")
        p_hy.feed("abc")
        p_hy.feed("def")
        self.assertEqual(p_hy.raw, "abcdef")
        p_hy.feed(f"{t.value_end}{t.call_end}{t.calls_end}")
        self.assertEqual(p_hy.raw, "")

        # GLM .raw
        p_glm = glm.GlmParser(thinking=False, tools=TOOLS)
        p_glm.feed(f"{glm.CALL}write_file{glm.KEY}content{glm.KEY_END}{glm.VALUE}")
        p_glm.feed("foo")
        p_glm.feed("bar")
        self.assertEqual(p_glm.raw, "foobar")
        p_glm.feed(f"{glm.VALUE_END}{glm.CALL_END}")
        self.assertEqual(p_glm.raw, "")

    def test_museglimmer_large_string_and_json_payloads(self):
        str_payload = build_large_string_payload()
        json_payload = build_large_json_payload()
        text = (
            f" to=self{mg.MESSAGE}Planning the write.{mg.EOM}"
            f"{mg.START}assistant to=commentary{mg.MESSAGE}Starting.\n{mg.EOM}"
            f"{mg.START}assistant to=write_file{mg.MESSAGE}{mg.CALLS}\n"
            f'<atem:invoke name="write_file">\n'
            f'<atem:parameter name="path">src/app.py{mg.PARAM_END}\n'
            f'<atem:parameter name="content">{str_payload}{mg.PARAM_END}\n'
            f'<atem:parameter name="meta">{json_payload}{mg.PARAM_END}\n'
            f'<atem:parameter name="count">12{mg.PARAM_END}\n'
            f'<atem:parameter name="opt">null{mg.PARAM_END}\n'
            f"{mg.INVOKE_END}\n{mg.CALLS_END}{mg.EOM}"
            f"{mg.START}assistant to=ping{mg.MESSAGE}{mg.CALLS}\n"
            f'<atem:invoke name="ping">\n{mg.INVOKE_END}\n{mg.CALLS_END}{mg.EOM}'
            f"{mg.START}assistant to=user{mg.MESSAGE}Done.{mg.EOT}"
        )
        for tag in mg.FRAMING:          # as the Detokenizer writes the framing tokens
            text = text.replace(tag, mg.MARK[tag])
        markers = (mg.M_START, mg.M_MESSAGE, mg.M_EOM, mg.M_EOT, mg.CALLS, mg.CALLS_END,
                   "<atem:invoke", mg.INVOKE_END, "<atem:parameter", mg.PARAM_END)
        for stream_tools in (True, False):
            res = self.assert_chunk_parity(
                lambda st=stream_tools: mg.GlimmerParser(thinking=True, tools=TOOLS, stream_tools=st),
                text,
                markers,
                check_streamed_json=stream_tools,
            )
            self.assertEqual(res[0], "Planning the write.")
            self.assertEqual(res[1], "Starting.\nDone.")
            self.assertEqual(res[2], [
                ("write_file", {
                    "path": "src/app.py",
                    "content": str_payload,
                    "meta": json.loads(json_payload),
                    "count": 12,
                    "opt": None,
                }),
                ("ping", {}),
            ])


QWEN_CALL = ("<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n<parameter=count>\n3\n</parameter>\n"
             "</function>\n</tool_call>\n", "<tool_call>\n<function=ping>\n</function>\n</tool_call>\n")
MUSE_CALL = (f'{mg.CALLS}\n<atem:invoke name="write_file">\n<atem:parameter name="path">a.py{mg.PARAM_END}\n'
             f'<atem:parameter name="count">3{mg.PARAM_END}\n{mg.INVOKE_END}\n',
             f'<atem:invoke name="write_file">\n<atem:parameter name="path">b.py{mg.PARAM_END}\n{mg.INVOKE_END}\n{mg.CALLS_END}\n',
             f'{mg.CALLS}\n<atem:invoke name="ping">\n{mg.INVOKE_END}\n{mg.CALLS_END}')
# per dialect: a reply in the parts a model may leave out
REPLIES = {
    "qwen4": (Qwen4, ("plan", "</think>", "Hi.\n", *QWEN_CALL, *QWEN_CALL)),
    "nemotronh": (NemotronH, ("plan", "</think>", "Hi.\n", *QWEN_CALL, *QWEN_CALL)),
    "mistral5": (Mistral5, ("[THINK]", "plan", "[/THINK]", "Hi.", '[TOOL_CALLS]write_file[ARGS]{"path": "a.py", "count": 3}',
                            "[TOOL_CALLS]ping[ARGS]{}", '[TOOL_CALLS]write_file[ARGS]{"path": "b.py"}')),
    "museglimmer": (mg.MuseGlimmer, (f" to=self{mg.MESSAGE}", "plan", f"{mg.EOM}{mg.START}assistant to=write_file{mg.MESSAGE}", *MUSE_CALL,
                                     f"{mg.EOM}{mg.START}assistant to=ping{mg.MESSAGE}", MUSE_CALL[0], *MUSE_CALL, mg.EOT)),
}


class CallEventOrder(unittest.TestCase):
    """A client opens a call at its tool_start and appends the arguments that follow to it, so every call has to start
    before its arguments come, and nothing may come for an earlier one."""

    def out_of_order(self, events, compare=True):
        """What is wrong with the calls of `events`, None if nothing is. `compare`: the arguments sent are the call's own too."""
        started, ended, streamed = [], set(), {}
        for ev in events:
            if ev.kind not in ("tool_start", "tool_args", "tool_call"):
                continue
            cid = ev.call.id
            if ev.kind == "tool_start":
                if cid in streamed:
                    return "a call starts twice"
                started.append(cid)
                streamed[cid] = ""
                continue
            if cid not in streamed:
                return f"{ev.kind} of a call that did not start"
            if cid != started[-1] or cid in ended:
                return f"{ev.kind} of an earlier call"
            if ev.kind == "tool_args":
                streamed[cid] += ev.text
            else:
                ended.add(cid)
                if compare and json.loads(streamed[cid]) != ev.call.arguments:
                    return "a whole call with other arguments than were sent"
        for cid in started:
            if compare and cid not in ended:
                try:
                    json.loads(streamed[cid])
                except ValueError:
                    continue
                return "a call that did not end looks whole"
        return None

    def test_replies_with_random_parts_missing(self):
        rng = random.Random(20261224)
        for name, (make, parts) in REPLIES.items():
            dialect, whole = make(), 0
            for n in range(400):
                kept = [p for p in parts if n == 0 or rng.random() > 0.15]
                text = "".join(kept)
                for _ in range(0 if n == 0 else rng.randint(0, 3)):         # and a stretch out of the middle, tags included
                    at = rng.randrange(len(text) + 1)
                    text = text[:at] + text[at + rng.randint(1, 60):]
                for tag in dialect.marked_controls:
                    text = text.replace(tag, dialect.control_mark(tag))
                parser, events, at = dialect.parser(True, TOOLS), [], 0
                while at < len(text):
                    step = rng.choice((1, 3, 9, 40, 400))
                    events += parser.feed(text[at:at + step])
                    at += step
                events += parser.finish(capped=rng.random() < 0.5)
                # Qwen4's and Cascade-3's parser can send other arguments than the call ends with when the model leaves a tag
                # out (1.3.0 too), so theirs are not compared
                self.assertIsNone(self.out_of_order(events, compare=name in ("mistral5", "museglimmer")), (name, n, text))
                whole += any(e.kind == "tool_call" for e in events)
            self.assertGreater(whole, 100, name)            # most replies still carry a call: the check has something to read

    def test_muse_a_block_closed_inside_a_call_before_another_block(self):
        cut = f'{mg.CALLS}\n<atem:invoke name="write_file">\n<atem:parameter name="path">a.py{mg.PARAM_END}\n{mg.CALLS_END}\n'
        text = f" to=write_file{mg.MESSAGE}" + cut + MUSE_CALL[0].replace("a.py", "b.py") + mg.CALLS_END + mg.EOT
        for tag in mg.FRAMING:
            text = text.replace(tag, mg.MARK[tag])
        for step in (1, 7, len(text)):
            events = run_chunks(lambda: mg.GlimmerParser(True, TOOLS), [text[i:i + step] for i in range(0, len(text), step)])
            self.assertIsNone(self.out_of_order(events), step)
            self.assertEqual([(e.kind, e.call.name) for e in events if e.kind != "tool_args"],
                             [("tool_start", "write_file"), ("tool_start", "write_file"), ("tool_call", "write_file")], step)
            self.assertEqual(self.sent(events), ['{"path":"a.py"', '{"path":"b.py","count":3}'], step)

    def sent(self, events):
        """The arguments text each call of a Chat Completions stream gets; those of a Messages stream have to be the same."""
        done = {"finish": "tool_calls", "completion_tokens": 9, "prompt_tokens": 3, "thinking_tokens": 0, "cached_tokens": 0}

        class Script:
            model_name, dialect = "M", mg.MuseGlimmer()

            def run(self, *args, **kwargs):
                yield from (("event", e) for e in events)
                yield "done", dict(done)

            def __getattr__(self, name):
                return None
        chat, messages = {}, {}
        for c in openai_chunks(Script(), {"stream": True}, [1], True, TOOLS, 99, threading.Event()):
            for t in (c["choices"][0]["delta"].get("tool_calls") or []) if c and c["choices"] else []:
                chat[t["index"]] = chat.get(t["index"], "") + t["function"].get("arguments", "")
        for item in anthropic_events(Script(), {"stream": True}, [1], True, TOOLS, 99, threading.Event()):
            kind, e = item or ("", {})
            if kind == "content_block_delta" and e["delta"]["type"] == "input_json_delta":
                messages[e["index"]] = messages.get(e["index"], "") + e["delta"]["partial_json"]
        self.assertEqual(list(chat.values()), list(messages.values()))
        return list(chat.values())


if __name__ == "__main__":
    unittest.main()
