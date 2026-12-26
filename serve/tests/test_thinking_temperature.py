"""The `thinking_temperature` request key: the thinking passes are sent as `temperature`, never as an engine-side
switch, and a GEN line that does carry think_temp and think_close has both."""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.config import checked_sampling  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.service_think import phase_sampling  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

PHASE_KEYS = ("thinking_temperature", "think_close", "think_close_seq")


class ThinkingTemperatureKeys(unittest.TestCase):
    def keys(self, sampling):
        return ProcessEngine.sampling_keys(sampling).split()

    def test_pair_is_emitted(self):
        self.assertEqual(self.keys({"temperature": 0.6, "thinking_temperature": 0.9, "think_close": 100}),
                         ["temperature=0.6", "think_temp=0.9", "think_close=100"])

    def test_zero_thinking_temperature_is_a_value(self):
        # 0 is a real thinking temperature (greedy thinking), not a missing field
        self.assertIn("think_temp=0.0", self.keys({"thinking_temperature": 0, "think_close": 7}))

    def test_negative_or_missing_disables(self):
        self.assertNotIn("think_temp", self.keys({"thinking_temperature": -1, "think_close": 7}))
        self.assertNotIn("think_temp", self.keys({"thinking_temperature": 0.9}))
        self.assertNotIn("think_close", self.keys({"thinking_temperature": 0.9}))

    def test_out_of_range_is_refused(self):
        with self.assertRaises(ValueError):
            checked_sampling({"thinking_temperature": -1})
        checked_sampling({"thinking_temperature": 0})
        checked_sampling({"thinking_temperature": 0.9})

    def test_no_thinking_field_is_absent(self):
        self.assertEqual(self.keys({"temperature": 0.7}), ["temperature=0.7"])

    def test_think_close_seq_valid_and_invalid(self):
        checked_sampling({"think_close": -1})
        checked_sampling({"think_close": 0})
        checked_sampling({"think_close": 2**31 - 1})
        checked_sampling({"think_close_seq": "623,411,30"})
        checked_sampling({"think_close_seq": "1,2,3,4"})
        checked_sampling({"think_close_seq": "0,2147483647"})
        self.assertIn(
            "think_close_seq=623,411,30",
            self.keys({"thinking_temperature": 0.9, "think_close": 100, "think_close_seq": "623,411,30"}),
        )
        for bad_tc in (-2, "100", True, 1.5, 2**31, 10**400, float("inf"), float("nan")):
            with self.subTest(think_close=bad_tc):
                with self.assertRaises(ValueError):
                    checked_sampling({"think_close": bad_tc})
                self.assertNotIn("think_close=", ProcessEngine.sampling_keys(
                    {"thinking_temperature": 0.9, "think_close": bad_tc}))
        for bad_seq in ("100\nQUIT", "100\r\nSTOP", "100\0STOP", "100 200", "", "1,2,3,4,5", "-1",
                        "2147483648", "1,2147483648", "١٢٣", [100, 200], 100):
            with self.subTest(think_close_seq=bad_seq):
                with self.assertRaises(ValueError):
                    checked_sampling({"think_close_seq": bad_seq})
                emitted = ProcessEngine.sampling_keys(
                    {"thinking_temperature": 0.9, "think_close": 100, "think_close_seq": bad_seq}
                )
                self.assertNotIn("think_close_seq=", emitted)
                self.assertNotIn("\n", emitted)
                self.assertNotIn("\r", emitted)
                self.assertNotIn("\0", emitted)

    def test_final_gen_keys_reject_control_bytes(self):
        for bad in ("\nQUIT", "\rSTOP", "\0STOP"):
            with self.subTest(bad=bad), patch("serve.engine.process.logprobs_key", return_value=bad):
                with self.assertRaisesRegex(ValueError, "engine sampling keys"):
                    ProcessEngine.sampling_keys({})

    def test_engine_without_soft_stop_resumes_at_answer_temperature(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, ["plan</think>wrong", "answer"])
        svc = Service(engine, tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] /
                      "chat_template.jinja"))
        request = {"temperature": 0.2, "thinking_temperature": 0.9}
        events = list(svc.run(tok.encode("prompt"), True, None, 64, request, threading.Event()))
        self.assertEqual([s["temperature"] for _, s in engine.requests], [0.9, 0.2])
        self.assertNotIn("thinking_temperature", engine.requests[1][1])
        self.assertEqual("".join(e.text for k, e in events if k == "event" and e.kind == "content"), "answer")

    def test_a_model_that_opens_its_block_itself_thinks_at_its_own_temperature(self):
        # Mistral 5 writes [THINK] first; a reply that does not think takes the answer's temperature after a few tokens
        from serve.models.mistral5 import Mistral5

        class Tok(ByteTokenizer):
            SPECIALS = ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"]
        for first, reasoning in (("[THINK]plan[/THINK]wrong", "plan"), ("answer", "")):
            tok = Tok()
            engine = MockEngine(tok, [first, "answer</s>" if reasoning else "nswer</s>"])
            svc = Service(engine, tok, None, dialect=Mistral5())
            request = {"temperature": 0.2, "thinking_temperature": 0.9}
            events = list(svc.run(tok.encode("prompt"), True, None, 256, request, threading.Event()))
            self.assertEqual([s["temperature"] for _, s in engine.requests], [0.9, 0.2])
            text = {kind: "".join(e.text for k, e in events if k == "event" and e.kind == kind) for kind in ("reasoning", "content")}
            self.assertEqual(text, {"reasoning": reasoning, "content": "answer"})

    def test_muse_glimmers_thinking_ends_at_its_end_token(self):
        from serve.models.museglimmer import OWN_TOKENS, EOM, MuseGlimmer

        class Tok(ByteTokenizer):
            SPECIALS = list(OWN_TOKENS)
        tok = Tok()
        svc = Service(MockEngine(tok, ""), tok, None, dialect=MuseGlimmer())
        self.assertEqual([svc.think_close_id()], tok.encode(EOM, parse_special=True))

    def test_a_reply_of_messages_thinks_at_its_own_temperature(self):
        # Muse Glimmer opens its thinking itself, as a message to "self" after the header
        from serve.models.museglimmer import EOM, EOT, MESSAGE, OWN_TOKENS, ROLE, START, MuseGlimmer

        class Tok(ByteTokenizer):
            SPECIALS = list(OWN_TOKENS)

        class Plain:
            source = ""

            def render(self, messages, **kwargs):
                return "prompt"
        tok = Tok()
        engine = MockEngine(tok, [" to=self" + MESSAGE + "plan" + EOM + "x" * 40, START + ROLE + " to=user" + MESSAGE + "answer" + EOT])
        svc = Service(engine, tok, Plain(), dialect=MuseGlimmer())
        request = {"temperature": 0.2, "thinking_temperature": 0.9}
        events = list(svc.run(tok.encode("prompt"), True, None, 256, request, threading.Event()))
        self.assertEqual([s["temperature"] for _, s in engine.requests], [0.9, 0.2])
        self.assertNotIn("thinking_temperature", engine.requests[1][1])
        text = {kind: "".join(e.text for k, e in events if k == "event" and e.kind == kind) for kind in ("reasoning", "content")}
        self.assertEqual(text, {"reasoning": "plan", "content": "answer"})

    def test_no_engine_line_of_a_phased_request_carries_the_phase_keys(self):
        # An engine with several requests in one window keeps one thinking phase for all of them (Qwen4), so a
        # think_temp on one line also draws the requests beside it at that temperature. The passes are told their
        # temperature instead.
        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        for defaults, request, temperatures in (
            ({}, {"temperature": 0.2, "thinking_temperature": 1.5}, ["temperature=1.5", "temperature=0.2"]),
            ({}, {"thinking_temperature": 1.5}, ["temperature=1.5", None]),
            ({}, {"temperature": 0.2, "thinking_temperature": 0}, [None, "temperature=0.2"]),
            ({"thinking_temperature": 1.5}, {"temperature": 0.2}, ["temperature=1.5", "temperature=0.2"]),
            ({}, {"temperature": 0.2, "thinking_temperature": 1.5, "think_close": 100, "think_close_seq": "1,2"},
             ["temperature=1.5", "temperature=0.2"]),
        ):
            with self.subTest(defaults=defaults, request=request):
                tok = ByteTokenizer()
                # no soft stop, so the thinking and the answer are two passes, each with its own line
                engine = MockEngine(tok, ["plan</think>wrong", "answer"])
                svc = Service(engine, tok, template, sampling_defaults=defaults)
                list(svc.run(tok.encode("prompt"), True, None, 64, request, threading.Event()))
                lines = [ProcessEngine.sampling_keys(s).split() for _, s in engine.requests]
                self.assertEqual(len(lines), len(temperatures))
                for line, temperature in zip(lines, temperatures):
                    self.assertEqual([k for k in line if k.startswith("think_")], [], line)
                    self.assertEqual([k for k in line if k.startswith("temperature=")],
                                     [temperature] if temperature else [], line)

    def test_request_and_default_temperature_get_closing_ids(self):
        for defaults, request, expected in (
            ({}, {"thinking_temperature": 0.9}, (0.9, 37, "12,34")),
            ({"thinking_temperature": 0.7}, None, (0.7, 37, "12,34")),
            ({"thinking_temperature": 0.7}, {"thinking_temperature": 0.0}, (0.0, 37, "12,34")),
            ({}, {"thinking_temperature": 0.9, "think_close": None, "think_close_seq": None},
             (0.9, 37, "12,34")),
            ({}, {"thinking_temperature": 0.9, "think_close": 100, "think_close_seq": "1,2"},
             (0.9, 100, "1,2")),
        ):
            with self.subTest(defaults=defaults, request=request):
                tok = ByteTokenizer()
                engine = MockEngine(tok, "plan</think>\n\nanswer")
                svc = Service(engine, tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] /
                              "chat_template.jinja"), sampling_defaults=defaults)
                original = None if request is None else dict(request)
                with patch.object(svc, "think_close_id", return_value=37), \
                     patch.object(svc, "think_close_seq", return_value=[12, 34]), \
                     patch("serve.service.phase_sampling", wraps=phase_sampling) as passes:
                    list(svc.run(tok.encode("prompt"), True, None, 64, request, threading.Event()))
                # the request as Service.run completed it, and the first pass as the engine got it
                completed = passes.call_args_list[0].args[0]
                self.assertEqual(tuple(completed[k] for k in PHASE_KEYS), expected)
                sent = engine.requests[0][1]
                self.assertEqual(sent["temperature"], expected[0])
                self.assertEqual([k for k in PHASE_KEYS if k in sent], [])
                self.assertEqual(request, original)

    def test_non_default_dialects_use_their_own_reasoning_close_tag(self):
        from serve.models.ernie55 import Ernie55
        from serve.models.gemma4 import Gemma4
        from serve.models.hy4flash import Hy4Flash
        from serve.models.inkling2 import Inkling2
        from serve.models.mistral5 import Mistral5
        from serve.models.qwen import Qwen

        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        for dialect in (Gemma4(), Ernie55(), Hy4Flash(), Inkling2(), Mistral5(), Qwen()):
            tag = dialect.reasoning_close.strip()
            with self.subTest(dialect=dialect.name, tag=tag):
                class DialectTok(ByteTokenizer):
                    SPECIALS = [tag]

                tok = DialectTok()
                want_id = tok.encode(tag, parse_special=True)[-1]
                want_seq = list(tok.encode(tag, parse_special=False))
                engine = MockEngine(tok, "plan" + tag + "answer")
                svc = Service(engine, tok, template, dialect=dialect)
                self.assertEqual(svc.think_close_id(), want_id)
                self.assertNotEqual(want_id, ord(">"))
                self.assertEqual(svc.think_close_seq(), want_seq)


if __name__ == "__main__":
    unittest.main()
