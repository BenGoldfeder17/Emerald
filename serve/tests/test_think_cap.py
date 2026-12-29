"""The thinking limit the engine keeps itself (think_cap=): the cut falls on the limit's token whatever the engine's window,
alone or beside other requests, and a reply whose thinking fits is one run, as without a limit.

A fake engine behind the real ProcessEngine and Service decodes whole windows, as the engine does. The answer it writes names
the characters it thought, so a cut one token later is another answer."""
import importlib
import inspect
import pkgutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve import models
from serve.engine import lifeline
from serve.engine.process import ProcessEngine
from serve.engine.think_cap import ThinkCap
from serve.frontend import ChatTemplate
from serve.models.mistral5 import EOS, THINK, THINK_END, Mistral5
from serve.models.museglimmer import EOM, EOT, MESSAGE, OWN_TOKENS, ROLE, START, MuseGlimmer
from serve.prompt import PromptText
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "tests/data/serve/think_cap_cases.txt"
CTX = 4096
THOUGHT = "Weighing each option in turn, once more. "

FAKE = r'''import queue, sys, threading, time
root, slots, window, thought, log = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), open(sys.argv[5], "a")
part, muse = int(sys.argv[6]), sys.argv[7] == "muse"   # part: a run alone ends after so many tokens, as on STOP
knows = sys.argv[8]    # what INFO says of think_cap=
sys.path.insert(0, root)
from serve.engine.think_cap import ThinkCap
from serve.models.museglimmer import EOM, EOT, MESSAGE, OWN_TOKENS, ROLE, START
from serve.util.text import ByteTokenizer
class Muse(ByteTokenizer):
    SPECIALS = list(OWN_TOKENS)
tok, lines, stop = Muse() if muse else ByteTokenizer(), queue.Queue(), threading.Event()
END = tok.encode(EOT, parse_special=True)[0] if muse else 257
prompts, seq = {}, 0
def say(*words):
    print(*words, flush=True)
def reader():
    global seq
    rd = sys.stdin.buffer
    for raw in iter(rd.readline, b""):
        l = raw.decode().strip()
        if l == "STOP":
            stop.set()
        elif l.startswith("PROMPT"):
            text = l.startswith("PROMPT ")
            ids = tok.encode(rd.read(int(l.split()[1])).decode(), parse_special=True) if text else [int(x) for x in l.split()[-1].split(",")]
            seq += 1
            prompts[seq] = ids
            say("PROMPT", seq, len(ids))
        elif l.startswith("GENT "):
            seq += 1
            f = l.split()
            prompts[seq] = tok.encode(rd.read(int(f[-1])).decode(), parse_special=True)
            say("PT", len(prompts[seq]), f[1])
            lines.put(" ".join(["GEN", *f[1:-1], f"#{seq}"]))
        else:
            lines.put(l)
    lines.put("QUIT")
threading.Thread(target=reader, daemon=True).start()
say(f"INFO text_prompt=1 think_cap={knows}" + (f" batch_slots={slots} slot_cache=1" if slots else ""))
say("READY 4096 stop")
THOUGHT = ("Weighing each option in turn, once more. " * (thought // 41 + 1))[:thought]
def rest(ids):
    """What the model writes after the prompt: its thinking from where it is, then an answer that tells its length."""
    if muse:
        said = tok.decode(ids).split("PROMPT-END", 1)[1]
        whole = f" to=self{MESSAGE}{THOUGHT}{EOM}{START}{ROLE} to=user{MESSAGE}its own answer{EOT}"
        if not whole.startswith(said):
            whole = said.split(START + ROLE)[0] + START + ROLE + f" to=user{MESSAGE}the answer after the limit{EOT}"
        return tok.encode(whole[len(said):], parse_special=True)
    said = tok.decode(ids).rsplit("<think>\n", 1)[-1]
    think, closed, answer = said.partition("</think>")
    if not closed:
        if think.startswith(THOUGHT):       # a run that ended inside the close goes on in it
            return tok.encode(("</think>\n\n" + f"Thought {len(THOUGHT)}." * 8)[len(think) - len(THOUGHT):]) + [END]
        return tok.encode(THOUGHT[len(think):] + "</think>\n\n" + f"Thought {len(THOUGHT)}." * 8) + [END]
    whole = "\n\n" + f"Thought {len(think)}." * 8
    return tok.encode(whole[len(answer):]) + [END]
class Run:
    def __init__(self, f, max_new):
        ref, _, more = f[-1].partition("+")
        self.prompt = (list(prompts[int(ref[1:])]) if ref.startswith("#") else [int(x) for x in ref.split(",")]) + [int(x) for x in more.split(",") if x]
        self.left, self.max_new, self.n, self.stopped = rest(self.prompt), max_new, 0, False
        spec = next((w[10:] for w in f if w.startswith("think_cap=")), "")
        self.cap = ThinkCap.parse(spec) if spec else ThinkCap()
        heat = next((w[12:] for w in f if w.startswith("temperature=")), "0")
        log.write(f"run {spec or '-'} {max_new} {heat} {len(self.prompt)}\n"); log.flush()
    def window(self, rows):
        """(tokens, finish or None): a whole window is decoded, and what the reply may not hold is dropped."""
        out = []
        for t in self.left[:rows]:
            out.append(t)
            self.cap.note(t)
            self.n += 1
            if t == END or self.n >= self.max_new or self.cap.reached:
                break
        self.left = self.left[len(out):]
        fin = "stop" if out[-1] == END else "length" if self.n >= self.max_new or self.cap.reached else "cancel" if self.stopped else None
        return out, fin
active = {}
while True:
    try:
        l = lines.get(timeout=0.001 if active else None)
    except queue.Empty:
        l = ""
    f = l.split()
    if l == "QUIT":
        break
    if l.startswith("PMATCH "):
        say("PMATCH", f[1], *["0:0"] * slots)
    elif l.startswith("BSTOP ") and int(f[1]) in active:
        active[int(f[1])].stopped = True
    elif l.startswith("GEN "):
        stop.clear()
        r, fin = Run(f, int(f[1])), None
        say("PP", len(r.prompt), len(r.prompt), "1.0")
        while fin is None:
            time.sleep(0.0005)
            r.stopped = stop.is_set()
            rows = 1 if muse and r.n < 20 else window      # nothing to draft from at the opening
            out, fin = r.window(min(rows, part - r.n) if part else rows)
            if part and r.n >= part and fin is None:
                fin = "cancel"
            for t in out:
                say("T", t)
        say("DONE", r.n, len(r.prompt), "1.0 1.0", fin)
    elif l.startswith("BGEN "):
        b, r = int(f[1]), Run(f, int(f[2]))
        out, fin = r.window(1)
        say("T", out[0])
        say("DONE", 1, len(r.prompt), "1.0 1.0", "length")
        say("BADM", b, 0 if fin else 1)
        if not fin:
            active[b] = r
    for b, r in list(active.items()):
        out, fin = r.window(max(1, window // len(active)))
        say("BT", b, *out)
        if fin:
            say("BDONE", b, r.n, fin, "1.0")
            del active[b]
'''


class MuseTok(ByteTokenizer):
    SPECIALS = list(OWN_TOKENS)


class MusePrompt:
    source = ""

    def render(self, messages, **kwargs):
        return messages[-1]["content"] + " PROMPT-END"


class Rule(unittest.TestCase):
    def test_the_shared_table(self):
        cases = [line for line in CASES.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
        self.assertGreaterEqual(len(cases), 17)
        for line in cases:
            spec, tokens, at = (part.strip() for part in line.split("|"))
            with self.subTest(line=line):
                cap, reached = ThinkCap.parse(spec), 0
                for n, t in enumerate(map(int, tokens.split()), 1):
                    cap.note(t)
                    if cap.reached:
                        reached = n
                        break
                self.assertEqual(reached, int(at))

    def test_a_run_moved_at_any_token_ends_where_it_would_have(self):
        # the engine's second run knows only the key: an opening or a close begun in the first run is in it
        lines = [line for line in CASES.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
        lines += ["250:0:200008:328,19669,200023 | 328 19669 200023 " + "5 " * 300 + "| 252",      # Muse Glimmer's own
                  "9:1:7/20,20,21: | 1 20 20 20 21 " + "5 " * 20 + "| 0"]
        for line in lines:
            spec, tokens, at = (part.strip() for part in line.split("|"))
            tokens, at = [int(t) for t in tokens.split()], int(at)
            for moved in range(1, at or len(tokens)):
                with self.subTest(line=line[:60], moved=moved):
                    server = ThinkCap.parse(spec)
                    for t in tokens[:moved]:
                        server.note(t)
                    key, ends = server.key(), 0
                    if key:
                        engine = ThinkCap.parse(key.split("=")[1])
                        for n, t in enumerate(tokens[moved:], moved + 1):
                            engine.note(t)
                            if engine.reached:
                                ends = n
                                break
                    self.assertEqual(ends, at)

    def test_a_run_that_goes_on_names_what_is_left(self):
        cap = ThinkCap([[7], [20, 21]], [30], inside=True, left=5)
        self.assertEqual(cap.key(), " think_cap=5:1:7/20,21:30")
        for t in (1, 2):
            cap.note(t)
        self.assertEqual(cap.key(), " think_cap=3:1:7/20,21:30")
        cap.note(7)
        self.assertEqual(cap.key(), " think_cap=3:0:7/20,21:30")
        cap.note(9)
        self.assertEqual(cap.key(), " think_cap=3:0:7/20,21:30", "only what may begin a tag is sent")
        cap = ThinkCap([[7], [20, 21]], [30, 31, 32], inside=False, left=5)
        for t in (30, 31):
            cap.note(t)
        self.assertEqual(cap.key(), " think_cap=5:0:7/20,21:30,31,32:30,31")
        for t in (32, 1, 20):
            cap.note(t)
        self.assertEqual(cap.key(), " think_cap=2:1:7/20,21:30,31,32:20")
        closed = ThinkCap([[7]], left=5)
        closed.note(7)
        self.assertEqual(closed.key(), "", "the thinking is over and cannot open again: no limit any more")
        self.assertEqual(ThinkCap([[7]]).key(), "", "not settled yet")


class EngineKeepsTheLimit(unittest.TestCase):
    TEXT = ("one", "two", "three", "four")

    def service(self, slots, window, thought=3000, part=0, muse=False, knows=1):
        d = tempfile.TemporaryDirectory(prefix="think-cap-")
        self.addCleanup(d.cleanup)
        script, self.log = Path(d.name) / "engine.py", Path(d.name) / "runs.txt"
        script.write_text(FAKE, encoding="utf-8")
        real = lifeline.popen

        def popen(cmd, **kw):       # the engine's command line starts the script instead
            return real([sys.executable, str(script), str(ROOT), str(slots), str(window), str(thought), str(self.log), str(part),
                         "muse" if muse else "-", str(knows)], **kw)
        with mock.patch.object(lifeline, "popen", popen):
            engine = ProcessEngine("basalt", [])
        self.addCleanup(engine.close)
        if muse:
            return Service(engine, MuseTok(), MusePrompt(), dialect=MuseGlimmer(), fit_max_tokens=True)
        tok = ByteTokenizer()
        svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"), fit_max_tokens=True)
        return svc

    def ask(self, svc, question="one", cap=1200, clip=True, sampling=None):
        text = svc.render_text([{"role": "user", "content": question}], None, {})[0]
        prompt = PromptText(svc.tok, text, clip=clip)
        events = list(svc.run(prompt, True, None, cap, sampling or {}, threading.Event()))
        said = {kind: "".join(e.text or "" for k, e in events if k == "event" and e.kind == kind) for kind in ("reasoning", "content")}
        return said["reasoning"], said["content"], events[-1][1]

    def runs(self):
        return [line.split()[1:] for line in self.log.read_text().splitlines()]

    def test_the_cut_is_the_limit_at_every_window(self):
        for clip in (True, False):
            for slots in (0, 4):
                for window in (1, 7, 16, 64):
                    with self.subTest(clip=clip, slots=slots, window=window):
                        svc = self.service(slots, window)
                        budget = svc.answer_budget({}, 1200, None)
                        thought, answer, done = self.ask(svc, clip=clip)
                        kept = thought.split("\n\nI have thought")[0]
                        self.assertEqual(len(kept), budget)
                        self.assertEqual(done["finish"], "stop")
                        self.assertIn(f"Thought {len(thought)}", answer)
                        first, second = self.runs()
                        self.assertEqual(first[0].split(":")[0], str(budget))
                        self.assertEqual(first[1], "1200", "the run keeps the whole cap: only the thinking is limited")
                        self.assertEqual(second[0], "-", "the answer has no limit")
                        svc.engine.close()

    def test_a_limit_the_request_names(self):
        for slots in (0, 4):
            with self.subTest(slots=slots):
                svc = self.service(slots, 64)
                thought, _, _ = self.ask(svc, sampling={"reasoning_budget_tokens": 77})
                self.assertEqual(len(thought.split("\n\nI have thought")[0]), 77)
                svc.engine.close()

    def test_thinking_that_fits_is_one_run_past_the_limit(self):
        # 560 characters of thinking under a limit near 600, an answer that takes the reply past it: nothing stops
        for slots in (0, 4):
            for clip in (True, False):
                with self.subTest(slots=slots, clip=clip):
                    svc = self.service(slots, 64, thought=560)
                    self.assertLess(560, svc.answer_budget({}, 1200, None))
                    self.assertGreater(560 + 8 * len("Thought 560."), svc.answer_budget({}, 1200, None))
                    thought, answer, done = self.ask(svc, clip=clip)
                    self.assertEqual((len(thought.rstrip("\n")), answer, done["finish"]), (560, "Thought 560." * 8, "stop"))
                    self.assertEqual(len(self.runs()), 1)
                    svc.engine.close()

    def test_the_answer_after_the_limit_keeps_the_second_lookup_source(self):
        svc = self.service(4, 64)
        source, seen = "one line of a file\n" * 40, []
        real = svc.engine._generate_batched

        def run(ids, held, *args, **kw):
            seen.append(held.get("aux"))
            return real(ids, held, *args, **kw)
        with mock.patch.object(svc.engine, "_generate_batched", run):
            done = self.ask(svc, sampling={"_lookup_views": source})[2]
        self.assertEqual(len(seen), 2)
        self.assertNotIn(None, seen)
        self.assertEqual(done["timings"]["lookup_source_tokens"], len(source))

    def test_a_limit_inside_a_call_in_the_thinking_does_not_hand_the_source_out_again_and_again(self):
        # Qwen4 may write a call while it thinks. The thinking cannot be closed inside it, so behind the limit each of its
        # tokens is a run of its own: none of those holds the second source, the runs that may write the answer do
        from serve.models.qwen4 import Qwen4
        tok = type("Tok", (ByteTokenizer,), {"SPECIALS": [*ByteTokenizer.SPECIALS, "<think>", "</think>", "<tool_call>", "</tool_call>"]})()
        call = "<tool_call>\n<function=f>\n<parameter=a>\n" + "x = 1; " * 20 + "\n</parameter>\n</function>\n</tool_call>"
        whole, answer, passes = "plan\n" + call + "</think>", "\n\nThe answer is 42.<|im_end|>", []

        class Engine:
            max_context, caps_thinking, ends_with_thinking = 8192, True, True

            def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None):
                first = isinstance(ids, PromptText)
                passes.append(bool(sampling.get("_lookup_views")) and (first or "_lookup_tokenizer" in sampling))
                cap, ids = sampling.get("_think_cap") or ThinkCap(), ids.ids() if first else ids
                said = tok.decode(ids)[len("prompt"):]
                for t in tok.encode((whole + answer)[len(said):] if whole.startswith(said) else answer, parse_special=True)[:max_new]:
                    cap.note(t)
                    yield t
                    if cap.reached:
                        return
        tools = [{"name": "f", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}]
        for heat in ({}, {"thinking_temperature": 0.9}):
            with self.subTest(heat=heat):
                passes.clear()
                svc = Service(Engine(), tok, MusePrompt(), dialect=Qwen4())
                sampling = {"temperature": 0.2, "reasoning_budget_tokens": 8, "_lookup_views": "one line of a file\n" * 9, **heat}
                events = list(svc.run(PromptText(tok, "prompt"), True, tools, 2000, sampling, threading.Event()))
                self.assertEqual("".join(e.text or "" for k, e in events if k == "event" and e.kind == "content").strip(), "The answer is 42.")
                self.assertGreater(len(passes), len(tok.encode(call, parse_special=True)) - 8)
                self.assertEqual((passes[0], passes[-1]), (True, True))
                self.assertLess(sum(passes), 8)

    def test_no_limit_sends_none(self):
        svc = self.service(4, 64, thought=900)
        thought, answer, _ = self.ask(svc, sampling={"reasoning_budget_tokens": -1})
        self.assertEqual(answer, "Thought 900." * 8)
        self.assertEqual([r[0] for r in self.runs()], ["-"])

    def test_the_same_beside_other_requests(self):
        # solo runs move into slots and back while others come and go: the parts of a run share one limit
        svc = self.service(4, 64)
        alone = {q: self.ask(svc, q)[:2] for q in self.TEXT}
        for rounds in range(2, 42):                     # with the round alone; as many as it takes on a busy PC
            out = {}
            threads = [threading.Thread(target=lambda q=q: out.update({q: self.ask(svc, q)[:2]})) for q in self.TEXT]
            for t in threads:
                t.start()
            for t in threads:
                t.join(60)
            self.assertEqual(out, alone)
            parts = len(self.runs()) - 2 * rounds * len(self.TEXT)
            if rounds >= 5 and parts > 0:
                break
        self.assertGreater(parts, 0, "some runs were in parts")

    def test_a_run_moved_inside_the_close(self):
        # the run alone ends at each token of a close spelled in ordinary ones, and the rest comes from a slot
        for part in range(558, 572):
            with self.subTest(part=part):
                svc = self.service(4, 64, thought=560, part=part)
                thought, answer, done = self.ask(svc)
                self.assertEqual((len(thought.rstrip("\n")), answer, done["finish"]), (560, "Thought 560." * 8, "stop"))
                self.assertGreater(len(self.runs()), 1)
                svc.engine.close()

    def test_a_run_moved_inside_muses_opening(self):
        opening = len(MuseTok().encode(MuseGlimmer.thinking_open, parse_special=True))
        whole = self.service(4, 16, muse=True)
        want = self.ask(whole)
        budget = whole.answer_budget({}, 1200, None)
        self.assertEqual(want[0].split("\n\nI have thought")[0], (THOUGHT * 80)[:budget - 1], "the opening's last token counts")
        self.assertEqual((want[1], want[2]["finish"]), ("the answer after the limit", "stop"))
        whole.engine.close()
        for part in range(1, opening + 2):
            with self.subTest(part=part):
                svc = self.service(4, 16, part=part, muse=True)
                svc.engine._may_go_solo = lambda *a: False     # as beside others: it stays in its slot
                self.assertEqual(self.ask(svc)[:2], want[:2])
                svc.engine.close()

    def test_muse_beside_other_requests(self):
        svc = self.service(4, 16, muse=True)
        want = self.ask(svc)[:2]
        for _ in range(4):
            out = {}
            threads = [threading.Thread(target=lambda q=q: out.update({q: self.ask(svc, q)[:2]})) for q in self.TEXT]
            for t in threads:
                t.start()
            for t in threads:
                t.join(60)
            self.assertEqual(out, {q: want for q in self.TEXT})

    def test_an_engine_that_misses_the_limit_is_stopped_from_the_server(self):
        # the engine does not see the opening (its key is spoiled): the old late stop closes the thinking
        real = ThinkCap.key
        with mock.patch.object(ThinkCap, "key", lambda cap: real(cap).rsplit(":", 1)[0] + ":999"
                               if real(cap) else ""):
            svc = self.service(4, 16, muse=True)
            thought, answer, done = self.ask(svc)
        budget = svc.answer_budget({}, 1200, None)
        kept = len(thought.split("\n\nI have thought")[0])
        self.assertGreaterEqual(kept, budget)
        self.assertLessEqual(kept, budget + 128)
        self.assertEqual((answer, done["finish"]), ("the answer after the limit", "stop"))

    def test_a_prompt_over_the_context_is_refused_and_the_engine_goes_on(self):
        for slots in (0, 4):
            with self.subTest(slots=slots):
                svc = self.service(slots, 16)
                with self.assertRaisesRegex(ValueError, "context"):
                    self.ask(svc, "x" * CTX)
                self.assertEqual(self.ask(svc)[2]["finish"], "stop")
                svc.engine.close()


class TheAnswersOwnTemperature(unittest.TestCase):
    """`thinking_temperature`: the engine that knows how (INFO think_cap=2) ends the thinking's run on the close itself."""
    service, ask, runs = EngineKeepsTheLimit.service, EngineKeepsTheLimit.ask, EngineKeepsTheLimit.runs
    TEXT, HOT = EngineKeepsTheLimit.TEXT, {"thinking_temperature": 0.9, "temperature": 0.2}
    UNLIMITED = {"reasoning_budget_tokens": -1}

    def test_the_answer_begins_a_run_of_its_own(self):
        for limit, clip in (({}, True), (self.UNLIMITED, True), (self.UNLIMITED, False)):
            for slots in (0, 4):
                for window in (7, 64):
                    with self.subTest(limit=limit, clip=clip, slots=slots, window=window):
                        svc = self.service(slots, window, thought=560, knows=2)
                        thought, answer, done = self.ask(svc, clip=clip, sampling={**self.HOT, **limit})
                        self.assertEqual((len(thought.rstrip("\n")), answer, done["finish"]), (560, "Thought 560." * 8, "stop"))
                        first, second = self.runs()
                        self.assertEqual((first[0].split(":")[1], first[2]), ("1e", "0.9"))
                        if limit:
                            self.assertEqual(first[0].split(":")[0], "2147483647", "the largest the engine reads")
                        self.assertEqual((second[0], second[2]), ("-", "0.2"))
                        closed = len(svc.tok.encode("</think>", parse_special=True))
                        self.assertEqual(int(second[3]) - int(first[3]), 560 + closed, "the answer's run begins right behind the close")
                        self.assertNotIn("reasoning_wrap_up", done)
                        svc.engine.close()

    def test_a_limit_still_ends_the_thinking(self):
        for slots in (0, 4):
            with self.subTest(slots=slots):
                svc = self.service(slots, 64, knows=2)
                thought, answer, done = self.ask(svc, sampling={**self.HOT, "reasoning_budget_tokens": 77})
                self.assertEqual(len(thought.split("\n\nI have thought")[0]), 77)
                self.assertEqual((done["finish"], done["reasoning_wrap_up"]), ("stop", "budget"))
                self.assertEqual([r[2] for r in self.runs()], ["0.9", "0.2"])
                svc.engine.close()

    def test_an_engine_that_does_not_name_it_is_not_sent_it(self):
        for limit in ({}, self.UNLIMITED):
            with self.subTest(limit=limit):
                svc = self.service(4, 64, thought=560, knows=1)
                self.assertEqual(self.ask(svc, sampling={**self.HOT, **limit})[1], "Thought 560." * 8)
                self.assertFalse([r for r in self.runs() if "e" in r[0]])
                self.assertEqual(self.runs()[0][0] == "-", bool(limit))
                svc.engine.close()

    def test_other_requests_lines_stay_as_they_were(self):
        for sampling in ({}, {"temperature": 0.7}, self.UNLIMITED, {"thinking_temperature": 0.7, "temperature": 0.7},
                         {"thinking_temperature": 0}):
            sent = []
            for knows in (1, 2):
                svc = self.service(4, 64, thought=560, knows=knows)
                self.ask(svc, sampling=sampling)
                sent.append(self.runs())
                svc.engine.close()
            with self.subTest(sampling=sampling):
                self.assertEqual(sent[0], sent[1])
                self.assertEqual(len(sent[1]), 1)

    def test_two_settings_at_once(self):
        svc = self.service(4, 64, thought=560, knows=2)
        want = (THOUGHT * 20)[:560]
        for _ in range(4):
            out = {}
            asked = {q: {} if i % 2 else {**self.HOT, "temperature": round(0.1 + i / 10, 1)} for i, q in enumerate(self.TEXT)}
            threads = [threading.Thread(target=lambda q=q, s=s: out.update({q: self.ask(svc, q, sampling=s)[:2]})) for q, s in asked.items()]
            for t in threads:
                t.start()
            for t in threads:
                t.join(60)
            self.assertEqual({q: (a.rstrip("\n"), b) for q, (a, b) in out.items()}, {q: (want, "Thought 560." * 8) for q in self.TEXT})
        # a run at the thinking's temperature is one that ends with the thinking, and no other is
        for spec, _, heat, _ in self.runs():
            self.assertEqual("e:" in spec, heat == "0.9", (spec, heat))

    def test_a_run_moved_inside_the_close(self):
        for part in (561, 564, 568, 569):
            with self.subTest(part=part):
                svc = self.service(4, 64, thought=560, part=part, knows=2)
                thought, answer, done = self.ask(svc, sampling=self.HOT)
                self.assertEqual((len(thought.rstrip("\n")), answer, done["finish"]), (560, "Thought 560." * 8, "stop"))
                svc.engine.close()

    def test_muse(self):
        for limit in ({}, self.UNLIMITED):
            svc = self.service(4, 16, thought=400, muse=True, knows=2)
            thought, answer, done = self.ask(svc, sampling={**self.HOT, **limit})
            self.assertEqual((thought, answer, done["finish"]), ((THOUGHT * 20)[:400], "its own answer", "stop"))
            self.assertEqual([r[2] for r in self.runs()], ["0.9", "0.2"])
            svc.engine.close()


class TheModelOpensItsThinking(unittest.TestCase):
    """Muse Glimmer: the prompt ends before the reply's first message, whose header says it is thinking."""

    class Plain:
        source = ""

        def render(self, messages, **kwargs):
            return "prompt"

    class Windows:
        """Decodes windows of 16 and keeps the limit; `caps_thinking` False: as an engine that does not know it."""
        max_context, caps_thinking, window, QUOTE, quoted = 4096, True, 16, "\x01", EOM

        def __init__(self, tok, script):
            self.tok, self.script, self.passes = tok, script, []

        def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None):
            cap = (sampling or {}).get("_think_cap") or ThinkCap()
            # QUOTE stands for the end token's name typed as ordinary text
            texts = self.script(self.tok.decode(ids)).split(self.QUOTE)
            out = self.tok.encode(texts[0], parse_special=True)
            for text in texts[1:]:
                out += self.tok.encode(self.quoted, parse_special=False) + self.tok.encode(text, parse_special=True)
            out, kept = out[:max_new], []
            self.passes.append((list(ids), kept))
            for at in range(0, len(out), self.window):
                for t in out[at:at + self.window]:
                    kept.append(t)
                    cap.note(t)
                    yield t
                    if cap.reached:
                        return
                if stop_soon is not None and stop_soon.is_set():
                    return

    def reply(self, thought, budget, caps=True):
        tok = MuseTok()

        def script(text):
            said = text[len("prompt"):]
            if START + ROLE in said:
                return f" to=user{MESSAGE}answer after {len(said.split(EOM)[0])}{EOT}"
            whole = f" to=self{MESSAGE}{thought}{EOM}{START}{ROLE} to=user{MESSAGE}{'the answer ' * 20}{EOT}"
            return whole[len(said):]
        engine = self.Windows(tok, script)
        engine.caps_thinking = caps
        svc = Service(engine, tok, self.Plain(), dialect=MuseGlimmer())
        events = list(svc.run(tok.encode("prompt"), True, None, 2000, {"reasoning_budget_tokens": budget}, threading.Event()))
        text = {kind: "".join(e.text for k, e in events if k == "event" and e.kind == kind) for kind in ("reasoning", "content")}
        return text, engine

    def test_the_limit_counts_from_the_opening(self):
        text, engine = self.reply("plan and plan again " * 20, 50)
        # the opening's last token counts, as it does for the server
        self.assertEqual(text["reasoning"], ("plan and plan again " * 20)[:49])
        self.assertEqual(len(engine.passes), 2)
        self.assertTrue(text["content"].startswith("answer after"))
        self.assertLess(len(self.reply("plan and plan again " * 20, 50)[0]["reasoning"]),
                        len(self.reply("plan and plan again " * 20, 50, caps=False)[0]["reasoning"]))

    def test_a_thought_that_quotes_the_end_token_goes_on_to_the_limit(self):
        # the reply is read by token id: the token's name typed in the thinking ends nothing, for the engine either
        text, engine = self.reply("so " + self.Windows.QUOTE + " ends a message. " * 20, 60)
        self.assertEqual(text["reasoning"], ("so " + EOM + " ends a message. " * 20)[:59])
        self.assertEqual(len(engine.passes), 2)

    def test_an_answer_past_the_limit_is_not_stopped(self):
        text, engine = self.reply("short", 50)
        self.assertEqual(text, {"reasoning": "short", "content": "the answer " * 20})
        self.assertEqual(len(engine.passes), 1)


class Mistral5OpensItsThinking(unittest.TestCase):
    """Mistral 5: the reply begins with [THINK], which no prompt writes. Its limit counts from there, whatever the window."""

    class Tok(ByteTokenizer):
        SPECIALS = [EOS, THINK, THINK_END, "[TOOL_CALLS]", "[ARGS]"]

    def reply(self, whole, budget, window=16, caps=True):
        tok = self.Tok()

        def script(text):
            said = text[len("prompt"):]
            if THINK_END in said and not whole.startswith(said):        # the server closed it at the limit
                return f"answer after {len(said.split(THINK_END)[0]) - len(THINK)}{EOS}"
            return whole[len(said):]
        engine = TheModelOpensItsThinking.Windows(tok, script)
        engine.caps_thinking, engine.window, engine.quoted = caps, window, THINK_END
        svc = Service(engine, tok, TheModelOpensItsThinking.Plain(), dialect=Mistral5())
        events = list(svc.run(tok.encode("prompt"), True, None, 2000, {"reasoning_budget_tokens": budget}, threading.Event()))
        text = {kind: "".join(e.text for k, e in events if k == "event" and e.kind == kind) for kind in ("reasoning", "content")}
        return text, engine

    def test_the_cut_is_the_limit_at_every_window(self):
        thought = "plan and plan again " * 20
        for window in (1, 7, 16, 64):
            with self.subTest(window=window):
                text, engine = self.reply(THINK + thought + THINK_END + "never" + EOS, 50, window)
                self.assertEqual(text["reasoning"], thought[:49])       # [THINK] counts, as it does for the server
                self.assertEqual(len(engine.passes[0][1]), 50, "the engine holds nothing past the limit")
                self.assertEqual(text["content"], "answer after 49")
        # an engine that does not know the limit is stopped from the server, some tokens late
        self.assertGreater(len(self.reply(THINK + thought + THINK_END + "never" + EOS, 50, caps=False)[0]["reasoning"]), 49)

    def test_a_thought_that_quotes_the_close_goes_on_to_the_limit(self):
        quote, thought = TheModelOpensItsThinking.Windows.QUOTE, " closes a thought. " * 20
        for window in (1, 7, 16, 64):
            with self.subTest(window=window):
                text, engine = self.reply(THINK + "so " + quote + thought + THINK_END + "never" + EOS, 60, window)
                self.assertEqual(text["reasoning"], ("so " + THINK_END + thought)[:59])
                self.assertEqual(len(engine.passes[0][1]), 60, "the engine counts past the quoted close too")

    def test_thinking_that_fits_and_an_answer_without_any_are_not_stopped(self):
        for whole, reasoning in ((THINK + "short" + THINK_END, "short"), ("", "")):
            with self.subTest(reasoning=reasoning):
                text, engine = self.reply(whole + "the answer " * 20 + EOS, 50)
                self.assertEqual(text, {"reasoning": reasoning, "content": "the answer " * 20})
                self.assertEqual(len(engine.passes), 1)


class EveryModelsLimitReachesTheEngine(unittest.TestCase):
    def test_a_model_that_opens_its_thinking_itself_says_how(self):
        """Its parser does not start inside the thinking. Without `thinking_open` no pass would carry the limit, and the
        server would stop the engine late (Service._pass_think_cap)."""
        for module in pkgutil.iter_modules(models.__path__):
            for name, dialect in inspect.getmembers(importlib.import_module(f"serve.models.{module.name}"), inspect.isclass):
                if not issubclass(dialect, models.Dialect) or dialect is models.Dialect:
                    continue
                with self.subTest(dialect=name):
                    self.assertTrue(dialect().parser(True, None).state == "reasoning" or dialect.thinking_open or dialect.thinks_in_blocks)


if __name__ == "__main__":
    unittest.main()
