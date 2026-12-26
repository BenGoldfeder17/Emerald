"""Tests for tools/accuracy_gate.py: the pass rule, the table over stored rows, and a run against a scripted engine."""
import contextlib
import io
import json
import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accuracy_gate as gate  # noqa: E402


class VerdictTest(unittest.TestCase):
    def test_one_percent_and_two_paired_errors(self):
        for diff, se, want in ((0.0005, 0.0001, "pass"),      # within 1% of 0.05
                               (0.0011, 0.0006, "unclear"),   # over 1%, within two errors: a loss, or chance
                               (0.0011, 0.0005, "WORSE"),     # over both
                               (-0.0011, 0.0005, "better"),
                               (-0.0011, 0.0006, "pass"),
                               (0.0004, math.nan, "pass"),    # one chunk: only the 1% counts
                               (0.0006, math.nan, "WORSE"),
                               (math.nan, 0.0005, "FAILED")):
            self.assertEqual(gate.verdict(0.05, diff, se), want, (diff, se))

    def test_a_part_without_its_own_reference_may_not_move_either_way(self):
        self.assertEqual(gate.verdict(3.0, -0.2, 0.05, only_change=True), "CHANGED")
        self.assertEqual(gate.verdict(3.0, 0.2, 0.05, only_change=True), "CHANGED")
        self.assertEqual(gate.verdict(3.0, -0.02, 0.0, only_change=True), "pass")
        self.assertEqual(gate.verdict(3.0, -0.2, 0.15, only_change=True), "unclear")

    def test_the_figures_of_mistral5_without_rows_to_pair(self):
        for diff, want in ((0.00004, "pass"), (0.0005, "unclear"), (0.0009, "WORSE"), (math.nan, "FAILED")):
            self.assertEqual(gate.verdict(0.0054, diff, 0.0004), want, diff)


class GateTest(unittest.TestCase):
    ENGINE = """import sys
args = sys.argv[1:]
if args == ["--version"]:
    print("v9.9.9 (0123456789)"); sys.exit(0)
shift = SHIFT
print("READY", flush=True)
out = args[args.index("--ppl-out") + 1]
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    w = line.split()
    with open(out, "a") as f:
        if w[2].startswith("ppl="):
            for pos in (2, 3):
                f.write("\\t".join(map(str, [w[2][4:], pos, 7, 1.0, 1.0, 0.05 + shift, 1, 7, 7, 0.0])) + "\\n")
        else:
            ids = w[-1].split(",")
            f.writelines(f"{i} {t} {-0.5 - shift} 0.0 10:{-0.6 - shift} 11:-1.3\\n" for i, t in enumerate(ids[1:]))
    print("DONE 0 0 0 0 0 0 0 0 0 0", flush=True)
"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.dir = Path(self.tmp.name)
        # A llama.cpp base of two chunks with four tokens each; the scripted engine does not read its rows.
        (d / "text.kld").write_bytes(b"_logits_" + struct.pack("<Iii8i", 4, 16, 2, *range(8)))
        n, rows = 7, (0, 1, 2, 4, 5)
        off = np.cumsum([0] + [2 if i in rows else 0 for i in range(n)]).astype(np.int64)
        save_file({"tokens": np.array([2, 10, 11, 12, 2, 10, 13], np.int32), "roles": np.array([0, 1, 1, 1, 0, 1, 1], np.uint8),
                   "conv_off": np.array([0, 4, 7], np.int64), "row_off": off,
                   "topk_ids": np.array([10, 11] * len(rows), np.int32),
                   "topk_lp": np.log(np.array([0.6, 0.3] * len(rows), np.float32)),
                   "leftover": np.array([0.1 if i in rows else 0.0 for i in range(n)], np.float32)}, str(d / "chat.safetensors"))
        (d / "model.basalt").write_bytes(b"pack")
        text = dict(kind="text", pack="model.basalt", architecture="other", base="text.kld", options=["--gpu", "0"])
        self.settings = dict(store="runs", compare_with="old", parts={
            "text": dict(text, group="gpu"),
            "chat": dict(kind="chat", pack="model.basalt", ref="chat.safetensors", smoke=True, group="solo", options=["--spec", "0"]),
            "variant": dict(text, only_change=True, group="gpu")})
        self.write_settings()

    def tearDown(self):
        self.tmp.cleanup()

    def write_settings(self):
        (self.dir / "gate.json").write_text(json.dumps(self.settings))

    def tree(self, name, shift):
        """A tree whose engine is a script; `shift` moves its log-probabilities."""
        b = self.dir / name / "bin"
        b.mkdir(parents=True)
        (b / "engine.py").write_text(self.ENGINE.replace("SHIFT", str(shift)))
        if os.name == "nt":
            engine = b / "basalt.cmd"
            engine.write_text(f'@"{sys.executable}" "{b / "engine.py"}" %*\n')
        else:
            engine = b / "basalt"
            engine.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{b / "engine.py"}" "$@"\n')
            engine.chmod(0o755)
        return engine

    def gate(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = gate.main(["--settings", str(self.dir / "gate.json"), *map(str, args)])
        return rc, out.getvalue()

    def test_a_first_run_then_a_same_then_a_worse_engine(self):
        old, same, worse = self.tree("old", 0.0), self.tree("same", 0.0), self.tree("worse", 0.01)
        rc, out = self.gate("--label", "old", "--engine", old, "--first")
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.count("  first"), 3, out)
        self.assertNotIn("all parts pass", out)                             # nothing was compared
        self.assertFalse(list(self.dir.glob("runs/old/chat/rows.txt")))     # the same rows are in conv_*.txt
        rc, out = self.gate("--label", "new", "--engine", same)
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.count("  pass"), 3, out)
        self.assertIn("v9.9.9 (0123456789)", out)
        self.assertEqual((self.dir / "runs" / "new" / "table.txt").read_text(encoding="utf-8").strip(), out[out.index("Accuracy of"):].strip())
        rc, out = self.gate("--label", "bad", "--engine", worse)
        self.assertEqual(rc, 1, out)
        self.assertEqual((out.count("  WORSE"), out.count("  CHANGED")), (2, 1), out)

    def test_nothing_to_compare_with_is_not_a_pass(self):
        """A mistyped label, a deleted run, the run itself as its own reference, and a reference that failed."""
        engine = self.tree("old", 0.0)
        for label in ("old", "new"):
            self.assertEqual(self.gate("--label", label, "--engine", engine, "--no-table")[0], 0)
        self.assertEqual(self.gate("--label", "new", "--table")[0], 0)
        for against in ("odl", "new"):
            rc, out = self.gate("--label", "new", "--table", "--against", against)
            self.assertEqual((rc, out.count("  no reference")), (1, 3), out)
            self.assertNotIn("all parts pass", out)
        failed = self.dir / "runs" / "old" / "text" / "result.json"
        failed.write_text(json.dumps(dict(part="text", error="exit code 3: out of memory")))
        for more in ((), ("--first",)):                                     # a failed run is no first run
            rc, out = self.gate("--label", "new", "--table", *more)
            self.assertEqual((rc, out.count("  no reference"), out.count("  pass")), (1, 1, 2), out)
            self.assertIn("exit code 3: out of memory", out)

    def test_small_losses_do_not_add_up_unseen(self):
        """Each version loses 0.8% against the one before: each step passes, the sum against the start does not."""
        self.settings["start"] = "v0"
        self.settings["parts"] = {"text": self.settings["parts"]["text"]}
        self.write_settings()
        for i in range(3):
            self.assertEqual(self.gate("--label", f"v{i}", "--engine", self.tree(f"v{i}", 0.0004 * i), "--no-table")[0], 0)
        rc, out = self.gate("--label", "v1", "--table", "--against", "v0")
        self.assertEqual((rc, out.count("since v0")), (0, 0), out)           # the same run: one column says it
        rc, out = self.gate("--label", "v2", "--table", "--against", "v1")
        self.assertEqual(rc, 1, out)
        self.assertIn("since v0", out)
        self.assertRegex(out, r"text .*\+0\.00040 \+- 0\.00000  pass +\+0\.00080 \+- 0\.00000  WORSE")
        self.settings["start"] = "gone"
        self.write_settings()
        rc, out = self.gate("--label", "v2", "--table", "--against", "v1")
        self.assertEqual((rc, out.count("  no reference")), (1, 1), out)

    def test_groups_can_run_apart_and_a_missing_part_is_not_a_pass(self):
        engine = self.tree("old", 0.0)
        rc, out = self.gate("--label", "old", "--engine", engine, "--group", "gpu", "--no-table")
        self.assertEqual(rc, 0, out)
        rc, out = self.gate("--label", "old", "--table", "--first")
        self.assertEqual(rc, 1)
        self.assertIn("not run", out)
        self.assertEqual(self.gate("--label", "old", "--engine", engine, "--group", "solo", "--first")[0], 0)

    def test_a_label_belongs_to_one_engine(self):
        self.assertEqual(self.gate("--label", "old", "--engine", self.tree("old", 0.0), "--parts", "text", "--no-table")[0], 0)
        other = self.tree("other", 0.01)
        rc, out = self.gate("--label", "old", "--engine", other, "--parts", "chat", "--no-table")
        self.assertEqual(rc, 2)
        self.assertIn("belongs to another engine", out)
        self.assertEqual(self.gate("--label", "old", "--engine", other, "--replace", "--parts", "chat", "--no-table")[0], 0)
        self.assertFalse((self.dir / "runs" / "old" / "text").exists())

    def test_an_engine_that_fails_is_a_failed_part(self):
        engine = self.tree("old", 0.0)
        self.settings["parts"]["text"]["base"] = "missing.kld"
        self.write_settings()
        rc, out = self.gate("--label", "old", "--engine", engine)
        self.assertEqual(rc, 1)
        self.assertIn("FAILED", out)

    def test_rows_of_another_reference_or_other_chunks_are_not_compared(self):
        engine = self.tree("old", 0.0)
        for label in ("old", "new"):
            self.assertEqual(self.gate("--label", label, "--engine", engine, "--parts", "text", "--no-table")[0], 0)
        rows = self.dir / "runs" / "old" / "text" / "rows.tsv"
        whole = rows.read_text()
        for text, reason in ((whole.replace("\t1.0\t1.0\t", "\t1.0\t1.5\t"), "another reference"),
                             ("\n".join(whole.splitlines()[:2]) + "\n", "other rows")):
            rows.write_text(text)
            rc, out = self.gate("--label", "new", "--table", "--parts", "text")
            self.assertEqual(rc, 1, out)
            self.assertIn(reason, out)

    def test_runs_with_other_options_or_another_reference_are_not_compared(self):
        engine = self.tree("old", 0.0)
        self.assertEqual(self.gate("--label", "old", "--engine", engine, "--no-table")[0], 0)
        self.settings["parts"]["chat"]["options"] = ["--spec", "0", "--kv", "int8"]
        self.settings["parts"]["text"]["options"] = ["--gpu", "0", "--chunks", "2"]
        self.write_settings()
        rc, out = self.gate("--label", "new", "--engine", engine)
        self.assertEqual((rc, out.count("  FAILED"), out.count("  pass")), (1, 2, 1), out)
        self.assertRegex(out, r"note: chat: .*other options.*--kv int8")
        self.assertRegex(out, r"note: text: .*other options.*--chunks 2")
        # Without rows only the figures are left to compare: the options and the reference's name still have to fit.
        old = self.dir / "runs" / "old" / "variant"
        (old / "rows.tsv").unlink()
        self.assertEqual(self.gate("--label", "new", "--table", "--parts", "variant")[0], 0)
        whole = (old / "result.json").read_text()
        for text, reason in ((whole.replace("text.kld", "other.kld"), "other.kld"),
                             (json.dumps({k: v for k, v in json.loads(whole).items() if k != "command"}), "does not say")):
            (old / "result.json").write_text(text)
            rc, out = self.gate("--label", "new", "--table", "--parts", "variant")
            self.assertEqual((rc, out.count("  FAILED")), (1, 1), out)
            self.assertIn(reason, out)

    def test_the_same_options_from_another_place_are_the_same(self):
        def result(script, model, ref, out, engine):
            return dict(command=[script, "--pack", model, "--ref", ref, "--out", out, "--engine", engine, "--smoke", "--", "--kv", "int8"])
        self.assertEqual(gate.setup(result("C:\\a\\basalt_score.py", "C:\\p\\m", "C:\\r\\ref.st", "C:\\o", "C:\\e.exe")),
                         gate.setup(result("/b/basalt_score.py", "/q/m", "/s/ref.st", "/n", "/e")))

    def test_stored_rows_can_be_taken_over_and_a_bare_figure_compared(self):
        engine = self.tree("new", 0.0)
        self.assertEqual(self.gate("--label", "new", "--engine", engine, "--parts", "text", "--no-table")[0], 0)
        old = self.dir / "runs" / "old" / "text"
        old.mkdir(parents=True)
        (old / "rows.tsv").write_text((self.dir / "runs" / "new" / "text" / "rows.tsv").read_text())
        self.assertEqual(self.gate("--label", "old", "--rescore", "--parts", "text", "--no-table")[0], 0)
        self.assertAlmostEqual(json.loads((old / "result.json").read_text())["kld"], 0.05)
        (old / "rows.tsv").unlink()                                          # only the figure is left
        rc, out = self.gate("--label", "new", "--table", "--parts", "text")
        self.assertEqual(rc, 0, out)
        self.assertIn("mean only", out)


if __name__ == "__main__":
    unittest.main()
