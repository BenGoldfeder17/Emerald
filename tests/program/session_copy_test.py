"""The copy of a conversation's start from one slot to another, in the serving engine of a model that has its own start.

    python session_copy_test.py --engine basalt.exe [--model PACK | BASALT_QWEN4_PACK] [--kv int8 nvfp4] [--spec 16]

session_copy_parity starts a model through its adapter, which Qwen4 refuses. For Mistral 5 give --model, --ids
data/bench/mistral5/prefill.ids and --kv fp8 --spec 0. `--diag-batch-check` checks the same there: every
other slot takes the first slot's cells and running state, as they are and after the first slot went on, and the saved state,
the picks, the logits and the log probabilities of the tokens that follow must be the same bits.

Not covered: the drafter's cells. They are copied too (--spec 16), but the tokens that follow are decoded one at a time without
drafts; a fault there would make replies slower, not different. Neither is copy_idle_end, the int8 path that takes over the end
of an idle slot.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--engine", required=True)
    parser.add_argument("--model", default=os.environ.get("BASALT_QWEN4_PACK", ""))
    parser.add_argument("--ids", type=Path, default=ROOT / "data" / "bench" / "prefill.ids")
    parser.add_argument("--tokens", type=int, default=8193)
    parser.add_argument("--kv", nargs="+", default=["int8", "nvfp4"])
    parser.add_argument("--spec", nargs="+", default=["16"])
    args = parser.parse_args()
    if not Path(args.model).is_file():
        print("SKIP: no Qwen4 pack (--model or BASALT_QWEN4_PACK)")
        return 77
    failed = 0
    with tempfile.TemporaryDirectory(prefix="basalt-session-copy-") as temp:
        prompt = Path(temp) / "prompt.ids"
        prompt.write_text(",".join(args.ids.read_text(encoding="utf-8").replace(",", " ").split()[:args.tokens]))
        for kv in args.kv:
            for spec in args.spec:
                run = subprocess.run(
                    [args.engine, "--model", args.model, "--gpu", "0", "--diag-batch-check", "--max-running", "3",
                     "--max-context", str(args.tokens + 1024), "--kv", kv, "--spec", spec, "--tokens-file", str(prompt),
                     "--max-new", "24"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=400)
                copied = re.search(r"^session copy check: [1-9]\d* copies, .*: PASSED$", run.stdout, re.M)
                good = run.returncode == 0 and copied
                failed += not good
                print(f"{'PASS' if good else 'FAIL'} kv={kv} spec={spec}: "
                      f"{copied[0] if good else f'exit code {run.returncode}'}", flush=True)
                if not good:
                    log = [x for x in run.stderr.splitlines() if not x.startswith("basalt load:")]
                    print(run.stdout[-3000:], "\n".join(log)[-3000:], sep="\n", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
