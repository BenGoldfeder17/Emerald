#!/usr/bin/env python3
"""One accuracy check for every new version: scores each model against its stored reference, keeps the rows, and
compares them row by row with an earlier version's.

  python tools/accuracy_gate.py --settings gate.json --label 1.3.1 --tree DIR     # run, then the table
      [--group gpu | --parts a,b]    only these parts (a part's group says what else may run beside it)
      [--against LABEL]              compare with this run instead of the settings' "compare_with"
      [--first]                      accept parts that have no earlier run at all
      [--replace]                    throw away what the label holds from another engine
  python tools/accuracy_gate.py --settings gate.json --label 1.3.1 --table        # only the table, from the kept rows
  python tools/accuracy_gate.py --settings gate.json --label old --rescore        # figures for rows copied into the store

A part passes when its mean KLD is no more than 1% above the earlier run's. Above that and above two paired standard errors
(whole text chunks or conversations are the sample) it is WORSE: stop the release and look for the cause. Above 1% but
within two errors it is "unclear", which does not pass either: a loss of 2 to 5% can hide there, so a person has to look.
Where the earlier run left only its figure and no rows, that figure's own error is used. A part marked "only_change" has no
reference of its own (a changed model scored on the original's text): its KLD says nothing by itself, so a move in either
direction counts (CHANGED). Each part is also held against the run "start", so that small losses do not add up unseen from
version to version; move "start" only when a loss is accepted. A part that was added later names its own "start".
A part without an earlier figure to compare with has "no reference" and does not pass: look at the label given to --against.
For the very first run of a part there is --first.
Exit code: 0 all pass, 1 a part is worse, changed, unclear, failed, missing or without a reference, 2 wrong use.

The settings (paths are relative to their file):
  {"store": "runs", "compare_with": "1.3.1", "start": "1.3.0", "library_path": ["C:/cuda/bin"],
   "parts": {
     "code":  {"kind": "text", "pack": "M.basalt", "architecture": "qwen4exp", "base": "code.kld", "options": ["--kv", "int8"]},
     "chat":  {"kind": "chat", "pack": "M.basalt", "ref": "ref.safetensors", "smoke": true, "group": "gpu", "options": []}}}
"text" runs ppl_gate.py on a llama.cpp KL-divergence base, "chat" the quality suite's basalt_score.py and score.py; the
options go to that tool and through it to the engine. A part's rows, log and result.json lie in STORE/LABEL/PART. Keep the
options of a part as they are: another option gives another figure, and two runs with different options or references are
not compared (FAILED). After a change score the earlier version again. Rows copied in for --rescore count as made with the
settings' options, unless their result.json holds the command that made them."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "quality_suite")]
import ppl_gate  # noqa: E402

SHARE, ERRORS = 0.01, 2.0
PASSING = ("pass", "better", "first")


class GateError(Exception):
    """A part that gives no figure or no fair comparison; the text goes into the table."""


def verdict(earlier: float, diff: float, se: float, only_change: bool = False) -> str:
    """`diff` = the new mean KLD minus the earlier one, `se` its paired standard error (nan: unknown).
    Without rows to pair `se` is the error of the earlier figure alone."""
    if not (math.isfinite(earlier) and math.isfinite(diff)):
        return "FAILED"
    if abs(diff) <= SHARE * earlier:
        return "pass"
    chance = math.isfinite(se) and abs(diff) <= ERRORS * se
    if diff < 0 and not only_change:
        return "pass" if chance else "better"
    if chance:
        return "unclear"
    return "CHANGED" if only_change else "WORSE"


def chat_rows(part: dict, folder: Path):
    """The scorer's rows of a chat part and the mask of the assistant's own words."""
    import common
    import score
    files = [str(p) for p in sorted(folder.glob("conv_*.txt"))]
    if not files:
        raise GateError("no rows")
    sel = common.smoke_convs(score.load_file(part["ref"])["conv_off"]) if part.get("smoke") else None
    try:
        d = score.load_basalt(part["ref"], files, sel=sel)
    except ValueError as e:
        raise GateError(str(e)) from None
    return d, score.per_row(d), d["role"] == 1


def text_rows(folder: Path) -> dict[tuple[str, str], list[str]]:
    rows = ppl_gate.load_rows(str(folder / "rows.tsv")) if (folder / "rows.tsv").is_file() else {}
    if not rows:
        raise GateError("no rows")
    return rows


def measure(part: dict, folder: Path) -> dict:
    """The figures of the rows in `folder`."""
    if part["kind"] == "text":
        rows = text_rows(folder).values()
        chunks: dict[str, list[float]] = {}
        for f in rows:
            chunks.setdefault(f[0], []).append(float(f[5]))
        kld, se = ppl_gate.chunk_mean(chunks)
        n = len(rows)
        top1 = 100 * sum(int(f[6]) for f in rows) / n
        ratio = ppl_gate._safe_exp(sum(float(f[3]) - float(f[4]) for f in rows) / n)
    else:
        import score
        d, pr, mask = chat_rows(part, folder)
        out, info = score.summarize(d, pr, mask, 2000)
        (kld, se), top1, ratio, n = out["KLD"], 100 * out["top1"][0], out["ppl_ratio"][0], info["n_rows"]
    got = dict(rows=n, kld=float(kld), kld_se=float(se), top1=float(top1), ppl_ratio=float(ratio))
    if not all(math.isfinite(got[k]) for k in ("kld", "top1", "ppl_ratio")):
        raise GateError("rows with numbers that are not finite")
    return got


def paired(part: dict, new: Path, old: Path) -> tuple[float, float]:
    """Mean KLD of `new` minus `old` over the same rows, and its paired standard error."""
    if part["kind"] == "text":
        a, b = text_rows(new), text_rows(old)
        if a.keys() != b.keys():
            raise GateError("the earlier run has other rows")
        if any(a[k][4] != b[k][4] for k in a):       # the reference's own log-probability of the row's target
            raise GateError("the earlier run used another reference")
        return ppl_gate.paired_kld(str(new / "rows.tsv"), str(old / "rows.tsv"))
    import score
    (da, pa, mask), (db, pb, _) = chat_rows(part, new), chat_rows(part, old)
    if len(da["rows"]) != len(db["rows"]) or (da["rows"] != db["rows"]).any():
        raise GateError("the earlier run has other rows")
    p = score.paired(da, pa, db, pb, mask, 2000)["KLD"]
    return float(p["diff"]), float(p["diff_paired_se"])


def has_rows(folder: Path) -> bool:
    return (folder / "rows.tsv").is_file() or any(folder.glob("conv_*.txt"))


def read_result(folder: Path) -> dict | None:
    try:
        return json.loads((folder / "result.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def write_result(folder: Path, result: dict) -> None:
    (folder / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


def engine_identity(engine: Path) -> dict:
    with open(engine, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    version = subprocess.run([str(engine), "--version"], capture_output=True, text=True, timeout=60).stdout.strip()
    return dict(engine=str(engine), engine_sha256=digest, engine_version=version)


def command(part: dict, engine: Path, folder: Path) -> list[str]:
    if part["kind"] == "text":
        return [sys.executable, str(HERE / "ppl_gate.py"), "--model", part["pack"], "--architecture", part["architecture"],
                "--base", part["base"], "--out", str(folder), "--engine-bin", str(engine), *part.get("options", [])]
    return [sys.executable, str(HERE / "quality_suite" / "basalt_score.py"), "--pack", part["pack"], "--ref", part["ref"],
            "--out", str(folder), "--engine", str(engine), *(["--smoke"] if part.get("smoke") else []),
            "--", *part.get("options", [])]


def run_part(name: str, part: dict, folder: Path, identity: dict, library_path: list[str]) -> bool:
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    cmd = command(part, Path(identity["engine"]), folder)
    env = dict(os.environ, PATH=os.pathsep.join([*library_path, os.environ.get("PATH", "")]))
    print(f"{name}: running", flush=True)
    t0 = time.time()
    with open(folder / "run.log", "w", encoding="utf-8") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    result = dict(part=name, **identity, command=cmd[1:], pack_bytes=os.path.getsize(part["pack"]) if os.path.isfile(part["pack"]) else None,
                  finished=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.time() - t0))
    try:
        if rc:
            tail = (folder / "run.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
            raise GateError(f"exit code {rc}: {' '.join(tail)}")
        result.update(measure(part, folder))
    except GateError as e:
        result["error"] = str(e)
    (folder / "rows.txt").unlink(missing_ok=True)      # basalt_score.py's whole file: the same rows are in conv_*.txt
    write_result(folder, result)
    print(f"{name}: {result.get('error') or 'KLD %.5f' % result['kld']} ({result['seconds']} s)", flush=True)
    return "error" not in result


def setup(result: dict) -> list[str]:
    """The options and the reference's name from a stored command: what two runs must share to be compared."""
    got, words = [], iter((result.get("command") or [])[1:])
    for word in words:
        if word in ("--model", "--pack", "--out", "--engine-bin", "--engine"):
            next(words, None)                          # where things lay, not how they were scored
        elif word in ("--base", "--ref"):
            got += [word, next(words, "").replace("\\", "/").rsplit("/", 1)[-1]]
        elif word != "--":
            got.append(word)
    return got


def same_setup(new: dict, old: dict, against: str) -> None:
    here, there = setup(new), setup(old)
    if not there:
        raise GateError(f"the run {against} does not say which options it was made with")
    if here != there:
        raise GateError(f"made with other options or another reference than {against}: {' '.join(here)} | {against}: {' '.join(there)}")


def compare(name: str, part: dict, new: dict, store: Path, label: str, against: str, first: bool) -> tuple[str, str, str, str]:
    """A scored part against the run `against`: the earlier KLD, the difference, the result, and a note (or "")."""
    old = read_result(store / against / name) if against != label else None
    if old is None:
        if first:
            return "", "", "first", ""
        return "", "", "no reference", "a run cannot be its own reference" if against == label else f"there is no earlier run {against}"
    if "error" in old:
        return "", "", "no reference", f"the run {against} failed itself: {old['error']}"
    earlier, change = f"{old['kld']:.5f}", bool(part.get("only_change"))
    try:
        same_setup(new, old, against)
        if has_rows(store / against / name):
            diff, se = paired(part, store / label / name, store / against / name)
            return earlier, f"{diff:+.5f} +- {se:.5f}", verdict(old["kld"], diff, se, change), ""
        diff = new["kld"] - old["kld"]
        return earlier, f"{diff:+.5f} (mean only)", verdict(old["kld"], diff, old.get("kld_se", math.nan), change), ""
    except GateError as e:
        return earlier, "", "FAILED", str(e)


def table(parts: dict, store: Path, label: str, against: str, first: bool = False, start: str | None = None) -> tuple[str, bool]:
    lines, notes, ok, engines = [], [], True, {}
    for name, part in parts.items():
        new = read_result(store / label / name)
        cells = [name, "", "", "", "", "", "", "", "", ""]
        if new is None:
            cells[7] = "not run"
        elif "error" in new:
            cells[7] = "FAILED"
            notes.append(f"{name}: {new['error']}")
        else:
            cells[1:5] = [f"{new['rows']:,}", f"{new['kld']:.5f}", f"{new['top1']:.2f}%", f"{new['ppl_ratio']:.4f}"]
            engines.setdefault((new.get("engine_version"), new.get("engine_sha256")), []).append(name)
            cells[5], cells[6], cells[7], note = compare(name, part, new, store, label, against, first)
            if note:
                notes.append(f"{name}: {note}")
            old = read_result(store / against / name) or {}
            if new.get("pack_bytes") and old.get("pack_bytes") not in (None, new["pack_bytes"]):
                notes.append(f"{name}: the model file is another one than in {against}")
            begin = part.get("start", start)
            if begin not in (None, against, label):
                _, cells[8], cells[9], note = compare(name, part, new, store, label, begin, first)
                if note:
                    notes.append(f"{name}: {note}")
        ok &= cells[7] in PASSING and cells[9] in ("", *PASSING)
        lines.append(cells)
    if len(engines) > 1:
        ok = False
        notes.append("the parts were run with different engines: " + "; ".join(f"{v} {s and s[:8]}: {', '.join(n)}" for (v, s), n in engines.items()))
    head = ["part", "rows", "mean KLD", "top-1", "PPL ratio", against, "difference", "result", f"since {start or 'its start'}", "result"]
    if not any(line[9] for line in lines):
        head, lines = head[:8], [line[:8] for line in lines]
    width = [max(len(r[i]) for r in [head, *lines]) for i in range(len(head))]
    fmt = lambda r: "  ".join(c.ljust(w) if i in (0, 7, 9) else c.rjust(w) for i, (c, w) in enumerate(zip(r, width))).rstrip()
    version, digest = next(iter(engines), ("", ""))
    out = [f"Accuracy of {label} ({version or 'unknown engine'}{f', sha256 {digest[:12]}' if digest else ''}) against {against}", "", fmt(head), fmt(["-" * w for w in width]), *map(fmt, lines)]
    if any(p.get("only_change") for p in parts.values()):
        out += ["", "No reference of its own, only a change counts: " + ", ".join(n for n, p in parts.items() if p.get("only_change"))]
    if notes:
        out += ["", *("note: " + n for n in notes)]
    new_parts = [line[0] for line in lines if "first" in line[7:]]
    out += ["", "NOT PASSED" if not ok else "no other part fails; first runs, compared with nothing: " + ", ".join(new_parts) if new_parts else "all parts pass"]
    return "\n".join(out), ok


def load_settings(path: Path) -> dict:
    s = json.loads(path.read_text(encoding="utf-8"))
    base = path.resolve().parent
    s["store"] = base / s["store"]
    for part in s["parts"].values():
        for key in ("pack", "base", "ref"):
            if key in part:
                part[key] = str(base / part[key])
    return s


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--settings", type=Path, required=True)
    ap.add_argument("--label", required=True, help="the name of this run, e.g. the version")
    ap.add_argument("--tree", type=Path, help="the version to score: a checkout or an unpacked archive with its bin/")
    ap.add_argument("--engine", type=Path, help="the engine itself, instead of --tree")
    ap.add_argument("--parts", help="only these parts, separated by commas")
    ap.add_argument("--group", help="only the parts of this group")
    ap.add_argument("--against", help='the run to compare with (default: "compare_with" in the settings)')
    ap.add_argument("--first", action="store_true", help="accept parts that have no earlier run to compare with")
    ap.add_argument("--replace", action="store_true", help="throw away what this label holds from another engine")
    ap.add_argument("--no-table", action="store_true", help="only run and store")
    ap.add_argument("--table", action="store_true", help="run nothing, only write the table")
    ap.add_argument("--rescore", action="store_true", help="run no engine: work out the figures of the rows in the store")
    a = ap.parse_args(argv)
    s = load_settings(a.settings)
    parts = {n: p for n, p in s["parts"].items()
             if (not a.parts or n in a.parts.split(",")) and (not a.group or p.get("group") == a.group)}
    if not parts or (a.parts and set(a.parts.split(",")) - s["parts"].keys()):
        ap.error(f"no such part or group; the settings have {', '.join(s['parts'])}")
    folder, ok = s["store"] / a.label, True
    if a.rescore:
        for name, part in parts.items():
            if has_rows(folder / name):
                held = dict(part=name, command=command(part, Path(), folder / name)[1:]) | (read_result(folder / name) or {})
                write_result(folder / name, held | measure(part, folder / name))
    elif not a.table:
        engine = a.engine or (a.tree and ppl_gate.default_engine(a.tree))
        if not engine or not engine.is_file():
            ap.error(f"--tree or --engine is needed to run: {engine or 'none given'}")
        identity = engine_identity(engine.resolve())
        held = {n: r for n in s["parts"] if (r := read_result(folder / n))}
        if any(r.get("engine_sha256") != identity["engine_sha256"] for r in held.values()):
            if not a.replace:
                print(f"the label {a.label} belongs to another engine: take another label, or --replace")
                return 2
            for n in s["parts"]:
                shutil.rmtree(folder / n, ignore_errors=True)
        for name, part in parts.items():
            ok &= run_part(name, part, folder / name, identity, s.get("library_path", []))
    if a.no_table:
        return 0 if ok else 1
    text, ok = table(parts, s["store"], a.label, a.against or s["compare_with"], a.first, s.get("start"))
    if not a.parts and not a.group:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "table.txt").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
