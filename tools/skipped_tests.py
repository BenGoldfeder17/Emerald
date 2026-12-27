#!/usr/bin/env python3
"""Count passed, skipped and failed tests in the logs of ctest and pytest, and name every skipped one with its reason.

    python tools/skipped_tests.py [--list tests/skips-n1x.txt] LOG...

A run that says "all passed" hides the tests that did nothing. Every test that may be skipped stands in the list with the
reason; the exit code is 1 when a log holds a skipped test that does not, a failed one, or no complete result: a run that
was stopped, or that left tests out with -k (pytest says so only without -n).

ctest logs: as `ctest` prints them; when a test is in several, the last one named counts. pytest logs: run with -rs
(pytest.ini sets it), or the skipped tests have no names.

The list, one entry a line:

    ctest  <test>  <reason>
    pytest <file>  <the reason the test prints, or its beginning>
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

LIST = Path(__file__).resolve().parents[1] / "tests" / "skips-n1x.txt"
CTEST = re.compile(r"^\s*\d+/\d+ Test\s+#\d+: (\S+) \.*\s*[^*]*?(Passed|\*\*\*.*?)\s+[\d.]+ sec")
CTEST_END = re.compile(r"^\d+% tests passed(?:, \d+ tests? failed)? out of (\d+)")
PYTEST_SKIP = re.compile(r"^SKIPPED \[(\d+)\] (.+?\.py)(?::\d+)?: (.*)")
PYTEST_END = re.compile(r"^(?:=+ )?\d+ (?:passed|failed|skipped|deselected|error).* in [\d.]+s\b")
PYTEST_STOP = re.compile(r"^!+ (\S*(?:KeyboardInterrupt|Exit|Interrupted)\b.*|stopping after .*)")   # the last line still comes


def read_list(path: Path) -> list[tuple[str, str, str]]:
    entries = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        words = line.split(None, 2)
        if len(words) != 3 or words[0] not in ("ctest", "pytest"):
            raise ValueError(f"{path.name}:{n}: expected `ctest|pytest NAME REASON`: {line!r}")
        entries.append((words[0], words[1], words[2].strip()))
    return entries


class Results:
    def __init__(self):
        self.ctest: dict[str, str] = {}                      # test -> passed, skipped, failed (the last log that has it)
        self.pytest = {"passed": 0, "skipped": 0, "failed": 0}
        self.skips: dict[tuple[str, str], int] = {}          # (file, printed reason) -> tests
        self.faults: list[str] = []                          # logs that say less than they should

    def read(self, name: str, text: str) -> None:
        lines = text.splitlines()
        if not self._read_ctest(name, lines) | self._read_pytest(name, lines):
            self.faults.append(f"{name}: no finished run of ctest or pytest in it")

    def _read_ctest(self, name: str, lines: list[str]) -> bool:
        ran, total = 0, None
        for line in lines:
            if m := CTEST.match(line):
                test, word = m[1], m[2]
                disabled = word.startswith("***Not Run (Disabled)")
                ran += not disabled
                self.ctest[test] = ("passed" if word == "Passed" else
                                    "skipped" if disabled or word.startswith("***Skipped") else "failed")
            elif m := CTEST_END.match(line):
                total = int(m[1])
        if ran and total != ran:
            self.faults.append(f"{name}: the log ends after {ran} of its tests" if total is None else
                               f"{name}: {ran} tests in the log, {total} in its last lines")
        return bool(ran or total)

    def _read_pytest(self, name: str, lines: list[str]) -> bool:
        named, ends = 0, [line for line in lines if PYTEST_END.match(line)]
        for line in lines:
            if m := PYTEST_SKIP.match(line):
                key = (m[2].replace("\\", "/"), m[3].strip())
                self.skips[key] = self.skips.get(key, 0) + int(m[1])
                named += int(m[1])
            elif m := PYTEST_STOP.match(line):
                self.faults.append(f"{name}: pytest was stopped: {m[1].rstrip('! ')}")
        if any(line.startswith("INTERNALERROR>") for line in lines):      # its last line counts the tests that ran before
            self.faults.append(f"{name}: pytest broke off with an internal error")
        for end in ends:
            count = {word: int(n) for n, word in re.findall(r"(\d+) (passed|failed|skipped|deselected|errors?)\b", end)}
            self.pytest["passed"] += count.get("passed", 0)
            self.pytest["failed"] += count.get("failed", 0) + count.get("error", 0) + count.get("errors", 0)
            self.pytest["skipped"] += count.get("skipped", 0)
            named -= count.get("skipped", 0)
            if left_out := count.get("deselected"):
                self.faults.append(f"{name}: {left_out} tests left out (deselected)")
        if ends and named:
            self.faults.append(f"{name}: skipped tests without a name; run pytest with -rs")
        return bool(ends)


def report(results: Results, entries: list[tuple[str, str, str]]) -> tuple[list[str], bool]:
    """The lines to print, and whether everything is as listed."""
    out, listed, unlisted, used = [], [], [], set()
    states = list(results.ctest.values())
    if states:
        out.append(f"ctest:  {states.count('passed')} passed, {states.count('skipped')} skipped, {states.count('failed')} failed")
    if any(results.pytest.values()):
        out.append("pytest: {passed} passed, {skipped} skipped, {failed} failed".format(**results.pytest))
    reasons = {name: reason for suite, name, reason in entries if suite == "ctest"}
    for test in sorted(t for t, state in results.ctest.items() if state == "skipped"):
        if test in reasons:
            listed.append(f"  {test}: {reasons[test]}")
            used.add(("ctest", test, reasons[test]))
        else:
            unlisted.append(f"  {test}")
    for (file, why), n in sorted(results.skips.items()):
        entry = next((e for e in entries if e[0] == "pytest" and e[1] == file and why.startswith(e[2])), None)
        (listed if entry else unlisted).append(f"  {file}: {n} x {why}")
        used.add(entry)
    if listed:
        out += ["skipped, as listed:", *listed]
    ran = [f"  {name}" for suite, name, reason in entries
           if suite == "ctest" and results.ctest.get(name) == "passed" and (suite, name, reason) not in used]
    if ran:
        out += ["on the list, but they ran and passed (take them off it):", *ran]
    if unlisted:
        out += ["SKIPPED AND NOT ON THE LIST:", *unlisted]
    failed = sorted(t for t, state in results.ctest.items() if state == "failed")
    if failed:
        out += ["FAILED:", *(f"  {t}" for t in failed)]
    if results.faults:
        out += ["NOT COMPLETE:", *(f"  {fault}" for fault in results.faults)]
    return out, not (unlisted or failed or results.pytest["failed"] or results.faults)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("logs", nargs="+", metavar="LOG")
    ap.add_argument("--list", type=Path, default=LIST, help="the tests that may be skipped, with the reason")
    a = ap.parse_args(argv)
    results = Results()
    for log in a.logs:
        results.read(Path(log).name, Path(log).read_text(encoding="utf-8", errors="replace"))
    lines, good = report(results, read_list(a.list))
    sys.stdout.reconfigure(errors="replace")
    print("\n".join(lines))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
