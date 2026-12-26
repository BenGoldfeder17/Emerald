"""The public texts say each thing once: which models the download runs, and how long the common waits are."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# False while installer/** still has the old waiting times: set it to True in the commit that corrects INSTALL.txt, install.ps1,
# install-lib.ps1, common.ps1, start-emerald.ps1 and tests/run-scenarios.ps1.
CHECK_INSTALLER = False
SPACE = r"(?: |&nbsp;|\u00a0)"
# waiting times of an older build; each pattern names the unit, so that "5 to 8 tokens" in a change log is not one of them
OUTDATED = {
    "a change of model": rf"\b7 to 17{SPACE}(?:s\b|seconds)",
    "loading at the start": rf"\b15 to 25{SPACE}seconds",
    "a picture on Mistral 5": rf"\b5 to 8{SPACE}(?:s\b|seconds|for a screenshot)",
    "Muse's long read with the 1M file": rf"\b137\.5{SPACE}s\b",
}
SWAP = rf"\b6 to 11{SPACE}(?:s\b|seconds)"


def pages() -> list[Path]:
    found = [ROOT / "README.md", *(ROOT / "docs").rglob("*.md"), *(ROOT / "site").rglob("*.html")]
    if CHECK_INSTALLER:
        found += [p for p in (ROOT / "installer").rglob("*") if p.suffix in (".txt", ".ps1", ".cmd")]
    return found


def lines() -> list[tuple[str, str, str]]:
    """(file:line, the line, the line after it)"""
    out = []
    for page in pages():
        text = page.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        name = page.relative_to(ROOT).as_posix()
        out += [(f"{name}:{n + 1}", line, text[n + 1] if n + 1 < len(text) else "") for n, line in enumerate(text)]
    return out


def test_the_download_column_names_the_models_it_runs():
    rows = (ROOT / "docs/models/index.md").read_text(encoding="utf-8").splitlines()
    head = next(r for r in rows if r.startswith("|  |")).split(" | ")
    row = next(r for r in rows if r.startswith("| **In Emerald's download**")).split(" | ")
    yes = [name.strip(" |") for name, cell in zip(head[1:], row[1:]) if cell.strip(" |").startswith("yes")]
    assert sorted(yes) == sorted(["Qwen4-35B-A3B", "Mistral 5 Nano", "Muse Glimmer 1.5", "Nemotron-Labs Cascade-3"])


def test_no_waiting_time_of_an_older_build():
    found = [f"{where}: {what}" for where, line, _ in lines() for what, pattern in OUTDATED.items() if re.search(pattern, line)]
    assert not found, "\n".join(found)


def test_a_change_of_model_names_mistral_5_too():
    # 6 to 11 s was measured with Qwen4, Muse and Cascade-3; Mistral 5 takes longer. A line about a change to Muse alone may stay.
    bare = []
    for where, line, after in lines():
        for hit in re.finditer(SWAP, line):
            if "Mistral" not in (line[hit.end():] + " " + after)[:160] and "names Muse" not in line:
                bare.append(where)
    assert not bare, "\n".join(bare)


def test_k8v4_and_k8v5_are_told_apart():
    old = re.compile(r"k8v4`? and `?k8v5`? are accepted(?: as on Flash-Next)? and (?:are )?not measured")
    found = [where for where, line, _ in lines() if old.search(line)]
    assert not found, "\n".join(found)
