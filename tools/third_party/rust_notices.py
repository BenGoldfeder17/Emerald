"""Writes the licence notices of a Rust program that ships in the release zip: every crate linked into it with that
crate's own licence files, the program's own notices, and the notices of Rust's standard library.

    python tools/third_party/rust_notices.py --source DESKDIVE_CLONE --exe deskdive.exe --out THIRD_PARTY_LICENSES.deskdive.txt

--source is a clone of the program at the commit the exe was built from; the crate sources must be in cargo's registry
(they are after a build, or after `cargo fetch --locked`). Nothing is downloaded.

What is linked comes from `cargo tree -e normal,no-proc-macro` for the target, with the lock file. With --exe that list
is checked against the crate paths that the compiler leaves in the program (panic locations): a crate in the exe that is
neither in the list nor in Rust's standard library is an error, and so is an exe built by another rustc than the one here.

A crate that ships no licence file must have its text in rust_license_texts/<name>-<version>.txt, taken from the crate's
repository at the commit it was published from (.cargo_vcs_info.json in its source).

For a new DeskDive release: clone the new tag, build, run this, and add texts for the crates it names, if any.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
LICENCE_FILE = re.compile(r"(licen[sc]e|copying|copyright|notice|unlicense)", re.I)
TEXT_SUFFIXES = {"", ".txt", ".md", ".mit", ".apache", ".apache2", ".bsd", ".boringssl"}


def die(message: str) -> None:
    sys.exit(f"rust_notices: {message}")


def run(cmd: list[str], cwd=None) -> str:
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8")
    if p.returncode:
        die(f"{' '.join(cmd)} failed:\n{p.stderr}")
    return p.stdout


def read_text(p: pathlib.Path) -> str:
    b = p.read_bytes()
    try:
        return b.decode("utf-8-sig")
    except UnicodeDecodeError:
        return b.decode("cp1252")


class Texts:
    """The different licence texts, numbered in the order they come; texts that differ only in white space are one."""

    def __init__(self):
        self.number: dict[str, int] = {}
        self.items: list[tuple[str, list[str]]] = []

    def add(self, text: str, user: str) -> int:
        text = "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").replace("\f", "\n").split("\n")).strip("\n")
        key = " ".join(text.split())
        if key not in self.number:
            self.number[key] = len(self.items) + 1
            self.items.append((text, []))
        n = self.number[key]
        if user not in self.items[n - 1][1]:
            self.items[n - 1][1].append(user)
        return n


def licence_files(folder: pathlib.Path) -> list[pathlib.Path]:
    """Licence files anywhere in a crate's source: the code of others inside it carries its own."""
    return [p for p in sorted(folder.rglob("*"), key=lambda p: (len(p.relative_to(folder).parts), p.as_posix()))
            if p.is_file() and LICENCE_FILE.search(p.name) and p.suffix.lower() in TEXT_SUFFIXES]


def linked_crates(source: pathlib.Path, target: str) -> tuple[list[dict], dict]:
    """The packages linked into the program for `target`, without the program itself, and the program's own package."""
    base = ["--locked", "--offline"]
    meta = json.loads(run(["cargo", "metadata", "--format-version", "1", "--filter-platform", target, *base], source))
    by_name = {(p["name"], p["version"]): p for p in meta["packages"]}
    members = set(meta["workspace_members"])
    tree = run(["cargo", "tree", *base, "-e", "normal,no-proc-macro", "--target", target, "--prefix", "none",
                "--no-dedupe", "--format", "{p}"], source)
    wanted = {(m[1], m[2]) for line in tree.splitlines() if (m := re.match(r"(\S+) v(\S+)", line))}
    unknown = wanted - set(by_name)
    if unknown:
        die(f"cargo metadata does not know {sorted(unknown)}")
    own = [by_name[k] for k in wanted if by_name[k]["id"] in members]
    if len(own) != 1:
        die(f"expected one program in {source}, found {[p['name'] for p in own]}")
    return [by_name[k] for k in sorted(wanted) if by_name[k]["id"] not in members], own[0]


def check_exe(exe: pathlib.Path, crates: set[str], std: set[str], rustc_commit: str) -> str:
    b = exe.read_bytes()
    built = {x.decode() for x in re.findall(rb"rustc[\\/]+([0-9a-f]{40})", b)}
    if built - {rustc_commit}:
        die(f"{exe.name} was built by rustc {sorted(built)}, this toolchain is {rustc_commit}: the standard library's "
            "notices would be another version's")
    found = {x.decode() for x in re.findall(rb"([A-Za-z0-9_\-]+-\d+\.\d+\.\d+(?:[+\-][0-9A-Za-z.\-+]+)?)[\\/]+src[\\/]", b)}
    if not found:
        die(f"{exe.name} holds no crate paths; it cannot be checked")
    missing = found - crates - std
    if missing:
        die(f"{exe.name} holds crates that are not in the list: {sorted(missing)}")
    return (f"The crate paths in the program were compared with the list: {len(found)} crates are named in it, "
            f"{len(found & crates)} of them listed in part 1 and {len(found - crates)} in part 3.")


def standard_library(page: str, texts: Texts) -> tuple[list[str], set[str]]:
    """The lines about Rust's standard library from COPYRIGHT-library.html (part of every toolchain), and its crates."""
    head, _, rest = page.partition('<h2 id="out-of-tree-dependencies">')
    _, _, head = head.partition('<h2 id="longer-version">')
    if not rest or not head:
        die("COPYRIGHT-library.html does not have the expected parts")
    plain = html.unescape(re.sub(r"<[^>]+>", "", head.partition("</h2>")[2]))
    lines = [re.sub(r"\s+", " ", line).strip() for line in plain.split("\n")]
    out = [line for i, line in enumerate(lines) if line or (i and lines[i - 1])]
    out += ["", "Crates it is built with, on any platform (name, licence, texts in part 4):", ""]
    crates = set()
    for block in rest.split("<h3>")[1:]:
        name = html.unescape(block.partition("</h3>")[0]).split()[-1]
        crates.add(name)
        lic = re.search(r"<b>License:</b>\s*(.*?)</p>", block, re.S)
        authors = re.search(r"<b>Authors:</b>\s*(.*?)</p>", block, re.S)
        numbers = [texts.add(html.unescape(t).strip("\n"), f"{name} (standard library)") for t in re.findall(r"<pre>(.*?)</pre>", block, re.S)]
        numbers = list(dict.fromkeys(numbers))
        line = f"  {name}  {html.unescape(lic[1]).strip() if lic else '?'}  "
        out.append(line + (str(numbers) if numbers else "no licence file; authors: " + (
            html.unescape(re.sub(r"\s+", " ", authors[1])).strip() if authors else "not stated")))
    return out, crates


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=pathlib.Path, required=True)
    ap.add_argument("--target", default="aarch64-pc-windows-msvc")
    ap.add_argument("--exe", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()

    source = a.source.resolve()
    commit = run(["git", "-C", str(source), "rev-parse", "HEAD"]).strip()
    if run(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"]).strip():
        die(f"{source} has changes; the notices must be of a commit")
    crates, own = linked_crates(source, a.target)
    texts, table, without = Texts(), [], []
    for p in crates:
        name = f"{p['name']}-{p['version']}"
        found = licence_files(pathlib.Path(p["manifest_path"]).parent)
        extra = HERE / "rust_license_texts" / f"{name}.txt"
        if extra.is_file():
            found.append(extra)
        if not found:
            without.append(f"{name} ({p['license']}, {p['repository']})")
            continue
        numbers = list(dict.fromkeys(texts.add(read_text(f), name) for f in found))
        table.append(f"  {name}  {p['license'] or 'see the text'}  {numbers}" + (f"  {p['repository']}" if p["repository"] else ""))
    if without:
        die("these crates ship no licence file; put the text of each in rust_license_texts/:\n  " + "\n  ".join(without))

    own_files = [source / n for n in ("LICENSE-MIT", "LICENSE-APACHE", "LICENSE", "NOTICE") if (source / n).is_file()]
    own_files += sorted((source / "THIRD_PARTY_LICENSES").glob("*"))
    own_lines = [f"  {f.relative_to(source).as_posix()}  [{texts.add(read_text(f), own['name'] + ' ' + f.relative_to(source).as_posix())}]"
                 for f in own_files]

    sysroot = pathlib.Path(run(["rustc", "--print", "sysroot"], source).strip())
    version = run(["rustc", "-vV"], source)
    rustc_commit = re.search(r"commit-hash: (\w+)", version)[1]
    page = (sysroot / "share" / "doc" / "rust" / "COPYRIGHT-library.html").read_text(encoding="utf-8")
    std_lines, std_crates = standard_library(page, texts)

    title = f"{own['name']} {own['version']}"
    exe_lines = []
    if a.exe:
        checked = check_exe(a.exe, {f"{p['name']}-{p['version']}" for p in crates}, std_crates, rustc_commit)
        exe_lines = [f"Program:   {a.exe.name}, {a.exe.stat().st_size:,} bytes, SHA-256 {hashlib.sha256(a.exe.read_bytes()).hexdigest()}", checked]
    rule = "=" * 100
    out = [
        f"Licence notices for {a.exe.name if a.exe else own['name']} ({title})", rule,
        f"Source:    {own['repository']}, commit {commit}",
        f"Built for: {a.target}, with {version.splitlines()[0]}", *exe_lines, "",
        f"{own['name']} itself is offered under {own['license']}; it is distributed here under MIT. Where a crate offers a",
        "choice of licences, it is used under MIT, Apache-2.0 or another permissive one, never under the GPL. The numbers in square",
        "brackets are the texts in part 4. Written by tools/third_party/rust_notices.py.", "",
        "Part 1. Crates linked into the program", rule, "", *table, "",
        f"Part 2. {own['name']}'s own licence, notices and third-party texts", rule, "",
        "They cover its whole source repository, so they also name things that are not in this program (the web site's",
        "fonts, Linux protocols).", "", *own_lines, "",
        "Part 3. Rust's standard library", rule, "", *std_lines, "",
        "Part 4. The texts", rule]
    for n, (text, users) in enumerate(texts.items, 1):
        out += ["", "-" * 100, f"[{n}] used by: {', '.join(users)}", "-" * 100, "", text]
    a.out.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print(f"{a.out}: {len(crates)} crates, {len(std_crates)} in the standard library's list, {len(texts.items)} texts, "
          f"{a.out.stat().st_size:,} bytes")
    for line in exe_lines:
        print(line)


if __name__ == "__main__":
    main()
