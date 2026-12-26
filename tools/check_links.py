#!/usr/bin/env python3
"""Every relative link of the Markdown pages leads to a file that is there, and to a heading that exists.

    python3 tools/check_links.py [ROOT]        # the tracked pages of a checkout, this one by default; exit 1 when a link is dead

dead_links() does the work on any set of pages and file names, so the check of a release archive uses it too: a page can be right in
the repository and lead nowhere in the download, where not every file is packed. Addresses of other sites are not looked at.
"""
from __future__ import annotations

import html
import pathlib
import posixpath
import re
import subprocess
import sys
from typing import Iterable, NamedTuple
from urllib.parse import unquote

ROOT = pathlib.Path(__file__).resolve().parents[1]

FENCE = re.compile(r"[\s>]*(?:(?:[-*+]|\d+[.)])\s+)?(`{3,}|~{3,})(.*)")
CODE = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)")
HEADING = re.compile(r" {0,3}#{1,6}[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
UNDERLINE = re.compile(r" {0,3}(?:=+|-+)[ \t]*$")
HTML_HEADING = re.compile(r"<h([1-6])\b[^>]*>(.*?)</h\1>", re.S | re.I)
NAMED = re.compile(r"""<[a-z][^>]*?\s(?:id|name)=["']([^"']+)["']""", re.I)
INLINE = re.compile(r"""\]\(\s*(?:<([^>\n]+)>|((?:[^()\s]|\([^()\s]*\))+))(?:\s+(?:"[^"]*"|'[^']*'))?\s*\)""")
DEFINITION = re.compile(r"^ {0,3}\[(?!\^)[^\]]+\]:\s*<?([^\s>]+)", re.M)
ATTRIBUTE = re.compile(r"""<(?:a|img|source|video)\b[^>]*?\s(?:href|src)=["']([^"']+)["']""", re.I)
ELSEWHERE = re.compile(r"[a-z][a-z0-9+.-]*:|//", re.I)


class Dead(NamedTuple):
    page: str
    line: int
    link: str
    target: str      # the path the link leads to, from the top of the tree
    why: str

    def __str__(self) -> str:
        return f"{self.page}:{self.line}: {self.link}: {self.why}"


def prose(text: str) -> str:
    """The text without code blocks and comments; every line keeps its number."""
    out, fence = [], ""
    for line in text.replace("\r\n", "\n").split("\n"):
        m = FENCE.match(line)
        if fence:
            if m and m[1].startswith(fence) and not m[2].strip():
                fence = ""
            line = ""
        elif m and not (m[1][0] == "`" and "`" in m[2]):       # ```x``` in one line is code inside the text
            fence, line = m[1], ""
        out.append(line)
    return re.sub(r"<!--.*?-->", lambda m: "\n" * m[0].count("\n"), "\n".join(out), flags=re.S)


def slug(heading: str) -> str:
    """The name GitHub gives a heading: small letters, no punctuation but - and _, a hyphen for each space."""
    parts, at = [], 0
    for m in CODE.finditer(heading):
        parts += [(heading[at:m.start()], False), (m[2], True)]
        at = m.end()
    parts.append((heading[at:], False))
    text = ""
    for part, code in parts:
        if not code:
            part = re.sub(r"<[^>]+>", "", part)
            part = html.unescape(part)
        text += part
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return re.sub(r"[^\w\- ]", "", text.strip().lower()).replace(" ", "-")


def anchors(text: str) -> set[str]:
    """What a link can name after the # on this page."""
    text = prose(text)
    lines, titles = text.split("\n"), []
    for n, line in enumerate(lines):
        if m := HEADING.match(line):
            titles.append((n, m[1]))
        elif n and UNDERLINE.match(line) and re.match(r" {0,3}[^\s|>#*+-]", lines[n - 1]):
            titles.append((n - 1, lines[n - 1]))
    titles += [(text.count("\n", 0, m.start()), m[2]) for m in HTML_HEADING.finditer(text)]
    found, seen = set(NAMED.findall(text)), {}
    for _, title in sorted(titles):
        name = slug(title)
        seen[name] = seen.get(name, -1) + 1
        found.add(f"{name}-{seen[name]}" if seen[name] else name)
    return found


def links(text: str) -> list[tuple[int, str]]:
    """(line, link) for every link and picture that does not lead to another site."""
    text = "\n".join(CODE.sub("", line) for line in prose(text).split("\n"))
    found = [(m.start(), m[1] or m[2]) for m in INLINE.finditer(text)]
    found += [(m.start(1), m[1]) for p in (DEFINITION, ATTRIBUTE) for m in p.finditer(text)]
    return [(text.count("\n", 0, at) + 1, link) for at, link in sorted(found) if not ELSEWHERE.match(link)]


def dead_links(pages: dict[str, str], files: Iterable[str]) -> list[Dead]:
    """pages: path -> text of the Markdown pages; files: every path that is there, the pages included. Paths use / and start at the top."""
    files = set(files)
    folders = {"."} | {f[:i] for f in files for i, c in enumerate(f) if c == "/"}
    names: dict[str, set[str]] = {}
    out = []
    for page, text in sorted(pages.items()):
        for line, link in links(text):
            path, _, anchor = link.partition("#")
            path, anchor = unquote(path.partition("?")[0]), unquote(anchor)
            base = "" if path.startswith("/") else posixpath.dirname(page)
            target = posixpath.normpath(posixpath.join(base, path.lstrip("/"))) if path else page
            if target not in files and target not in folders:
                out.append(Dead(page, line, link, target, "no such file"))
            elif anchor and target in pages:
                if target not in names:
                    names[target] = anchors(pages[target])
                if anchor not in names[target]:
                    out.append(Dead(page, line, link, target, "no such heading"))
    return out


def tree(root: pathlib.Path) -> tuple[list[Dead], int]:
    """The dead links of a checkout's tracked pages, and how many pages were read."""
    listed = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True).stdout.decode("utf-8")
    files = [f for f in listed.split("\0") if f]
    pages = {f: (root / f).read_text(encoding="utf-8") for f in files if f.endswith(".md") and (root / f).is_file()}
    return dead_links(pages, files), len(pages)


def main(argv: list[str]) -> int:
    dead, count = tree(pathlib.Path(argv[0]) if argv else ROOT)
    for d in dead:
        print(d)
    print(f"{count} pages, dead links: {len(dead)}" if dead else f"{count} pages: every link leads somewhere")
    return 1 if dead else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
