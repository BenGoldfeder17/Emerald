"""Writes the known issues of docs/known-issues.md into the website's pages (site/known-issues/index.html and site/index.html), between
their markers, so that the list has one source. The Pages workflow runs it before each upload.

    python tools/site_known_issues.py            write both pages
    python tools/site_known_issues.py --check    exit 1 when a page is not up to date, change nothing

The Markdown it reads: "## Group" with an optional paragraph, then per issue
"### <a id="id"></a>Title" (GitHub hides the anchor and links to it) and the lines "- **Affects:** ...",
"- **What happens:** ..." and, when there is something to do, "- **Until then:** ...". Everything before the first group is for readers of the file.
"""
import argparse
import html
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LABELS = ("Affects", "What happens", "Until then")
TOP = 4     # the issues the home page shows: the first of the first group


def parse(text: str) -> list[dict]:
    groups: list[dict] = []
    issue = None
    for n, line in enumerate(text.splitlines(), 1):
        line = line.rstrip()
        if m := re.fullmatch(r"## (.+)", line):
            groups.append({"title": m[1], "intro": [], "issues": []})
            issue = None
        elif not groups or not line:
            continue
        elif m := re.fullmatch(r'### <a id="([a-z0-9-]+)"></a>(.+)', line):
            check_tags(m[2], n)
            issue = {"title": m[2], "id": m[1], "rows": []}
            groups[-1]["issues"].append(issue)
        elif line.startswith("###"):
            raise ValueError(f'line {n}: an issue needs an id: ### <a id="id"></a>Title')
        elif issue is None:
            groups[-1]["intro"].append(line)
        elif (m := re.fullmatch(r"- \*\*(.+?):\*\* (.+)", line)) and m[1] in LABELS:
            check_tags(m[2], n)
            issue["rows"].append((m[1], m[2]))
        elif issue["rows"] and line.startswith("  "):
            label, value = issue["rows"][-1]
            issue["rows"][-1] = (label, f"{value} {line.strip()}")
        else:
            raise ValueError(f"line {n}: not one of {', '.join(LABELS)}: {line}")
    ids = [i["id"] for g in groups for i in g["issues"]]
    if twice := sorted({i for i in ids if ids.count(i) > 1}):
        raise ValueError(f"used twice: {', '.join(twice)}")
    for i in (i for g in groups for i in g["issues"]):
        if [label for label, _ in i["rows"]][:2] != list(LABELS[:2]):
            raise ValueError(f"{i['id']}: starts with Affects and What happens")
    return groups


def check_tags(text: str, n: int) -> None:
    """GitHub drops what looks like a tag, so the file has to put it in backticks."""
    if m := re.search(r"</?[a-zA-Z][^>]*>", re.sub(r"`[^`]+`", "", text)):
        raise ValueError(f"line {n}: put {m[0]} in backticks, GitHub shows no unknown tags")


def inline(text: str) -> str:
    """Escaped text with `code` and [links](https://...); nothing else of Markdown is used in the list."""
    out = html.escape(text, quote=True)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    return re.sub(r"\[([^\]]+)\]\((https://[^)\s]+)\)", r'<a href="\2">\1</a>', out)


def sentence(text: str) -> str:
    """A row of the file goes on after its label; on the page it stands alone. Code keeps its case."""
    at = 1 if text.startswith("[") else 0
    return text[:at] + text[at:at + 1].upper() + text[at + 1:]


def page_markup(groups: list[dict]) -> str:
    out = []
    for g in groups:
        out.append(f'<section class="ki-group" id="ki-{slug(g["title"])}"><h2>{inline(g["title"])}</h2>')
        if g["intro"]:
            out.append(f"  <p>{inline(' '.join(g['intro']))}</p>")
        for i in g["issues"]:
            rows = "".join(f"<div><dt>{label}</dt><dd>{inline(sentence(value))}</dd></div>" for label, value in i["rows"])
            out.append(f'  <article class="ki" id="{i["id"]}"><h3>{inline(i["title"])}</h3><dl>{rows}</dl></article>')
        out.append("</section>")
    return "\n".join(out)


def top_markup(groups: list[dict]) -> str:
    items = groups[0]["issues"][:TOP] if groups else []
    rows = [f'  <li><a href="known-issues/#{i["id"]}">{inline(i["title"])}</a><p>{inline(sentence(dict(i["rows"])["What happens"]))}</p></li>' for i in items]
    return "\n".join(['<ul class="ki-top">', *rows, "</ul>"])


def slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def between(page: str, name: str, markup: str) -> str:
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if page.count(start) != 1 or page.count(end) != 1 or page.index(start) > page.index(end):
        raise ValueError(f"the page needs one pair of markers {start} {end}")
    return page[:page.index(start) + len(start)] + "\n" + markup + "\n" + page[page.index(end):]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Writes docs/known-issues.md into the website.")
    ap.add_argument("--check", action="store_true", help="exit 1 when a page is not up to date, change nothing")
    ap.add_argument("--root", type=pathlib.Path, default=ROOT)
    a = ap.parse_args(argv)
    groups = parse((a.root / "docs/known-issues.md").read_text(encoding="utf-8"))
    stale = []
    for path, name, markup in (("site/known-issues/index.html", "known-issues", page_markup(groups)), ("site/index.html", "known-issues-top", top_markup(groups))):
        p = a.root / path
        old = p.read_text(encoding="utf-8")
        new = between(old, name, markup)
        if new != old:
            stale.append(path)
            if not a.check:
                p.write_text(new, encoding="utf-8", newline="\n")
    count = sum(len(g["issues"]) for g in groups)
    print(f"{count} issues; " + (f"{'not up to date' if a.check else 'written'}: {', '.join(stale)}" if stale else "both pages are up to date"))
    return 1 if a.check and stale else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
