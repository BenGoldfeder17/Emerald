"""Every link inside the website leads to a page and a place that are there. (tools/check_links.py follows the Markdown pages.)"""

from __future__ import annotations

import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
HOME = "https://bengoldfeder17.github.io/Emerald/"


def ids(page: Path) -> set[str]:
    return set(re.findall(r'\bid="([^"]+)"', page.read_text(encoding="utf-8")))


def target(page: Path, link: str) -> tuple[Path, str]:
    path, _, place = link.partition("#")
    at = page if not path else (SITE / path.lstrip("/") if link.startswith("/") else page.parent / path)
    return (at / "index.html" if at.is_dir() or path.endswith("/") else at), place


def dead(page: Path, links: list[str]) -> list[str]:
    out = []
    for link in links:
        if link.startswith(HOME):
            at, place = target(SITE / "index.html", link[len(HOME):])
        elif re.match(r"[a-z]+:", link):
            continue
        else:       # 404.html is served for any address, so its links begin with the site's own path
            at, place = target(page, link) if not link.startswith("/Emerald/") else target(SITE / "index.html", link[len("/Emerald/"):])
        if not at.exists():
            out.append(f"{page.relative_to(ROOT).as_posix()}: {link} (no such file)")
        elif place and at.suffix == ".html" and place not in ids(at):
            out.append(f"{page.relative_to(ROOT).as_posix()}: {link} (no such place)")
    return out


def test_links_of_the_pages():
    found = []
    for page in sorted(SITE.rglob("*.html")):
        found += dead(page, [html.unescape(x) for x in re.findall(r'\b(?:href|src|srcset)="([^" ]+)"', page.read_text(encoding="utf-8"))])
    assert not found, "\n".join(found)


def test_links_into_the_known_issues():
    """README, the documentation and the installer name single entries of the list."""
    known = set(re.findall(r'<a id="([a-z0-9-]+)"></a>', (ROOT / "docs/known-issues.md").read_text(encoding="utf-8")))
    found = []
    for page in [ROOT / "README.md", *(ROOT / "docs").rglob("*.md"), *(ROOT / "installer").glob("*.*")]:
        text = page.read_text(encoding="utf-8-sig", errors="replace")
        found += [f"{page.relative_to(ROOT).as_posix()}: {x}" for x in re.findall(r"known-issues(?:\.md|/)#([a-z0-9-]+)", text) if x not in known]
    assert not found, "\n".join(found)
