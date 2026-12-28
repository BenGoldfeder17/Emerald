#!/usr/bin/env python3
"""Syncs benchmark discussions from GitHub Discussions into README.md and BENCHMARKS.md.

Reads verified baseline entries from docs/community/emerald-baselines.json, merges the benchmark threads from GitHub
Discussions, and rewrites the Markdown tables between <!-- BENCHMARKS:START --> and <!-- BENCHMARKS:END -->. A discussion
counts when it is in the `benchmarks` category or carries the `benchmark` label, which only maintainers can set.

A post gets one line for each model it holds a `basalt-bench --community` row of (the newest row counts, and its speeds
come before the typed ones). An opening post without a row gets one when its form names a model and holds figures: typed
ones, or those of a pasted basalt-bench table. A reply needs a row.

The posts are text from strangers: every cell goes through sanitize_cell, every field is clipped before a regular
expression sees it, and a post that cannot be read is left out. Of a row's own texts only what is known reaches a cell: a
model of the engine, a version, a commit, NVIDIA's GPU names. Nobody gets more than MAX_AUTHOR_ROWS lines from one
discussion, nor more than README_AUTHOR_ROWS in README.md. Typed text and invented figures in a well-formed post still get
through: hide the reply, or move or delete the post.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from datetime import date as calendar_date
from pathlib import Path
from typing import NamedTuple

from check_benchmarks import MODELS

DECODE_KEYS = ("decode_tps", "decode_conv_tps", "decode_struct_tps", "decode_prose_tps")
PREFILL_KEYS = ("prefill_16k_tps", "prefill_64k_tps")

START_MARKER = "<!-- BENCHMARKS:START -->"
END_MARKER = "<!-- BENCHMARKS:END -->"

# GitHub gives at most 100 entries of a list at a time. Every list is read page by page to its end, so that no number of threads,
# comments or answers pushes a line out of the tables. The comments are asked for one discussion at a time: one request for all of
# them together costs about a hundred times as much of the workflow's hourly allowance.
DISCUSSIONS_QUERY = """
query($owner: String!, $name: String!, $after: String) {
  repository(owner: $owner, name: $name) {
    discussions(first: 100, after: $after, orderBy: {field: CREATED_AT, direction: DESC}) {
      pageInfo {
        hasNextPage
        endCursor
      }
      nodes {
        id
        number
        title
        url
        createdAt
        lastEditedAt
        body
        author {
          login
        }
        comments {
          totalCount
        }
        category {
          slug
          name
        }
        labels(first: 10) {
          nodes {
            name
          }
        }
      }
    }
  }
}
""".strip()

POST_FRAGMENT = """
fragment post on DiscussionComment {
  id
  url
  createdAt
  lastEditedAt
  isMinimized
  body
  author {
    login
  }
}
"""

COMMENTS_QUERY = """
query($id: ID!, $after: String) {
  node(id: $id) {
    ... on Discussion {
      comments(first: 100, after: $after) {
        pageInfo {
          hasNextPage
          endCursor
        }
        nodes {
          ...post
          replies(first: 50) {
            pageInfo {
              hasNextPage
            }
            nodes {
              ...post
            }
          }
        }
      }
    }
  }
}
""".strip() + POST_FRAGMENT

REPLIES_QUERY = """
query($id: ID!, $after: String) {
  node(id: $id) {
    ... on DiscussionComment {
      replies(first: 100, after: $after) {
        pageInfo {
          hasNextPage
          endCursor
        }
        nodes {
          ...post
        }
      }
    }
  }
}
""".strip() + POST_FRAGMENT

MAX_REQUESTS = 400        # of one run: 40,000 threads or comments. Past it the run fails and the tables stay as they are.

CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# A backslash is read in one way only, as the start of a pair: read in two ways, the time doubles with every few of them.
MD_IMAGE = re.compile(r"!\[(?:\\.|[^\]\\])*\]\([^)]*\)")
MD_LINK = re.compile(r"\[(?:\\.|[^\]\\])+\]\([^)]*\)")
BARE_URL = re.compile(r"(?:(?:https?|ftp)://|//\S|www\.|mailto:|xmpp:)\S*", re.IGNORECASE)   # what the page would autolink
EMAIL_ADDR = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
GITHUB_COMMIT_REF = re.compile(r"[\w.-]+/[\w.-]+@[0-9a-f]{7,40}\b", re.IGNORECASE | re.ASCII)
GITHUB_REF = re.compile(r"(?:[\w.-]+/[\w.-]+)?#\d+|\bGH-\d+\b", re.IGNORECASE | re.ASCII)   # what GitHub would autolink to issues/PRs
JSON_START = re.compile(r'\{\s*"')
JSON_ON_FENCE_LINE = re.compile(r"```(?:json)?\s*\{", re.IGNORECASE)
MAX_JSON_PROBES = 200
MAX_REPLY_ROWS = 20       # lines the replies of one discussion get
MAX_AUTHOR_ROWS = 5       # lines one person gets from one discussion: an honest one can post every model Emerald ships
README_AUTHOR_ROWS = 2    # lines one person's posts get in README.md
MAX_DECODE_TPS = 20_000   # what no run reaches: the fastest shipped one writes 2,767 tok/s and reads 38,388
MAX_PREFILL_TPS = 100_000
MAX_MEMORY_GIB = 2048
FIELD_MAX = 600          # characters of a field that are looked at: the patterns below take quadratic time on a hostile one
SECTION_HEADING = re.compile(r"^###[ \t]+(\S.*)$", re.MULTILINE)
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$", re.ASCII)
RELEASE_RE = re.compile(r"^v?\d{1,4}\.\d{1,4}(?:\.\d{1,4})?(?:-(?:alpha|beta|rc)\.?\d{0,3})?$", re.ASCII)
COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
GITHUB_URL_RE = re.compile(r"^https://github\.com/[\w./#-]+$", re.ASCII)
LOGIN_RE = re.compile(r"^[A-Za-z0-9-]+(?:\[bot\])?$")
GPU_NAME_RE = re.compile(r"\bGB10\b|\bRTX (?:Spark N1X?|(?:PRO )?\d{4}[A-Z]?(?: Ti)?(?: SUPER)?(?: D)?(?: \d{2,3}GB)?(?: Ada| Blackwell)?(?: Generation)?"
                         r"(?: (?:Max-Q Workstation|Workstation|Server|SFF) Edition)?(?: Laptop GPU)?)(?![\w'])", re.ASCII)
# A line of the table basalt-bench prints (src/program/bench_report.cpp): "| tg conv | 135 | ..." or "| pp16384 | 7629 ± 12 | ...".
# The bench writes ± as UTF-8 whatever the console's code page is, so a copied table can hold one to three other characters there.
BENCH_LINE_RE = re.compile(r"^\|? ?(?:tg (conv|struct|prose)|pp(\d{1,7})) ?\| ?(\d{1,6})(?: ?[^\x00-\x7f]{1,3} ?\d{1,6})? ?(?:\||$)", re.ASCII)
SHORT_MODEL_RE = re.compile(r"qwen[ _-]?\d(?:\.\d)?|gemma[ _-]?4[ _-]\d\db|deepseek|inkling|ernie|glm|hy4|mistral|muse|glimmer|cascade|nemotron",
                            re.IGNORECASE | re.ASCII)
VARIANT_RE = re.compile(r"(?<![a-z])abliterat", re.IGNORECASE | re.ASCII)
# A version in running text; one of another program or of a model ("Basalt 0.10.0", "driver 610.43.02") is taken out before.
VERSION_IN_TEXT_RE = re.compile(r"(?<![a-z0-9.])v?(\d{1,2}\.\d{1,2}(?:\.\d{1,3}(?:-(?:alpha|beta|rc)\.?\d{0,3})?)?)(?!\.?\d)", re.IGNORECASE | re.ASCII)
OTHER_VERSION_RE = re.compile(r"\b(?:basalt|driver|cuda|windows|python|glimmer)[ _-]{0,3}(?:version )?v?\d[\d.]*", re.IGNORECASE | re.ASCII)
COMMIT_IN_TEXT_RE = re.compile(r"(?<![a-z0-9])[0-9a-f]{7,40}(?![a-z0-9])", re.IGNORECASE | re.ASCII)
SEMVER_PREFIX_RE = re.compile(r"^v(\d+\.\d+(?:\.\d+)?)\b")
_SPEED_WORDS = "conv|struct|prose|prefill|essay|code|decode|chat|tok|t/s|tps"
TYPED_SPEED_RE = re.compile(r"\d(?:k\))?[^a-z]{0,12}(?:SPEED)|\b(?:SPEED)[a-z]{0,10}[^a-z0-9]{1,6}\d".replace(
    "SPEED", _SPEED_WORDS), re.IGNORECASE | re.ASCII)   # a number beside what it measures
# The other words of the form, for a post without a pasted table: beside a table they do not push it aside. "slot" counts only before its
# number, so that "a 4-slot server" alone is no speed. The form's example marks a speed by its slots, "368 (4×)".
FORM_SPEED_RE = re.compile(r"\d[^a-z]{0,12}(?:SPEED)|\b(?:tok/s|slot|SPEED)[a-z]{0,10}[^a-z0-9]{1,6}(?:(?:is|at) )?\d|\d\s*\(\d{1,2}\s?[x×]\)".replace(
    "SPEED", "solo|speed|read|writ|generat"), re.IGNORECASE | re.ASCII)
PAREN_ASIDE_RE = re.compile(r"\s*\([^()]*\)")
HARDWARE_CELL_MAX = 72   # "ASUS ProArt P16 H7606, RTX Spark N1X, 128 GB (96 GB GPU share)" is 66
MODEL_CELL_MAX = 64      # model and "(build)" together
RESULTS_CELL_MAX = 100


def clip(text: str) -> str:
    return text[:FIELD_MAX]


def shorten(s: str, max_len: int) -> str:
    """Cuts s to at most max_len characters at a space, before any parenthesis the cut would leave open, with an ellipsis."""
    max_len = max(1, max_len)
    if len(s) <= max_len:
        return s
    cut = s[: max_len - 1]
    if not s[max_len - 1].isspace() and " " in cut:
        cut = cut[: cut.rfind(" ")]
    while cut.count("(") > cut.count(")") and cut.rfind("(") > 0:
        cut = cut[: cut.rfind("(")]
    return cut.rstrip(" ,;·:/+-&") + "…"


def drop_asides_if_long(text: str, max_len: int) -> str:
    """Drops parenthetical asides (pack repo, commit) from a field too long for its cell, so no cut lands inside one."""
    text = clip(text)
    if len(text.strip()) <= max_len:
        return text
    stripped = PAREN_ASIDE_RE.sub("", text).strip()
    return stripped or text


def plain_letters(text: str) -> str:
    """The text without characters that show nothing, turn the writing direction or cannot be written to a file, and with at most
    two marks on a letter, so that no pile of them covers the lines above."""
    out: list[str] = []
    marks = 0
    for c in unicodedata.normalize("NFC", text):
        kind = unicodedata.category(c)
        marks = marks + 1 if kind in {"Mn", "Me"} else 0
        if marks <= 2 and (kind not in {"Cc", "Cf", "Cs", "Co", "Cn"} or c.isspace()):
            out.append(c)
    return "".join(out)


def _clean_cell(text: str, max_len: int = 85) -> str:
    """Returns plain, single-line unescaped cell text clipped to at most max_len visible characters."""
    if not text:
        return ""
    s = clip(text).strip()
    if s.lower() in {"_no response_", "no response", "n/a", "-"}:
        return ""
    s = plain_letters(CONTROL_CHARS.sub(" ", s))
    s = s.replace("<!--", "").replace("-->", "")
    s = MD_IMAGE.sub("", s)
    s = MD_LINK.sub("", s)
    # Strip links, addresses, and GitHub auto-references (#N, owner/repo#N, GH-N), then residual Markdown link/image delimiters,
    # mentions, backslashes, and bare '#'. Taking a marker out can join a link or reference that was split ("www`.example",
    # "org/repo`#1", "ht#tps://..."), so repeat until nothing changes; each round only shortens the text.
    before = None
    while s != before:
        before = s
        s = GITHUB_COMMIT_REF.sub("", EMAIL_ADDR.sub("", BARE_URL.sub("", s)))
        s = re.sub(r"[\[\]!@`\\]|\*\*|__|<!--|-->", "", s)
        s = GITHUB_REF.sub("", s)
        if s == before:
            s = s.replace("#", "")
    return shorten(re.sub(r"\s+", " ", s).strip(), max_len)


def _escape_cell(s: str) -> str:
    """HTML- and Markdown-escapes plain cell text after shortening so entities and escapes are never sliced in half."""
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # What is left of | * _ ~ $ is text: "130~140 conv, 300~320 struct" would be struck through, "4*92, 2*130" lose its signs.
    return re.sub(r"([|*_~$])", r"\\\1", s)


def sanitize_cell(text: str, max_len: int = 85) -> str:
    """Returns plain, single-line cell text with uniform typography and escaped delimiters."""
    return _escape_cell(_clean_cell(text, max_len=max_len))


def without_json_blocks(text: str) -> str:
    """The text less its fenced JSON objects."""
    out: list[str] = []
    fence: list[str] | None = None    # the lines of the open fence
    for line in text.splitlines():
        bare = line.strip()
        if fence is not None:
            if bare.startswith("```"):
                out += [] if "".join(fence[1:2]).lstrip().startswith("{") else [*fence, line]
                fence = None
            else:
                fence.append(line)
        elif bare.lower() in {"```", "```json"}:
            fence = [line]
        elif not JSON_ON_FENCE_LINE.match(bare):
            out.append(line)
    return "\n".join(out + (fence or []))


def first_meaningful_line(section_body: str) -> str:
    """Extracts the first non-empty summary paragraph/line from a form section, clipped to FIELD_MAX characters."""
    cleaned = without_json_blocks(section_body).strip()
    if not cleaned or cleaned.lower() == "_no response_":
        return ""
    lines: list[str] = []
    for raw in cleaned.splitlines():
        line = raw.strip()
        if not line:
            if lines:
                break
            continue
        if line.startswith("|") and "---" in line:
            break
        lines.append(clip(line))
        if len(" ".join(lines)) >= 140:
            break
    return clip(" ".join(lines))


def parse_sections(body: str) -> dict[str, str]:
    """Parses GitHub Discussion form `### Heading` blocks into normalized keys."""
    matches = list(SECTION_HEADING.finditer(body or ""))
    out: dict[str, str] = {}
    for idx, match in enumerate(matches):
        heading = match.group(1).strip().lower()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        out[heading] = body[start:end].strip()
    return out


def pick_section(sections: dict[str, str], candidates: tuple[str, ...]) -> str:
    for key in candidates:
        for heading, val in sections.items():
            if heading == key or heading.startswith(key):
                line = first_meaningful_line(val)
                if line:
                    return line
    return ""


def _number(val, limit: float = 1e6) -> float | None:
    """The figure a row's field holds: a number (or its text) above 0 and below the limit; anything else is no figure."""
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        return None
    try:
        num = float(val[:32] if isinstance(val, str) else val)
    except (ValueError, OverflowError):
        return None
    return num if math.isfinite(num) and 0 < num < limit else None


def _too_fast(val, limit: float) -> bool:
    try:
        return isinstance(val, (int, float, str)) and limit <= float(val[:32] if isinstance(val, str) else val) < math.inf
    except OverflowError:
        return True
    except ValueError:
        return False


def _text(val) -> str:
    """The text a row's field holds, "" for anything but a string."""
    return clip(val).strip() if isinstance(val, str) else ""


def is_community_row(obj) -> bool:
    """True for a row the bench can have printed: a model of the engine, and no speed that no machine reaches."""
    if not isinstance(obj, dict) or _text(obj.get("model")) not in MODELS or _number(obj.get("decode_tps")) is None:
        return False
    return not any(_too_fast(obj.get(key), limit) for keys, limit in ((DECODE_KEYS, MAX_DECODE_TPS), (PREFILL_KEYS, MAX_PREFILL_TPS)) for key in keys)


def community_rows(body: str) -> list[dict]:
    """Every `basalt-bench --community` JSON object in a post, fenced or not, in its order. Quoted lines ("> ") are not the post's."""
    text = "\n".join(line for line in (body or "").splitlines() if not line.lstrip().startswith(">"))
    decoder = json.JSONDecoder()
    rows: list[dict] = []
    pos = 0
    for _ in range(MAX_JSON_PROBES):
        start = JSON_START.search(text, pos)
        if start is None:
            break
        try:
            obj, pos = decoder.raw_decode(text, start.start())
        except (ValueError, RecursionError):
            pos = start.start() + 1
            continue
        if is_community_row(obj):
            rows.append(obj)
    return rows


def is_day(text: str) -> bool:
    try:
        return bool(DATE_RE.match(text) and calendar_date.fromisoformat(text))
    except ValueError:
        return False


def row_date(obj: dict, posted: str) -> str:
    """A row's own date, never past the day it was posted, so that no claimed date pins a row above newer ones; "" without one."""
    date = _text(obj.get("date"))
    if not is_day(date):
        return ""
    return min(date, posted) if is_day(posted) else date


def newest_rows(rows: list[dict], posted: str) -> list[dict]:
    """One row for each model, in the post's order: the one with the latest date, and of several from one day the last in the post."""
    newest: dict[str, tuple[str, int]] = {}
    for k, row in enumerate(rows):
        model = _text(row.get("model"))
        newest[model] = max(newest.get(model, ("", -1)), (row_date(row, posted), k))
    return [rows[k] for k in sorted(k for _, k in newest.values())]


def row_figures(obj: dict) -> tuple:
    """What makes two rows the same run: a copy of a row is not a second one."""
    gpus = obj.get("gpus") if isinstance(obj.get("gpus"), list) else []
    return (_text(obj.get("model")), _text(obj.get("date")), *(_number(g.get("vram_gib")) for g in gpus[:8] if isinstance(g, dict)),
            *(_number(obj.get(k)) for k in DECODE_KEYS + PREFILL_KEYS))


def row_release(obj: dict) -> str:
    """The Emerald release a row names; "" for a row from before that field."""
    release = _text(obj.get("emerald_version"))
    return release.removeprefix("v") if RELEASE_RE.match(release) else ""


def gpu_name(text: str) -> str:
    """The part of a GPU's name that is one of NVIDIA's, "NVIDIA GPU" when there is none."""
    match = GPU_NAME_RE.search(clip(text))
    return match.group(0) if match else "NVIDIA GPU"


def row_hardware(obj: dict) -> str:
    """The GPUs of a row with their memory; "" for a row without one."""
    ram = _number(obj.get("ram_gib"))
    parts = []
    for g in (obj["gpus"] if isinstance(obj.get("gpus"), list) else [])[:2]:
        name = _text(g.get("name")) if isinstance(g, dict) else ""
        if not name:
            continue
        vram = _number(g.get("vram_gib"), MAX_MEMORY_GIB)
        # Linux rows of an integrated GPU hold the machine's one memory in both fields, Emerald 1.2.0's Windows rows the sum of
        # the two parts; such a GPU has no PCIe link. That figure is not the GPU's own.
        kind = "shared memory" if vram == ram and "pcie" not in g else "GPU"
        parts.append(gpu_name(name) + (f", {vram:.1f}".removesuffix(".0") + f" GiB {kind}" if vram is not None else ""))
    return " + ".join(parts)


def speeds_text(decode: list[tuple[str, str]], prefill: list[tuple[str, float]]) -> str:
    """"135 conv, 304 struct, 7,629 prefill at 16K, 7,277 at 64K": the decode fixtures, then the prefills with their lengths."""
    reads = [f"{round(v):,} {'prefill ' if not k else ''}at {length}" for k, (length, v) in enumerate(prefill)]
    return ", ".join([f"{v} {name}" for name, v in decode] + reads)


def models_named(text: str) -> set[str]:
    """The models a line speaks of, by their short names: "Mistral 5 Nano (MXFP4)" and a path to its pack are "mistral"."""
    names = {re.sub(r"[ _-]", "", m.group(0).lower()) for m in SHORT_MODEL_RE.finditer(clip(text))}
    return {{"glimmer": "muse", "nemotron": "cascade"}.get(name, name) for name in names}


def releases_named(text: str) -> set[str]:
    """The Emerald releases a line speaks of, "1.3" and "0.5.67" alike."""
    return {m.group(1).lower() for m in VERSION_IN_TEXT_RE.finditer(OTHER_VERSION_RE.sub(" ", clip(text)))}


def is_whole(releases: set[str]) -> bool:
    """Whether one of them has all three parts."""
    return any(r.count(".") > 1 for r in releases)


def commits_named(text: str) -> set[str]:
    return {m.group(0).lower() for m in COMMIT_IN_TEXT_RE.finditer(clip(text))}


class BenchTable(NamedTuple):
    """A table of basalt-bench: its t/s column, and what the lines above it name."""
    figures: dict[str | int, int]
    models: set[str]
    abliterated: bool
    releases: set[str]       # of the nearest line with a whole release number, else with any number like one
    commits: set[str]
    all_releases: set[str]   # of every line above it


def bench_tables(body: str) -> list[BenchTable]:
    """The tables of basalt-bench in a post, in its order. A line of text, the head of a table or a test that stands there already
    begins a new one. What a table is called comes from the text above it, up to the table before or the head of the field: for
    the model, the release and the commit the nearest line that names one. Tables without text between them share theirs. A size, a
    time or a temperature ("36.5 GiB", "1.3 s") looks like a short release number, so it never replaces a whole one."""
    tables: list[BenchTable] = []
    models, abliterated, releases, commits, seen = set(), False, set(), set(), set()
    figures: dict[str | int, int] | None = None   # of the table the lines belong to
    for raw in (body or "").splitlines():
        line = re.sub(r"\s+", " ", clip(raw)).strip()
        match = BENCH_LINE_RE.match(line)
        if match:
            name, speed = match.group(1) or int(match.group(2)), int(match.group(3))
            if 0 < speed < (MAX_DECODE_TPS if match.group(1) else MAX_PREFILL_TPS) and name != 0:
                if figures is None or name in figures:
                    figures = {}
                    tables.append(BenchTable(figures, models, abliterated, releases, commits, seen))
                figures[name] = speed
        elif re.match(r"\| ?test\b", line):
            figures = None
        elif line and not line.startswith("|"):
            if figures is not None or line.startswith("### "):
                models, abliterated, releases, commits, seen, figures = set(), False, set(), set(), set(), None
            here, variant = models_named(line), bool(VARIANT_RE.search(line))
            if here or variant:
                models, abliterated = here or models, variant
            numbers = releases_named(line)
            if numbers and (is_whole(numbers) or not is_whole(releases)):
                releases = numbers
            seen, commits = seen | numbers, commits_named(line) or commits
    return tables


def is_typed_build(table: BenchTable, typed_build: str) -> bool | None:
    """True when the lines above a table name the typed release or commit, False when they name only another release, None when they do
    not say. A short "1.3" can be any number, so it only counts for a table; and the commit in a bench can be older than its build."""
    typed = releases_named(typed_build)
    if any(a == b or a.startswith(b + ".") or b.startswith(a + ".") for a in table.releases for b in typed) \
            or any(a.startswith(b) or b.startswith(a) for a in table.commits for b in commits_named(typed_build)):
        return True
    return False if typed and is_whole(table.releases) and not typed & table.all_releases else None


def typed_table(tables: list[BenchTable], typed_model: str, typed_build: str) -> BenchTable | None:
    """The one of several tables that belongs to the form: those of another model, variant or release are out, and of the rest the
    one whose lines name the typed ones counts. None when tables with different figures are left."""
    typed, abliterated = models_named(typed_model), bool(VARIANT_RE.search(clip(typed_model)))
    if len(typed) > 1:
        return None
    left = [t for t in tables if t.models <= typed and is_typed_build(t, typed_build) is not False
            and (t.abliterated == abliterated or not (t.models or t.abliterated))]
    signs = [((t.models or t.abliterated) and t.abliterated == abliterated, is_typed_build(t, typed_build)) for t in left]
    told = [any(column) for column in zip(*signs)]    # with one table named for the model and another for the release none has both
    left = [t for t, sign in zip(left, signs) if all(s or not needed for s, needed in zip(sign, told))]
    return left[0] if left and all(t.figures == left[0].figures for t in left) else None


def bench_table_speeds(body: str, typed_model: str, typed_build: str) -> str:
    """The speeds of the table basalt-bench prints, "" without one. Of several tables the one of the typed model and build counts;
    when the lines above them do not tell which one that is, none does. Figures of two tables are never mixed."""
    tables = bench_tables(body)
    table = tables[0] if len(tables) == 1 else typed_table(tables, typed_model, typed_build)
    if table is None:
        return ""
    figures = table.figures
    decode = [(t, str(figures[t])) for t in ("conv", "struct", "prose") if t in figures]
    depths = sorted(d for d in figures if isinstance(d, int))[:3]
    return speeds_text(decode, [(f"{d // 1024:,}K" if d % 1024 == 0 else f"{d:,}", figures[d]) for d in depths])


def summarize_community_json(obj: dict) -> tuple[str, str, str, str, str]:
    """Returns (date, hardware, build, model, results) from a basalt-bench --community JSON dict."""
    ver = _text(obj.get("engine_version")).removeprefix("v")
    commit = _text(obj.get("commit"))
    # engine_version is Basalt's: say so. Rows from before emerald_version name no Emerald release; a typed build field can.
    build = row_release(obj) or (f"Basalt {ver}" if RELEASE_RE.match(ver) else commit[:7] if COMMIT_RE.match(commit) else "")

    # All three decode fixtures of the preset, then both prefills, in the order the bench prints them.
    decode = [(t, _number(obj.get(f"decode_{t}_tps"))) for t in ("conv", "struct", "prose")]
    decode = [(t, f"{v:.1f}") for t, v in decode if v is not None] or [("decode", f"{_number(obj.get('decode_tps')):.1f}")]
    p16, p64 = _number(obj.get("prefill_16k_tps")), _number(obj.get("prefill_64k_tps"))
    prefill = [(length, v) for length, v in (("16K", p16), ("64K", p64)) if v is not None]
    return _text(obj.get("date")), row_hardware(obj), build, _text(obj.get("model")), speeds_text(decode, prefill)


def combine_model_and_build(model_raw: str, build_raw: str) -> str:
    """Joins model and build as "model (build)": the build is cut to 20 and loses its asides (commit), the whole cell stays within 64."""
    build_plain = SEMVER_PREFIX_RE.sub(r"\1", _clean_cell(PAREN_ASIDE_RE.sub("", build_raw).strip() or build_raw, max_len=20))
    # Reserve the build's share using unescaped visible lengths so HTML/Markdown escapes never shrink model_cap below 1.
    model_cap = max(1, MODEL_CELL_MAX - (len(build_plain) + 3 if build_plain else 0))
    model_plain = _clean_cell(drop_asides_if_long(model_raw, model_cap), max_len=model_cap)
    if not model_plain:
        return ""
    if not build_plain or build_plain.lower() in model_plain.lower():
        return _escape_cell(model_plain)
    # Escape each part once after shortening so entities and delimiters are never split or escaped twice.
    return f"{_escape_cell(model_plain)} ({_escape_cell(build_plain)})"


def strip_trailing_unit(speed_text: str) -> str:
    """Removes redundant 'tok/s' clutter inside cells since the column header specifies (tok/s)."""
    s = re.sub(r"\s*tok/s\b", "", clip(speed_text), flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip(" ,;")


def author_of(node: dict) -> str:
    login = str((node.get("author") or {}).get("login") or "ghost").strip()
    return login if LOGIN_RE.match(login) else "ghost"


def source_link(node: dict, number: int) -> str:
    url = str(node.get("url") or "").strip()
    return f"[#{number}]({url if GITHUB_URL_RE.match(url) else f'https://github.com/BenGoldfeder17/Emerald/discussions/{number}'})"


def last_day(node: dict) -> str:
    """The day a post got its present text."""
    return str(node.get("lastEditedAt") or node.get("createdAt") or "")[:10]


def names_same_model(typed: str, model: str) -> bool:
    """True when the typed model field names the row's model: "jesdga/Qwen4-35B-A3B-Basalt NVFP4" and "Qwen4" do Qwen4-35B-A3B."""
    a, b = (re.sub(r"[^a-z0-9]", "", clip(x).lower()) for x in (typed, model))
    return b in a or (len(a) >= 4 and a in b)


def make_line(post: dict, number: int, ident: str, date: str, hardware: str, model: str, build: str, results: str) -> dict:
    """The table line of a post; its cells are plain text already or are made so here."""
    author = author_of(post)
    return {
        "id": ident,
        "discussion_number": number,
        "date": date if is_day(date) else "1970-01-01",
        "posted_at": str(post.get("createdAt") or ""),
        "sort_order": 1000 + number,
        "author": author.lower(),
        "author_md": f"[@{author}](https://github.com/{author})",
        # 72 keeps "machine, chip, memory (GPU share)", the field the form asks for; 100 keeps every figure of the posts so far.
        "hardware": sanitize_cell(hardware, max_len=HARDWARE_CELL_MAX) or "not named",
        "model": combine_model_and_build(model, build),
        "results": sanitize_cell(strip_trailing_unit(results), max_len=RESULTS_CELL_MAX),
        "source_markdown": source_link(post, number),
    }


def newest_first(line: dict) -> tuple:
    """Sort key, for reverse=True: the day of the run, then when it was posted."""
    return line["date"], line["posted_at"], line["sort_order"]


def is_benchmark_thread(node: dict) -> bool:
    """True for a discussion in the Benchmarks category or with the label, which only maintainers can set."""
    names = {str((node.get("category") or {}).get("slug") or "").lower()}
    names |= {str(x.get("name") or "").lower() for x in ((node.get("labels") or {}).get("nodes")) or [] if isinstance(x, dict)}
    return bool(names & {"benchmark", "benchmarks"})


def thread_posts(node: dict) -> list[dict]:
    """The opening post followed by every non-minimized comment and reply of a discussion, in thread order."""
    posts: list[dict] = [node]
    for top in ((node.get("comments") or {}).get("nodes")) or []:
        if isinstance(top, dict):
            posts += [x for x in (top, *(((top.get("replies") or {}).get("nodes")) or [])) if isinstance(x, dict) and not x.get("isMinimized")]
    return posts


def build_held_since(nodes: list[dict]) -> dict[tuple, dict[str, tuple[str, int, int]]]:
    """Maps each community row's figures to {author_lower: (since_timestamp, discussion_number, place)} across all benchmark threads."""
    held_since: dict[tuple, dict[str, tuple[str, int, int]]] = {}
    for node in nodes:
        if not isinstance(node, dict) or not is_benchmark_thread(node):
            continue
        try:
            number = int(node.get("number") or 0)
        except (TypeError, ValueError):
            continue
        for place, post in enumerate(thread_posts(node)):
            since = (str(post.get("lastEditedAt") or post.get("createdAt") or ""), number, place)
            who = author_of(post).lower()
            for row in community_rows(str(post.get("body") or "")):
                holders = held_since.setdefault(row_figures(row), {})
                holders[who] = min(since, holders.get(who, since))
    return held_since


def parse_opening_post(node: dict, held_since: dict[tuple, dict[str, tuple[str, int, int]]] | None = None) -> list[dict]:
    """The lines of a discussion's opening post: one for each model it holds a community row of, else one for the form's model
    when the form or a pasted bench table has figures. A question gives none, and neither does a post whose rows are all copies."""
    number = int(node.get("number") or 0)
    body = str(node.get("body") or "")
    created_at = str(node.get("createdAt") or "")[:10]
    posted = last_day(node)
    sections = parse_sections(body)
    author = author_of(node).lower()
    written = (str(node.get("createdAt") or ""), number, 0)
    written_rows = raw_rows = community_rows(body)
    if held_since is not None:
        raw_rows = [
            row for row in raw_rows
            if not any(since < written for who, since in held_since.get(row_figures(row), {}).items() if who != author)
        ]
    if written_rows and not raw_rows:   # a wholly copied post: its typed speeds and tables are the other person's too
        # an honest post that only pastes a row to compare ends here too: the maintainer who started the sync has to hear of it
        print(f"sync_benchmarks: warning: discussion #{number}: the opening post gives no line, every COMMUNITY ROW in it is a copy "
              "of somebody else's (a row pasted to compare needs \"> \" in front of its lines)", file=sys.stderr)
        return []
    rows = newest_rows(raw_rows, posted)

    hardware = pick_section(sections, ("hardware & gpu share", "hardware", "setup", "machine", "device"))
    typed_build = pick_section(sections, ("emerald build", "build", "version", "commit"))
    typed_model = pick_section(sections, ("model & pack", "model", "pack"))
    typed_results = pick_section(sections, ("headline results", "results", "speeds", "performance", "throughput"))
    typed_date = pick_section(sections, ("measured date", "date")).strip()

    # Never allow a self-reported date past createdAt to pin a thread above newer runs.
    form_date = min(typed_date, created_at) if is_day(typed_date) and is_day(created_at) else created_at
    if not rows:
        # Always require a recognizable speed metric beside a number in visible typed results; otherwise fall back to a pasted bench table.
        visible_typed = _clean_cell(typed_results, max_len=RESULTS_CELL_MAX)
        speaks = TYPED_SPEED_RE.search(visible_typed) or (not bench_tables(body) and FORM_SPEED_RE.search(visible_typed))
        if typed_results.lstrip("` ").startswith(("|", "basalt-bench")) or not speaks:
            typed_results = bench_table_speeds(body, typed_model, typed_build)
        line = make_line(node, number, f"discussion-{number}", form_date, hardware, typed_model, typed_build, typed_results)
        return [line] if line["results"] and sanitize_cell(typed_model) else []

    lines = []
    named = [r for r in rows if names_same_model(typed_model, _text(r.get("model")))]
    for k, row in enumerate(rows):
        # The speeds are the newest row's, so the model and the release must be its own too: the typed fields of an old post may
        # describe an earlier run. They stay where they agree with the row and say more. The machine is the post's.
        _, row_gpus, build, model, results = summarize_community_json(row)
        if row in named:
            if typed_build and not (row_release(row) and build not in typed_build):
                build = typed_build
            if len(named) == 1:
                model = typed_model
        ident = f"discussion-{number}" + (f"-model-{k + 1}" if k else "")   # main() lets the first line replace a baseline entry
        lines.append(make_line(node, number, ident, row_date(row, posted) or form_date, hardware or row_gpus, model, build, results))
    return lines


def parse_replies(node: dict, held_since: dict[tuple, dict[str, tuple[str, int, int]]] | None = None) -> list[dict]:
    """The lines of the replies (and the answers to them): one for each model of a reply that holds community rows. Replies the
    maintainers hid do not count. parse_discussion() applies the limits.

    A row somebody else held before the reply was written is a copy and gives no line, across any discussion or thread position. An edit
    can have brought a row into an old post, and GitHub does not say what it changed: when only the edit makes the order unclear
    both keep their line, so that no copy costs its author one. Of a row a person posted twice the first in the thread counts."""
    number = int(node.get("number") or 0)
    posts = thread_posts(node)
    rows_of = [[(row_figures(row), row) for row in community_rows(str(post.get("body") or ""))] for post in posts]
    if held_since is None:
        held_since = build_held_since([node])

    repeated = {(author_of(node).lower(), figures) for figures, _ in rows_of[0]}
    lines: list[dict] = []
    for place, (post, rows) in enumerate(zip(posts[1:], rows_of[1:]), 1):
        author, written, posted = author_of(post).lower(), (str(post.get("createdAt") or ""), number, place), last_day(post)
        own = [row for figures, row in rows if (author, figures) not in repeated
               and not any(since < written for who, since in held_since.get(figures, {}).items() if who != author)]
        repeated |= {(author, figures) for figures, _ in rows}
        for row in newest_rows(own, posted):
            _, hardware, build, model, results = summarize_community_json(row)
            lines.append(make_line(post, number, f"discussion-{number}-reply-{len(lines) + 1}", row_date(row, posted) or posted,
                                   hardware, model, build, results))
    return lines


def parse_discussion(node: dict, held_since: dict[tuple, dict[str, tuple[str, int, int]]] | None = None) -> list[dict]:
    """Every line a discussion gives the table: its opening post's, then its replies'. One person gets at most MAX_AUTHOR_ROWS and
    all replies MAX_REPLY_ROWS, the newest ones; the first line of the opening post always stays."""
    if not isinstance(node, dict) or not is_benchmark_thread(node):
        return []
    if held_since is None:
        held_since = build_held_since([node])
    opening, replies = parse_opening_post(node, held_since=held_since), parse_replies(node, held_since=held_since)
    # of lines with one date and time the later one in the thread is the newer
    newest = sorted(reversed(opening[1:] + replies), key=newest_first, reverse=True)
    reply_ids = {r["id"] for r in replies}
    kept: set[str] = set()
    of_author: Counter = Counter()
    for line in opening[:1] + newest:
        if of_author[line["author"]] < MAX_AUTHOR_ROWS and (line["id"] not in reply_ids or len(kept & reply_ids) < MAX_REPLY_ROWS):
            kept.add(line["id"])
            of_author[line["author"]] += 1
    return [line for line in opening + replies if line["id"] in kept]


def front_page(lines: list[dict], limit: int) -> list[dict]:
    """The first lines for README.md, at most README_AUTHOR_ROWS of one person's posts. Baseline entries have no author to count."""
    out: list[dict] = []
    of_author: Counter = Counter()
    for line in lines:
        author = line.get("author")
        if len(out) >= limit or (author and of_author[author] >= README_AUTHOR_ROWS):
            continue
        of_author[author] += 1
        out.append(line)
    return out


def graphql(token: str, query: str, variables: dict) -> dict:
    req = urllib.request.Request(
        "https://api.github.com/graphql",
        data=json.dumps({"query": query, "variables": variables}).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/vnd.github+json",
            "User-Agent": "emerald-benchmark-sync",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    if "errors" in raw:
        raise RuntimeError(f"GraphQL error: {raw['errors']}")
    return raw.get("data") or {}


def fetch_discussions_graphql(repo: str, token: str) -> list[dict]:
    """Every discussion of the repository, those that count as benchmarks with all their comments and the answers to them. Raises
    rather than leave something out: a table rebuilt from half an answer would lose lines."""
    owner, name = repo.split("/", 1)
    requests = 0

    def every_page(query: str, variables: dict, *path: str) -> list[dict]:
        nonlocal requests
        nodes: list[dict] = []
        after = None
        while True:
            requests += 1
            if requests > MAX_REQUESTS:
                raise RuntimeError(f"the discussions take more than {MAX_REQUESTS} requests (MAX_REQUESTS in tools/sync_benchmarks.py)")
            page = graphql(token, query, {**variables, "after": after})
            for key in path:
                page = page.get(key) or {}
            info = page.get("pageInfo") or {}
            if not isinstance(page.get("nodes"), list) or (info.get("hasNextPage") and info.get("endCursor") in (None, after)):
                raise RuntimeError(f"GitHub's answer holds no complete list of {path[-1]}")
            nodes += [x for x in page["nodes"] if isinstance(x, dict)]
            if not info.get("hasNextPage"):
                return nodes
            after = info["endCursor"]

    discussions = every_page(DISCUSSIONS_QUERY, {"owner": owner, "name": name}, "repository", "discussions")
    for node in discussions:
        if not is_benchmark_thread(node) or not (node.get("comments") or {}).get("totalCount"):
            continue
        node["comments"] = {"nodes": every_page(COMMENTS_QUERY, {"id": node["id"]}, "node", "comments")}
        for comment in node["comments"]["nodes"]:
            if ((comment.get("replies") or {}).get("pageInfo") or {}).get("hasNextPage"):
                comment["replies"] = {"nodes": every_page(REPLIES_QUERY, {"id": comment["id"]}, "node", "replies")}
    return discussions


def render_table(rows: list[dict]) -> str:
    lines = [
        "| Date | By | Hardware | Model | Speed (tok/s) | Run |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['date']} | {r['author_md']} | {r['hardware']} | {r['model']} | {r['results']} | {r['source_markdown']} |"
        )
    return "\n".join(lines)


def replace_between_markers(text: str, replacement_block: str, path_label: str) -> str:
    start_idx = text.find(START_MARKER)
    end_idx = text.find(END_MARKER)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        raise RuntimeError(f"{path_label}: missing {START_MARKER} ... {END_MARKER} markers")
    before = text[: start_idx + len(START_MARKER)]
    after = text[end_idx:]
    return f"{before}\n{replacement_block}\n{after}"


def load_baselines(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = data.get("entries") or []
    rows: list[dict] = []
    for item in entries:
        disc_num = item.get("discussion_number")
        login = str(item["author"]).strip()
        author_url = str(item.get("author_url") or f"https://github.com/{login}")
        rows.append(
            {
                "id": str(item["id"]),
                "discussion_number": disc_num if isinstance(disc_num, int) else None,
                "date": str(item["date"]),
                "posted_at": "",
                "sort_order": int(item.get("sort_order", 0)),
                "author_md": f"[@{login}]({author_url})",
                "hardware": sanitize_cell(str(item["hardware"]), max_len=HARDWARE_CELL_MAX),
                "model": sanitize_cell(str(item["model"]), max_len=MODEL_CELL_MAX),
                "results": sanitize_cell(str(item["results"]), max_len=RESULTS_CELL_MAX),
                "source_markdown": str(item["source_markdown"]),
            }
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "BenGoldfeder17/Emerald"))
    ap.add_argument("--discussions-json", type=Path, help="Read GraphQL discussions response from a local JSON file")
    ap.add_argument("--offline", action="store_true", help="Use baseline entries only without querying GitHub")
    ap.add_argument("--require-api", action="store_true", help="Fail if GITHUB_TOKEN is missing or GraphQL fails")
    ap.add_argument("--readme-limit", type=int, default=8, help="Maximum recent rows shown on README.md")
    ap.add_argument("--check", action="store_true", help="Exit non-zero if README.md or BENCHMARKS.md would change")
    args = ap.parse_args()

    root: Path = args.root.resolve()
    baselines_path = root / "docs" / "community" / "emerald-baselines.json"
    readme_path = root / "README.md"
    benchmarks_path = root / "BENCHMARKS.md"

    baseline_rows = load_baselines(baselines_path)
    discussion_nodes: list[dict] = []

    if args.discussions_json:
        raw = json.loads(args.discussions_json.read_text(encoding="utf-8"))
        discussion_nodes = (
            (((raw.get("data") or {}).get("repository") or {}).get("discussions") or {}).get("nodes")
            or raw.get("nodes")
            or []
        )
    elif not args.offline:
        token = os.environ.get("GITHUB_TOKEN", "").strip()
        if token:
            try:
                discussion_nodes = fetch_discussions_graphql(args.repo, token)
            except (urllib.error.URLError, RuntimeError, TimeoutError, ValueError) as exc:
                if args.require_api:
                    sys.exit(f"sync_benchmarks: GitHub API query failed: {exc}")
                print(f"sync_benchmarks: warning: GitHub API unavailable ({exc}); using baselines", file=sys.stderr)
        elif args.require_api:
            sys.exit("sync_benchmarks: --require-api set but GITHUB_TOKEN is empty")

    live_rows: list[dict] = []
    seen_discussion_numbers: set[int] = set()
    global_held_since = build_held_since(discussion_nodes)
    for node in discussion_nodes:
        try:
            parsed = parse_discussion(node, held_since=global_held_since)
        except Exception as exc:   # one post must not keep every other out of the table
            print(f"sync_benchmarks: warning: a discussion was left out: {type(exc).__name__}: {str(exc)[:200]}", file=sys.stderr)
            continue
        live_rows += parsed
        # a baseline entry stands in for an opening post only
        seen_discussion_numbers.update(r["discussion_number"] for r in parsed if r["id"] == f"discussion-{r['discussion_number']}")

    merged: list[dict] = list(live_rows)
    for row in baseline_rows:
        if row["discussion_number"] is not None and row["discussion_number"] in seen_discussion_numbers:
            continue
        merged.append(row)

    merged.sort(key=newest_first, reverse=True)

    readme_rows = front_page(merged, args.readme_limit)
    readme_table = render_table(readme_rows)
    full_table = render_table(merged)

    readme_orig = readme_path.read_text(encoding="utf-8")
    readme_next = replace_between_markers(readme_orig, readme_table, "README.md")

    bench_orig = benchmarks_path.read_text(encoding="utf-8")
    bench_next = replace_between_markers(bench_orig, full_table, "BENCHMARKS.md")

    if args.check:
        if readme_next != readme_orig or bench_next != bench_orig:
            sys.exit("sync_benchmarks: README.md or BENCHMARKS.md is out of date")
        return 0

    if readme_next != readme_orig:
        readme_path.write_text(readme_next, encoding="utf-8", newline="\n")
    if bench_next != bench_orig:
        benchmarks_path.write_text(bench_next, encoding="utf-8", newline="\n")

    print(
        f"sync_benchmarks: {len(merged)} total row(s) ({len(live_rows)} from Discussions), "
        f"showing {len(readme_rows)} on README.md"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
