#!/usr/bin/env python3
"""Syncs benchmark discussions from GitHub Discussions into README.md and BENCHMARKS.md.

Reads verified baseline entries from docs/community/emerald-baselines.json, merges any
benchmark threads from GitHub Discussions (matched by the `benchmarks` category slug,
a `[Benchmark]` title prefix, the `benchmark` label, filled benchmark form fields,
or an embedded `basalt-bench --community` JSON block), and rewrites the Markdown tables
between <!-- BENCHMARKS:START --> and <!-- BENCHMARKS:END -->. A reply that holds a
community row gets a line of its own; in a post with several rows the newest counts,
and a row's speeds come before the typed ones.

The posts are text from strangers: every cell goes through sanitize_cell, every field is
clipped before a regular expression sees it, and a post that cannot be read is left out.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

START_MARKER = "<!-- BENCHMARKS:START -->"
END_MARKER = "<!-- BENCHMARKS:END -->"

GRAPHQL_QUERY = """
query($owner: String!, $name: String!) {
  repository(owner: $owner, name: $name) {
    discussions(first: 100, orderBy: {field: CREATED_AT, direction: DESC}) {
      nodes {
        number
        title
        url
        createdAt
        lastEditedAt
        body
        author {
          login
        }
        comments(last: 50) {
          nodes {
            ...post
            replies(last: 20) {
              nodes {
                ...post
              }
            }
          }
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
fragment post on DiscussionComment {
  url
  createdAt
  lastEditedAt
  isMinimized
  body
  author {
    login
  }
}
""".strip()

BIDI_CHARS = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]")   # and zero-width ones
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MD_IMAGE = re.compile(r"!\[(?:\\.|[^\]])*\]\([^)]*\)")
MD_LINK = re.compile(r"\[(?:\\.|[^\]])+\]\([^)]*\)")
BARE_URL = re.compile(r"(?:(?:https?|ftp)://|//\S|www\.|mailto:|xmpp:)\S*", re.IGNORECASE)   # what the page would autolink
EMAIL_ADDR = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
JSON_START = re.compile(r'\{\s*"')
JSON_ON_FENCE_LINE = re.compile(r"```(?:json)?\s*\{", re.IGNORECASE)
MAX_JSON_PROBES = 200
MAX_REPLY_ROWS = 20
FIELD_MAX = 600          # characters of a field that are looked at: the patterns below take quadratic time on a hostile one
SECTION_HEADING = re.compile(r"^###[ \t]+(\S.*)$", re.MULTILINE)
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
RELEASE_RE = re.compile(r"^v?\d{1,4}\.\d{1,4}(?:\.\d{1,4})?(?:[-+][\w.]{1,12})?$", re.ASCII)
GITHUB_URL_RE = re.compile(r"^https://github\.com/[\w./#-]+$", re.ASCII)
LOGIN_RE = re.compile(r"^[A-Za-z0-9-]+(?:\[bot\])?$")
TITLE_PREFIX_RE = re.compile(r"^\s*(?:\[benchmarks?\]|benchmarks?\s*:)\s*", re.IGNORECASE)
SEMVER_PREFIX_RE = re.compile(r"^v(\d+\.\d+(?:\.\d+)?)\b")
PAREN_ASIDE_RE = re.compile(r"\s*\([^()]*\)")
HARDWARE_CELL_MAX = 72   # "ASUS ProArt P16 H7606, RTX Spark N1X, 128 GB (96 GB GPU share)" is 66
MODEL_CELL_MAX = 64      # model and "(build)" together
RESULTS_CELL_MAX = 100


def clip(text: str) -> str:
    return text[:FIELD_MAX]


def shorten(s: str, max_len: int) -> str:
    """Cuts s to at most max_len characters at a space, before any parenthesis the cut would leave open, with an ellipsis."""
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


def sanitize_cell(text: str, max_len: int = 85) -> str:
    """Returns plain, single-line cell text with uniform typography and escaped delimiters."""
    if not text:
        return ""
    s = clip(text).strip()
    if s.lower() in {"_no response_", "no response", "n/a", "-"}:
        return ""
    s = BIDI_CHARS.sub("", s)
    s = CONTROL_CHARS.sub(" ", s)
    s = s.replace("<!--", "").replace("-->", "")
    s = MD_IMAGE.sub("", s)
    s = MD_LINK.sub("", s)
    # Strip links and addresses, then residual Markdown link/image delimiters and code/bold markers. Taking a marker out can join a
    # link that was cut in two ("www`.example"), so again until nothing changes; each round only shortens the text. A backslash
    # would undo the escape of a pipe behind it and open another column.
    before = None
    while s != before:
        before = s
        s = EMAIL_ADDR.sub("", BARE_URL.sub("", s))
        s = re.sub(r"[\[\]!@`\\]|\*\*|__|<!--|-->", "", s)
    # Shorten before HTML-escaping so entities (&amp;, &lt;, &gt;) are never sliced in half and max_len counts visible chars.
    s = shorten(re.sub(r"\s+", " ", s).strip(), max_len)
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = s.replace("|", r"\|")
    return s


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


def _text(val) -> str:
    """The text a row's field holds, "" for anything but a string."""
    return clip(val).strip() if isinstance(val, str) else ""


def is_community_row(obj) -> bool:
    return isinstance(obj, dict) and bool(_text(obj.get("model"))) and _number(obj.get("decode_tps")) is not None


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


def row_date(obj: dict, posted: str) -> str:
    """A row's own date, never past the day it was posted, so that no claimed date pins a row above newer ones; "" without one."""
    date = _text(obj.get("date"))
    if not DATE_RE.match(date):
        return ""
    return min(date, posted) if DATE_RE.match(posted) else date


def newest_row(rows: list[dict], posted: str) -> dict | None:
    """The row with the latest date; of several from one day the last one in the post."""
    return max(enumerate(rows), key=lambda x: (row_date(x[1], posted), x[0]))[1] if rows else None


def row_figures(obj: dict) -> tuple:
    """What makes two rows the same run: a row copied into a later reply is not a second one."""
    gpus = obj.get("gpus") if isinstance(obj.get("gpus"), list) else []
    return (_text(obj.get("model")), _text(obj.get("date")), *(_number(g.get("vram_gib")) for g in gpus[:8] if isinstance(g, dict)),
            *(_number(obj.get(k)) for k in ("decode_tps", "decode_conv_tps", "decode_struct_tps", "decode_prose_tps",
                                            "prefill_16k_tps", "prefill_64k_tps")))


def row_release(obj: dict) -> str:
    """The Emerald release a row names; "" for a row from before that field."""
    release = _text(obj.get("emerald_version"))
    return release.removeprefix("v") if RELEASE_RE.match(release) else ""


def row_hardware(obj: dict) -> str:
    """The GPUs of a row with their memory, else the CPU."""
    ram = _number(obj.get("ram_gib"))
    parts = []
    for g in (obj["gpus"] if isinstance(obj.get("gpus"), list) else [])[:2]:
        name = _text(g.get("name")) if isinstance(g, dict) else ""
        if not name:
            continue
        vram = _number(g.get("vram_gib"))
        # Linux rows of an integrated GPU hold the machine's one memory in both fields, Emerald 1.2.0's Windows rows the sum of
        # the two parts; such a GPU has no PCIe link. That figure is not the GPU's own.
        kind = "shared memory" if vram == ram and "pcie" not in g else "GPU"
        size = f", {vram:.1f}".removesuffix(".0") + f" GiB {kind}" if vram is not None else ""
        parts.append((PAREN_ASIDE_RE.sub("", name).strip() or name) + size)
    return " + ".join(parts) or _text(obj.get("cpu")) or "Custom setup"


def summarize_community_json(obj: dict) -> tuple[str, str, str, str, str]:
    """Returns (date, hardware, build, model, results) from a basalt-bench --community JSON dict."""
    ver = SEMVER_PREFIX_RE.sub(r"\1", _text(obj.get("engine_version")))
    # engine_version is Basalt's: say so. Rows from before emerald_version name no Emerald release; a typed build field can.
    build = row_release(obj) or (f"Basalt {ver}" if ver else _text(obj.get("commit"))[:7])

    # All three decode fixtures of the preset, then both prefills, in the order the bench prints them.
    decode = [(t, _number(obj.get(f"decode_{t}_tps"))) for t in ("conv", "struct", "prose")]
    parts = [f"{v:.1f} {t}" for t, v in decode if v is not None]
    overall = _number(obj.get("decode_tps"))
    if not parts and overall is not None:
        parts.append(f"{overall:.1f} decode")
    p16, p64 = _number(obj.get("prefill_16k_tps")), _number(obj.get("prefill_64k_tps"))
    if p16 is not None:
        parts.append(f"{round(p16):,} prefill" + (f" at 16K, {round(p64):,} at 64K" if p64 is not None else ""))
    return _text(obj.get("date")), row_hardware(obj), build, _text(obj.get("model")) or "Unknown", ", ".join(parts)


def combine_model_and_build(model_raw: str, build_raw: str) -> str:
    """Joins model and build as "model (build)": the build is cut to 20 and loses its asides (commit), the whole cell stays within 64."""
    build = SEMVER_PREFIX_RE.sub(r"\1", sanitize_cell(PAREN_ASIDE_RE.sub("", build_raw).strip() or build_raw, max_len=20))
    # The build's share of the cell is reserved first, so the model can use the rest: 64 less " (" and ")".
    model_cap = MODEL_CELL_MAX - (len(build) + 3 if build else 0)
    model = sanitize_cell(drop_asides_if_long(model_raw, model_cap), max_len=model_cap)
    if not model:
        return build or "See run"
    if not build or build.lower() in model.lower():
        return model
    # Both parts are sanitized and cut already: a second pass would cut the build again and escape & and | twice.
    return f"{model} ({build})"


def strip_trailing_unit(speed_text: str) -> str:
    """Removes redundant 'tok/s' clutter inside cells since the column header specifies (tok/s)."""
    s = re.sub(r"\s*tok/s\b", "", clip(speed_text), flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip(" ,;")


def author_link(node: dict) -> str:
    login = str((node.get("author") or {}).get("login") or "ghost").strip()
    if not LOGIN_RE.match(login):
        login = "ghost"
    return f"[@{login}](https://github.com/{login})"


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


def parse_discussion_node(node: dict) -> dict | None:
    """Converts the opening post of a GraphQL Discussion node into a benchmark row dict, or None if it is not a benchmark."""
    if not isinstance(node, dict):
        return None
    number = int(node.get("number") or 0)
    title = clip(str(node.get("title") or "")).strip()
    body = str(node.get("body") or "")
    created_at = str(node.get("createdAt") or "")[:10]
    posted = last_day(node)

    cat = node.get("category") or {}
    cat_slug = str(cat.get("slug") or "").lower()
    labels_nodes = ((node.get("labels") or {}).get("nodes")) or []
    labels = {str(x.get("name") or "").lower() for x in labels_nodes if isinstance(x, dict)}

    sections = parse_sections(body)
    comm_json = newest_row(community_rows(body), posted)

    sec_hardware = pick_section(sections, ("hardware & gpu share", "hardware", "setup", "machine", "device"))
    sec_build = pick_section(sections, ("emerald build", "build", "version", "commit"))
    sec_model = pick_section(sections, ("model & pack", "model", "pack"))
    sec_results = pick_section(sections, ("headline results", "results", "speeds", "performance", "throughput"))
    sec_date = pick_section(sections, ("measured date", "date"))

    has_title_tag = bool(TITLE_PREFIX_RE.match(title))
    has_form_benchmark = bool(sec_model and sec_results)
    is_benchmark = (
        cat_slug in {"benchmark", "benchmarks"}
        or has_title_tag
        or "benchmark" in labels
        or "benchmarks" in labels
        or has_form_benchmark
        or comm_json is not None
    )
    if not is_benchmark:
        return None

    j_hw = j_res = own_date = ""
    if comm_json is not None:
        # The speeds are the newest row's, so the model and the release must be its own too: the typed fields of an old post may
        # describe an earlier run. They stay where they agree with the row and say more.
        _, j_hw, j_build, j_model, j_res = summarize_community_json(comm_json)
        own_date = row_date(comm_json, posted)
        same = names_same_model(sec_model, j_model)
        if not same:
            sec_model = j_model
        if not sec_build or not same or (row_release(comm_json) and j_build not in sec_build):
            sec_build = j_build

    clean_title = TITLE_PREFIX_RE.sub("", title).strip()
    # 72 keeps "machine, chip, memory (GPU share)", the field the form asks for; 100 keeps every figure of the posts so far.
    hardware = sanitize_cell(sec_hardware or j_hw or clean_title or "RTX Spark N1X", max_len=HARDWARE_CELL_MAX)
    raw_results = j_res or sec_results or first_meaningful_line(body) or clean_title

    date = own_date or created_at
    if not own_date and DATE_RE.match(sec_date.strip()):
        # Never allow a self-reported date past createdAt to pin a thread above newer runs.
        date = min(sec_date.strip(), created_at) if DATE_RE.match(created_at) else sec_date.strip()
    return {
        "id": f"discussion-{number}",
        "discussion_number": number,
        "date": date if DATE_RE.match(date) else "1970-01-01",
        "sort_order": 1000 + number,
        "author_md": author_link(node),
        "hardware": hardware,
        "model": combine_model_and_build(sec_model, sec_build),
        "results": sanitize_cell(strip_trailing_unit(raw_results), max_len=RESULTS_CELL_MAX),
        "source_markdown": source_link(node, number),
    }


def parse_replies(node: dict) -> list[dict]:
    """A line for the newest community row of every reply (and answer to a reply) that holds one. Replies the maintainers hid do
    not count, nor does a row the discussion already holds. The last MAX_REPLY_ROWS of a discussion are kept."""
    number = int(node.get("number") or 0)
    seen = {row_figures(r) for r in community_rows(str(node.get("body") or ""))}
    posts: list[dict] = []
    for top in ((node.get("comments") or {}).get("nodes")) or []:
        if isinstance(top, dict):
            posts += [top, *(x for x in ((top.get("replies") or {}).get("nodes")) or [] if isinstance(x, dict))]
    lines: list[dict] = []
    for post in posts:
        posted = last_day(post)
        row = None if post.get("isMinimized") else newest_row(community_rows(str(post.get("body") or "")), posted)
        if row is None or row_figures(row) in seen:
            continue
        seen.add(row_figures(row))
        _, hardware, build, model, results = summarize_community_json(row)
        date = row_date(row, posted) or posted
        lines.append(
            {
                "id": f"discussion-{number}-reply-{len(lines) + 1}",
                "discussion_number": number,
                "date": date if DATE_RE.match(date) else "1970-01-01",
                "sort_order": 1000 + number,
                "author_md": author_link(post),
                "hardware": sanitize_cell(hardware, max_len=HARDWARE_CELL_MAX),
                "model": combine_model_and_build(model, build),
                "results": sanitize_cell(results, max_len=RESULTS_CELL_MAX),
                "source_markdown": source_link(post, number),
            }
        )
    return lines[-MAX_REPLY_ROWS:]


def parse_discussion(node: dict) -> list[dict]:
    """Every line a discussion gives the table: its opening post's, when that is a benchmark, then its replies'."""
    if not isinstance(node, dict):
        return []
    opening = parse_discussion_node(node)
    return ([opening] if opening else []) + parse_replies(node)


def fetch_discussions_graphql(repo: str, token: str) -> list[dict]:
    owner, name = repo.split("/", 1)
    payload = json.dumps({"query": GRAPHQL_QUERY, "variables": {"owner": owner, "name": name}}).encode("utf-8")
    req = urllib.request.Request(
        "https://api.github.com/graphql",
        data=payload,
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
    return (((raw.get("data") or {}).get("repository") or {}).get("discussions") or {}).get("nodes") or []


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
    for node in discussion_nodes:
        try:
            parsed = parse_discussion(node)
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

    merged.sort(key=lambda r: (r["date"], r["sort_order"]), reverse=True)

    readme_table = render_table(merged[: args.readme_limit])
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
        f"showing {min(len(merged), args.readme_limit)} on README.md"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
