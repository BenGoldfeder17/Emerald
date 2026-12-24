#!/usr/bin/env python3
"""Syncs benchmark discussions from GitHub Discussions into README.md and BENCHMARKS.md.

Reads verified baseline entries from docs/community/emerald-baselines.json, merges any
benchmark threads from GitHub Discussions (matched by the `benchmarks` category slug,
a `[Benchmark]` title prefix, the `benchmark` label, filled benchmark form fields,
or an embedded `basalt-bench --community` JSON block), and rewrites the Markdown tables
between <!-- BENCHMARKS:START --> and <!-- BENCHMARKS:END -->.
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
        body
        author {
          login
          url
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

BIDI_CHARS = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]")
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MD_IMAGE = re.compile(r"!\[(?:\\.|[^\]])*\]\([^)]*\)")
MD_LINK = re.compile(r"\[(?:\\.|[^\]])+\]\([^)]*\)")
BARE_URL = re.compile(r"(?:(?:https?|ftp)://|//\S|www\.|mailto:|xmpp:)\S*", re.IGNORECASE)   # what the page would autolink
EMAIL_ADDR = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
FENCED_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
MAX_JSON_PROBES = 20
SECTION_HEADING = re.compile(r"^###\s+(.+?)\s*$", re.MULTILINE)
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
LOGIN_RE = re.compile(r"^[A-Za-z0-9-]+(?:\[bot\])?$")
TITLE_PREFIX_RE = re.compile(r"^\s*(?:\[benchmarks?\]|benchmarks?\s*:)\s*", re.IGNORECASE)
SEMVER_PREFIX_RE = re.compile(r"^v(\d+\.\d+(?:\.\d+)?)\b")
PAREN_ASIDE_RE = re.compile(r"\s*\([^()]*\)")
HARDWARE_CELL_MAX = 72   # "ASUS ProArt P16 H7606, RTX Spark N1X, 128 GB (96 GB GPU share)" is 66
MODEL_CELL_MAX = 64      # model and "(build)" together
RESULTS_CELL_MAX = 100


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
    if len(text.strip()) <= max_len:
        return text
    stripped = PAREN_ASIDE_RE.sub("", text).strip()
    return stripped or text


def sanitize_cell(text: str, max_len: int = 85) -> str:
    """Returns plain, single-line cell text with uniform typography and escaped delimiters."""
    if not text:
        return ""
    s = text.strip()
    if s.lower() in {"_no response_", "no response", "n/a", "-"}:
        return ""
    s = BIDI_CHARS.sub("", s)
    s = CONTROL_CHARS.sub(" ", s)
    s = s.replace("<!--", "").replace("-->", "")
    s = MD_IMAGE.sub("", s)
    s = MD_LINK.sub("", s)
    s = BARE_URL.sub("", s)
    s = EMAIL_ADDR.sub("", s)
    # Strip any residual Markdown link/image delimiters and inline code/bold markers.
    s = re.sub(r"[\[\]!@]", "", s)
    s = s.replace("`", "").replace("**", "").replace("__", "")
    # Shorten before HTML-escaping so entities (&amp;, &lt;, &gt;) are never sliced in half and max_len counts visible chars.
    s = shorten(re.sub(r"\s+", " ", s).strip(), max_len)
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = s.replace("|", r"\|")
    return s


def first_meaningful_line(section_body: str) -> str:
    """Extracts the first non-empty summary paragraph/line from a form section."""
    cleaned = FENCED_BLOCK.sub("", section_body).strip()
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
        lines.append(line)
        if len(" ".join(lines)) >= 140:
            break
    return " ".join(lines)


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


def _safe_float(val) -> float | None:
    try:
        num = float(val)
    except (ValueError, TypeError, OverflowError):
        return None
    return num if math.isfinite(num) else None


def parse_community_json(body: str) -> dict | None:
    """Extracts an embedded `basalt-bench --community` JSON object (fenced or unfenced) if present."""
    text = body or ""
    for match in FENCED_BLOCK.finditer(text):
        try:
            obj = json.loads(match.group(1))
        except (json.JSONDecodeError, ValueError, RecursionError, TypeError):
            continue
        if isinstance(obj, dict) and "model" in obj and "decode_tps" in obj:
            return obj
    decoder = json.JSONDecoder()
    pos = 0
    probes = 0
    while probes < MAX_JSON_PROBES:
        idx = text.find("{", pos)
        if idx < 0:
            break
        probes += 1
        try:
            obj, end = decoder.raw_decode(text, idx)
        except (json.JSONDecodeError, ValueError, RecursionError, TypeError):
            pos = idx + 1
            continue
        if isinstance(obj, dict) and "model" in obj and "decode_tps" in obj:
            return obj
        pos = end
    return None


def summarize_community_json(obj: dict) -> tuple[str, str, str, str, str]:
    """Returns (date, hardware, build, model, results) from a basalt-bench --community JSON dict."""
    date = str(obj.get("date") or "")
    gpus = obj.get("gpus") if isinstance(obj.get("gpus"), list) else []
    gpu_parts = []
    for g in gpus[:2]:
        if isinstance(g, dict) and g.get("name"):
            vram = f", {g['vram_gib']} GiB GPU" if g.get("vram_gib") else ""
            gpu_parts.append(f"{g['name']}{vram}")
    if gpu_parts:
        hardware = " + ".join(gpu_parts)
    elif obj.get("cpu"):
        hardware = str(obj["cpu"])
    else:
        hardware = "Custom setup"

    ver = SEMVER_PREFIX_RE.sub(r"\1", str(obj.get("engine_version") or "").strip())
    commit = str(obj.get("commit") or "").strip()[:7]
    # The bench records Basalt's version, not Emerald's: say so, since only a typed build field can name the Emerald release.
    build = f"Basalt {ver}" if ver else commit

    model = str(obj.get("model") or "Unknown")

    # All three decode fixtures of the preset, then both prefills, in the order the bench prints them.
    parts = [f"{obj[f'decode_{t}_tps']} {t}" for t in ("conv", "struct", "prose") if _safe_float(obj.get(f"decode_{t}_tps")) is not None]
    if not parts and _safe_float(obj.get("decode_tps")) is not None:
        parts.append(f"{obj['decode_tps']} decode")
    p16 = _safe_float(obj.get("prefill_16k_tps"))
    if p16 is not None:
        p64 = _safe_float(obj.get("prefill_64k_tps"))
        at_64k = f" at 16K, {round(p64):,} at 64K" if p64 is not None else ""
        parts.append(f"{round(p16):,} prefill{at_64k}")
    dec = _safe_float(obj.get("decode_tps"))
    results = ", ".join(parts) or (f"{dec} decode" if dec is not None else "")
    return date, hardware, build, model, results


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
    s = re.sub(r"\s*tok/s\b", "", speed_text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip(" ,;")


def parse_discussion_node(node: dict) -> dict | None:
    """Converts a GraphQL Discussion node into a benchmark row dict, or None if not a benchmark."""
    if not isinstance(node, dict):
        return None
    number = int(node.get("number") or 0)
    title = str(node.get("title") or "").strip()
    body = str(node.get("body") or "")
    url = str(node.get("url") or "").strip()
    created_at = str(node.get("createdAt") or "")[:10]

    cat = node.get("category") or {}
    cat_slug = str(cat.get("slug") or "").lower()
    labels_nodes = ((node.get("labels") or {}).get("nodes")) or []
    labels = {str(x.get("name") or "").lower() for x in labels_nodes if isinstance(x, dict)}

    sections = parse_sections(body)
    comm_json = parse_community_json(body)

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

    j_date, j_hw, j_build, j_model, j_res = ("", "", "", "", "")
    if comm_json is not None:
        j_date, j_hw, j_build, j_model, j_res = summarize_community_json(comm_json)

    clean_title = TITLE_PREFIX_RE.sub("", title).strip()
    # 72 keeps "machine, chip, memory (GPU share)", the field the form asks for; 100 keeps every figure of the posts so far.
    hardware = sanitize_cell(sec_hardware or j_hw or clean_title or "RTX Spark N1X", max_len=HARDWARE_CELL_MAX)
    model_col = combine_model_and_build(sec_model or j_model, sec_build or j_build)
    raw_results = sec_results or j_res or first_meaningful_line(body) or clean_title
    results = sanitize_cell(strip_trailing_unit(raw_results), max_len=RESULTS_CELL_MAX)

    date = created_at
    for candidate_date in (sec_date.strip(), j_date.strip()):
        if DATE_RE.match(candidate_date):
            # Never allow a self-reported date past createdAt to pin a thread above newer runs.
            date = min(candidate_date, created_at) if DATE_RE.match(created_at) else candidate_date
            break
    if not DATE_RE.match(date):
        date = "1970-01-01"

    author_obj = node.get("author") or {}
    login = str(author_obj.get("login") or "ghost").strip()
    if not LOGIN_RE.match(login):
        login = "ghost"
    author_md = f"[@{login}](https://github.com/{login})"

    if not url.startswith("https://github.com/"):
        url = f"https://github.com/BenGoldfeder17/Emerald/discussions/{number}"
    source_md = f"[#{number}]({url})"

    return {
        "id": f"discussion-{number}",
        "discussion_number": number,
        "date": date,
        "sort_order": 1000 + number,
        "author_md": author_md,
        "hardware": hardware,
        "model": model_col,
        "results": results,
        "source_markdown": source_md,
    }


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
        parsed = parse_discussion_node(node)
        if parsed is not None:
            live_rows.append(parsed)
            seen_discussion_numbers.add(parsed["discussion_number"])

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
