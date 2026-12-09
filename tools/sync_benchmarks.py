#!/usr/bin/env python3
"""Syncs benchmark discussions from GitHub Discussions into README.md and BENCHMARKS.md.

Reads verified baseline entries from docs/community/emerald-baselines.json, merges any
benchmark threads from GitHub Discussions (matched by a [Benchmark] title prefix, the
`benchmark` label, a `benchmarks` category slug, filled Show-and-tell benchmark fields,
or an embedded `basalt-bench --community` JSON block), and rewrites the Markdown tables
between <!-- BENCHMARKS:START --> and <!-- BENCHMARKS:END -->.
"""
from __future__ import annotations

import argparse
import json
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
MD_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
BARE_URL = re.compile(r"https?://\S+", re.IGNORECASE)
FENCED_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
SECTION_HEADING = re.compile(r"^###\s+(.+?)\s*$", re.MULTILINE)
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
LOGIN_RE = re.compile(r"^[A-Za-z0-9-]+(?:\[bot\])?$")
TITLE_PREFIX_RE = re.compile(r"^\s*(?:\[benchmarks?\]|benchmarks?\s*:)\s*", re.IGNORECASE)


def sanitize_cell(text: str, max_len: int = 180) -> str:
    """Neutralizes untrusted markup, links, HTML, and pipe delimiters for a Markdown table cell."""
    if not text:
        return ""
    s = text.strip()
    if s.lower() in {"_no response_", "no response", "n/a", "-"}:
        return ""
    s = BIDI_CHARS.sub("", s)
    s = CONTROL_CHARS.sub(" ", s)
    s = s.replace("<!--", "").replace("-->", "")
    s = MD_IMAGE.sub(r"\1", s)
    s = MD_LINK.sub(r"\1", s)
    s = BARE_URL.sub("", s)
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip() + "…"
    # Keep inline code spans balanced so an odd backtick never swallows table pipe delimiters.
    if s.count("`") % 2 == 1:
        s += "`"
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
        if len(" ".join(lines)) >= 200:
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
        chunk = body[start:end].strip()
        out[heading] = chunk
    return out


def pick_section(sections: dict[str, str], candidates: tuple[str, ...]) -> str:
    for key in candidates:
        for heading, val in sections.items():
            if heading == key or heading.startswith(key):
                line = first_meaningful_line(val)
                if line:
                    return line
    return ""


def parse_community_json(body: str) -> dict | None:
    """Extracts an embedded `basalt-bench --community` JSON object if present."""
    for match in FENCED_BLOCK.finditer(body or ""):
        try:
            obj = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "model" in obj and "decode_tps" in obj:
            return obj
    return None


def summarize_community_json(obj: dict) -> tuple[str, str, str, str, str]:
    """Returns (date, hardware, build, model, results) from a basalt-bench --community JSON dict."""
    date = str(obj.get("date") or "")
    gpus = obj.get("gpus") if isinstance(obj.get("gpus"), list) else []
    gpu_parts = []
    for g in gpus[:2]:
        if isinstance(g, dict) and g.get("name"):
            vram = f" ({g['vram_gib']} GiB)" if g.get("vram_gib") else ""
            gpu_parts.append(f"{g['name']}{vram}")
    hw_bits = []
    if gpu_parts:
        hw_bits.append(" + ".join(gpu_parts))
    if obj.get("cpu"):
        hw_bits.append(str(obj["cpu"]))
    if obj.get("ram_gib"):
        hw_bits.append(f"{obj['ram_gib']} GiB RAM")
    if obj.get("os"):
        hw_bits.append(str(obj["os"]))
    hardware = ", ".join(hw_bits) or "Custom setup"

    ver = str(obj.get("engine_version") or "").strip()
    commit = str(obj.get("commit") or "").strip()[:10]
    if ver and commit:
        build = f"{ver} (`{commit}`)"
    elif commit:
        build = f"`{commit}`"
    elif ver:
        build = ver
    else:
        build = "basalt-bench"

    model_name = str(obj.get("model") or "Unknown")
    quant = str(obj.get("quant") or "").strip()
    kv = str(obj.get("kv") or "").strip()
    qual = ", ".join(x for x in (quant, f"`--kv {kv}`" if kv else "") if x)
    model = f"`{model_name}` ({qual})" if qual else f"`{model_name}`"

    res_parts = [f"decode **{obj['decode_tps']} tok/s**"]
    sub = []
    if obj.get("decode_struct_tps"):
        sub.append(f"struct {obj['decode_struct_tps']}")
    if obj.get("decode_conv_tps"):
        sub.append(f"conv {obj['decode_conv_tps']}")
    if obj.get("decode_prose_tps"):
        sub.append(f"prose {obj['decode_prose_tps']}")
    if sub:
        res_parts[0] += f" ({', '.join(sub)})"
    if obj.get("prefill_16k_tps"):
        res_parts.append(f"pp16k **{obj['prefill_16k_tps']} tok/s**")
    if obj.get("prefill_64k_tps"):
        res_parts.append(f"pp64k **{obj['prefill_64k_tps']} tok/s**")
    results = ", ".join(res_parts)
    return date, hardware, build, model, results


def parse_discussion_node(node: dict, extra_sources: dict[int, str]) -> dict | None:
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
        has_title_tag
        or "benchmark" in labels
        or "benchmarks" in labels
        or cat_slug in {"benchmark", "benchmarks"}
        or has_form_benchmark
        or comm_json is not None
    )
    if not is_benchmark:
        return None

    j_date, j_hw, j_build, j_model, j_res = ("", "", "", "", "")
    if comm_json is not None:
        j_date, j_hw, j_build, j_model, j_res = summarize_community_json(comm_json)

    clean_title = TITLE_PREFIX_RE.sub("", title).strip()
    hardware = sanitize_cell(sec_hardware or j_hw or clean_title or "RTX Spark N1X", max_len=120)
    build = sanitize_cell(sec_build or j_build or "main", max_len=90)
    model = sanitize_cell(sec_model or j_model or "See thread", max_len=120)
    results = sanitize_cell(
        sec_results or j_res or first_meaningful_line(body) or clean_title,
        max_len=240,
    )

    date = created_at
    for candidate_date in (sec_date.strip(), j_date.strip()):
        if DATE_RE.match(candidate_date):
            date = candidate_date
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
    source_md = f"[Discussion #{number}]({url})"
    if number in extra_sources:
        source_md = f"{source_md} · {extra_sources[number]}"

    return {
        "id": f"discussion-{number}",
        "discussion_number": number,
        "date": date,
        "sort_order": 1000 + number,
        "author_md": author_md,
        "hardware": hardware,
        "build": build,
        "model": model,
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
        "| Date | By | Hardware & GPU share | Build | Model & pack | Headline results | Source |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['date']} | {r['author_md']} | {r['hardware']} | {r['build']} | {r['model']} | {r['results']} | {r['source_markdown']} |"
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


def load_baselines(path: Path) -> tuple[list[dict], dict[int, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = data.get("entries") or []
    rows: list[dict] = []
    extra_sources: dict[int, str] = {}
    for item in entries:
        disc_num = item.get("discussion_number")
        if isinstance(disc_num, int) and item.get("extra_source_markdown"):
            extra_sources[disc_num] = str(item["extra_source_markdown"])
        login = str(item["author"]).strip()
        author_url = str(item.get("author_url") or f"https://github.com/{login}")
        rows.append(
            {
                "id": str(item["id"]),
                "discussion_number": disc_num if isinstance(disc_num, int) else None,
                "date": str(item["date"]),
                "sort_order": int(item.get("sort_order", 0)),
                "author_md": f"[@{login}]({author_url})",
                "hardware": str(item["hardware"]).replace("|", r"\|"),
                "build": str(item["build"]).replace("|", r"\|"),
                "model": str(item["model"]).replace("|", r"\|"),
                "results": str(item["results"]).replace("|", r"\|"),
                "source_markdown": str(item["source_markdown"]),
            }
        )
    return rows, extra_sources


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

    baseline_rows, extra_sources = load_baselines(baselines_path)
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
        parsed = parse_discussion_node(node, extra_sources)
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
