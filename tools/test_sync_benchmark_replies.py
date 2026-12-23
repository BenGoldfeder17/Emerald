#!/usr/bin/env python3
"""tools/sync_benchmarks.py: rows posted as replies, the row against the typed fields, and text meant to break the table.
The discussions here are written as GitHub's GraphQL answers them; nothing calls GitHub."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import sync_benchmarks as sb  # noqa: E402

BASE = "https://github.com/BenGoldfeder17/Emerald/discussions/"


def community_row(**more) -> dict:
    row = {"submitter": "alice", "date": "2026-12-14", "commit": "96e05c7220", "engine_version": "0.7.2", "preset": "community-1",
           "model": "Qwen4-35B-A3B",
           "gpus": [{"name": "RTX Spark N1X (6144-core Blackwell RTX GPU)", "vram_gib": 64, "power_w": 140, "h2d_gbps": 131.6}],
           "ram_gib": 62, "os": "Windows", "quant": "NVFP4", "kv": "int8", "prefill_16k_tps": 7959.9, "prefill_64k_tps": 7659.8,
           "decode_tps": 242.7, "decode_conv_tps": 164.1, "decode_struct_tps": 318.5, "decode_prose_tps": 117.2}
    row.update(more)
    return row


def fenced(row: dict) -> str:
    return "```json\n" + json.dumps(row, indent=2) + "\n```\n"


def comment(ident: int, body: str, login: str = "alice", **more) -> dict:
    node = {"body": body, "url": f"{BASE}6#discussioncomment-{ident}", "createdAt": "2026-12-14T12:00:00Z", "lastEditedAt": None,
            "isMinimized": False, "author": {"login": login}, "replies": {"nodes": []}}
    node.update(more)
    return node


def discussion(body: str = "", comments: tuple = (), **more) -> dict:
    node = {"number": 6, "title": "ProArt P16", "url": f"{BASE}6", "createdAt": "2026-12-10T19:00:00Z", "lastEditedAt": None,
            "body": body, "author": {"login": "alice"}, "category": {"slug": "benchmarks", "name": "Benchmarks"},
            "labels": {"nodes": []}, "comments": {"nodes": list(comments)}}
    node.update(more)
    return node


FORM = ("### Hardware & GPU share\n\nASUS ProArt P16, 64GB GPU\n\n### Emerald build\n\n0.5.67\n\n### Model & pack\n\nQwen4-35B-A3B\n\n"
        "### Headline results\n\n143.1 conversation, 304.9 structured\n\n### Full numbers, config & notes\n\n")


class Replies(unittest.TestCase):
    def test_a_reply_with_a_row_gets_a_line_of_its_own(self) -> None:
        rows = sb.parse_discussion(discussion(FORM, (
            comment(1, "Thanks for running this!", "maintainer"),
            comment(2, "Second run:\n\n" + fenced(community_row(emerald_version="1.3.0")), "bob"))))
        self.assertEqual([r["results"] for r in rows],
                         ["143.1 conversation, 304.9 structured",
                          "164.1 conv, 318.5 struct, 117.2 prose, 7,960 prefill at 16K, 7,660 at 64K"])
        self.assertEqual(rows[1]["author_md"], "[@bob](https://github.com/bob)")
        self.assertEqual(rows[1]["hardware"], "RTX Spark N1X, 64 GiB GPU")
        self.assertEqual(rows[1]["model"], "Qwen4-35B-A3B (1.3.0)")
        self.assertEqual(rows[1]["date"], "2026-12-14")
        self.assertEqual(rows[1]["source_markdown"], f"[#6]({BASE}6#discussioncomment-2)")

    def test_answers_to_a_reply_count_and_hidden_quoted_or_repeated_rows_do_not(self) -> None:
        first, second = community_row(), community_row(decode_conv_tps=171.0)
        quoted = "\n".join("> " + line for line in json.dumps(second, indent=2).splitlines())
        rows = sb.parse_discussion(discussion(FORM + fenced(first), (
            comment(1, "Copied from above: " + fenced(first), "maintainer"),
            comment(2, "> " + json.dumps(second) + "\n" + quoted + "\nnice", "maintainer"),
            comment(3, fenced(community_row(decode_conv_tps=999.0)), "spammer", isMinimized=True),
            comment(4, "a question", "bob", replies={"nodes": [comment(5, fenced(second)), None]}),
            None)))
        self.assertEqual([r["results"].split(",")[0] for r in rows], ["164.1 conv", "171.0 conv"])
        self.assertIn("discussioncomment-5", rows[1]["source_markdown"])

    def test_one_discussion_cannot_fill_the_table(self) -> None:
        many = [comment(k, fenced(community_row(decode_conv_tps=100.0 + k))) for k in range(60)]
        rows = sb.parse_discussion(discussion(FORM, tuple(many)))
        self.assertEqual(len(rows), 1 + sb.MAX_REPLY_ROWS)
        self.assertTrue(rows[-1]["results"].startswith("159.0 conv"))

    def test_the_query_and_the_workflow_cover_replies(self) -> None:
        for field in ("comments(", "replies(", "isMinimized", "lastEditedAt"):
            self.assertIn(field, sb.GRAPHQL_QUERY)
        self.assertEqual(sb.GRAPHQL_QUERY.count("{"), sb.GRAPHQL_QUERY.count("}"))
        self.assertIn("discussion_comment:", (ROOT / ".github/workflows/sync-benchmarks.yml").read_text(encoding="utf-8"))


class RowAgainstTypedFields(unittest.TestCase):
    def test_the_newest_row_of_a_post_wins_over_the_typed_speeds(self) -> None:
        old = community_row(date="2026-12-10", decode_conv_tps=143.1)
        new = community_row(date="2026-12-18", emerald_version="1.2.0")
        rows = sb.parse_discussion(discussion(FORM + fenced(new) + "\nBefore that:\n" + fenced(old), lastEditedAt="2026-12-18T08:00:00Z"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["results"], "164.1 conv, 318.5 struct, 117.2 prose, 7,960 prefill at 16K, 7,660 at 64K")
        self.assertEqual(rows[0]["model"], "Qwen4-35B-A3B (1.2.0)")          # the row's release, not the typed one
        self.assertEqual(rows[0]["hardware"], "ASUS ProArt P16, 64GB GPU")   # the typed machine says more than the row's chip
        self.assertEqual(rows[0]["date"], "2026-12-18")

    def test_a_row_without_an_emerald_version_keeps_the_typed_build(self) -> None:
        row = sb.parse_discussion(discussion(FORM + fenced(community_row())))[0]
        self.assertEqual(row["model"], "Qwen4-35B-A3B (0.5.67)")

    def test_a_row_of_another_model_brings_its_name_and_version(self) -> None:
        cascade = community_row(model="Nemotron-Labs-Cascade-3-30B-A3B", emerald_version="1.3.0", date="2026-12-10")
        row = sb.parse_discussion(discussion(FORM + fenced(cascade)))[0]
        self.assertEqual(row["model"], "Nemotron-Labs-Cascade-3-30B-A3B (1.3.0)")
        short = FORM.replace("Qwen4-35B-A3B", "Cascade-3") + fenced(community_row(model="Nemotron-Labs-Cascade-3-30B-A3B"))
        self.assertEqual(sb.parse_discussion(discussion(short))[0]["model"], "Cascade-3 (0.5.67)")   # a short name for the same model

    def test_a_date_past_the_post_does_not_make_a_row_the_newest(self) -> None:
        rows = [community_row(date="2099-01-01", decode_conv_tps=1.0), community_row(date="2026-12-10", decode_conv_tps=2.0)]
        got = sb.parse_discussion(discussion(FORM + "".join(map(fenced, rows))))[0]
        self.assertEqual((got["date"], got["results"].split(",")[0]), ("2026-12-10", "2.0 conv"))

    def test_the_sum_1_2_0_wrote_is_not_called_the_gpus(self) -> None:
        summed = community_row(gpus=[{"name": "RTX Spark N1X", "vram_gib": 126, "power_w": 140}], ram_gib=126)
        self.assertEqual(sb.summarize_community_json(summed)[1], "RTX Spark N1X, 126 GiB shared memory")
        card = community_row(gpus=[{"name": "RTX 5090", "vram_gib": 32, "power_w": 400, "pcie": "5.0 x16"}], ram_gib=32)
        self.assertEqual(sb.summarize_community_json(card)[1], "RTX 5090, 32 GiB GPU")


class OddInput(unittest.TestCase):
    def test_no_text_takes_long_or_raises(self) -> None:
        n, hardware = 65000, "### Hardware & GPU share\n\n"
        nested = '{"model":"x","decode_tps":5,"%s":' + "[" * 900 + "]" * 900 + "}"
        bodies = {
            "fences": "```{" * (n // 4), "json starts": '{"' * (n // 2), "brackets": hardware + "[" * n, "images": hardware + "![" * (n // 2),
            "parentheses": hardware + "(" * n, "spaces": hardware + "a" + " " * n + "b", "address": hardware + "a" * n + "@",
            "unit": "### Headline results\n\n1" + " " * n + "x", "heading": "###" + " " * n + "x", "headings": "### a\n" * (n // 6),
            "nested": '{"a":' * (n // 5), "nested gpus": nested % "gpus", "nested cpu": nested % "cpu",
            "nested version": nested % "engine_version", "nested model": '{"decode_tps":5,"model":' + "[" * 900 + "]" * 900 + "}",
        }
        for name, body in bodies.items():
            with self.subTest(name):
                start = time.perf_counter()
                rows = sb.parse_discussion(discussion(body, (comment(1, body),)))
                self.assertLess(time.perf_counter() - start, 2.0)
                for r in rows:
                    self.assertLessEqual(len(r["results"]), 4 * sb.RESULTS_CELL_MAX)

    def test_a_word_or_a_huge_number_where_a_figure_belongs_is_left_out(self) -> None:
        obj = community_row(gpus=[{"name": "RTX Spark N1X", "vram_gib": "lots"}, "x", None], decode_conv_tps="www.evil.example",
                            decode_struct_tps=1e300, decode_prose_tps=True, prefill_16k_tps=-4, prefill_64k_tps=[1])
        date, hardware, build, model, results = sb.summarize_community_json(obj)
        self.assertEqual((hardware, results), ("RTX Spark N1X", "242.7 decode"))
        self.assertEqual(sb.parse_discussion(discussion(json.dumps({"model": "x", "decode_tps": "fast"}), category={"slug": "general"})), [])
        self.assertEqual(sb.parse_discussion(discussion(json.dumps({"model": {"a": 1}, "decode_tps": 5}), category={"slug": "general"})), [])

    def test_no_link_mention_or_extra_column_comes_out_of_a_cell(self) -> None:
        for raw in ("see www`.evil.example/x", "http[s://evil.example/x", "ww__w.evil.example", "w@ww.evil.example", "a[@evil.example",
                    "ht<!--tps://evil.example", "www.www.evil.example", "htthttps://aps://evil.example", "www\\.evil.example"):
            with self.subTest(raw):
                cell = sb.sanitize_cell(raw).lower()
                self.assertNotRegex(cell, r"https?://|www\.|@|\[|\]")
        self.assertEqual(sb.sanitize_cell("a\\|b"), "a\\|b")   # one escaped pipe, not an escaped backslash and a new column
        self.assertEqual(sb.sanitize_cell("a|b"), "a\\|b")

    def test_a_reply_link_that_is_not_githubs_is_replaced(self) -> None:
        bad = comment(1, fenced(community_row()), url="https://github.com/x) [click](https://evil.example")
        self.assertEqual(sb.parse_discussion(discussion(FORM, (bad,)))[1]["source_markdown"], f"[#6]({BASE}6)")

    def test_one_post_that_cannot_be_read_does_not_stop_the_table(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "docs/community").mkdir(parents=True)
            shutil.copy(ROOT / "docs/community/emerald-baselines.json", root / "docs/community")
            for name in ("README.md", "BENCHMARKS.md"):
                (root / name).write_text(f"a\n{sb.START_MARKER}\n{sb.END_MARKER}\nb\n", encoding="utf-8")
            nodes = [discussion(FORM, (comment(2, fenced(community_row())),)), discussion(number="many"), None]
            (root / "d.json").write_text(json.dumps({"data": {"repository": {"discussions": {"nodes": nodes}}}}), encoding="utf-8")
            out, err = StringIO(), StringIO()
            with mock.patch.object(sys, "argv", ["x", "--root", d, "--discussions-json", str(root / "d.json")]), redirect_stdout(out), \
                    redirect_stderr(err):
                self.assertEqual(sb.main(), 0)
            table = (root / "BENCHMARKS.md").read_text(encoding="utf-8")
        self.assertIn("discussioncomment-2", table)
        self.assertIn("143.1 conversation", table)
        self.assertIn("2 from Discussions", out.getvalue())
        self.assertIn("left out", err.getvalue())
        for line in table.splitlines():
            if line.startswith("| 20"):
                self.assertEqual(len(line.replace("\\|", "").split("|")), 8, line)


if __name__ == "__main__":
    unittest.main()
