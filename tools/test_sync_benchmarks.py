#!/usr/bin/env python3
"""Unit tests for tools/sync_benchmarks.py."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sync_benchmarks as sb  # noqa: E402


class SyncBenchmarksTests(unittest.TestCase):
    def test_ignores_general_announcement_discussion(self) -> None:
        node = {
            "number": 2,
            "title": "Benchmarks, N1X hardware runs, and tuning notes",
            "url": "https://github.com/BenGoldfeder17/Emerald/discussions/2",
            "createdAt": "2026-12-08T23:59:26Z",
            "body": "### Sharing a benchmark\n\nOpen Benchmarks to share runs.",
            "author": {"login": "BenGoldfeder17", "url": "https://github.com/BenGoldfeder17"},
            "category": {"slug": "announcements", "name": "Announcements"},
            "labels": {"nodes": []},
        }
        self.assertIsNone(sb.parse_discussion_node(node, {}))

    def test_parses_any_thread_in_benchmarks_category(self) -> None:
        node = {
            "number": 10,
            "title": "ASUS ProArt N1X 64 GB — Qwen4-35B-A3B",
            "url": "https://github.com/BenGoldfeder17/Emerald/discussions/10",
            "createdAt": "2026-12-08T20:00:00Z",
            "body": (
                "### Hardware & GPU share\n\nASUS ProArt PZ14 (RTX Spark N1X, 64 GB / 38 GiB GPU)\n\n"
                "### Emerald build\n\nv0.4.1\n\n"
                "### Model & pack\n\n`Qwen4-35B-A3B` (34.38 GB)\n\n"
                "### Headline results\n\nCode 198 tok/s solo, 362 tok/s 4x"
            ),
            "author": {"login": "alice", "url": "https://github.com/alice"},
            "category": {"slug": "benchmarks", "name": "Benchmarks"},
            "labels": {"nodes": []},
        }
        row = sb.parse_discussion_node(node, {})
        assert row is not None
        self.assertEqual(row["author_md"], "[@alice](https://github.com/alice)")
        self.assertIn("198 tok/s", row["results"])

    def test_ignores_general_non_benchmark_post(self) -> None:
        node = {
            "number": 11,
            "title": "Built a local voice assistant on Emerald",
            "url": "https://github.com/BenGoldfeder17/Emerald/discussions/11",
            "createdAt": "2026-12-08T20:00:00Z",
            "body": "### Hardware & GPU share\n\nHP OmniBook X 14\n\n### Emerald build\n\nv0.4.1\n\n### Model & pack\n\n_No response_\n\n### Headline results\n\n_No response_",
            "author": {"login": "alice", "url": "https://github.com/alice"},
            "category": {"slug": "general", "name": "General"},
            "labels": {"nodes": []},
        }
        self.assertIsNone(sb.parse_discussion_node(node, {}))

    def test_parses_form_benchmark_and_measured_date(self) -> None:
        node = {
            "number": 3,
            "title": "[Benchmark] HP OmniBook X 14 — Emerald v0.4.1",
            "url": "https://github.com/BenGoldfeder17/Emerald/discussions/3",
            "createdAt": "2026-12-08T23:59:47Z",
            "body": (
                "### Hardware & GPU share\n\nHP OmniBook X 14 (37,376 MiB GPU)\n\n"
                "### Emerald build\n\nv0.4.1 (`e9bd45e`)\n\n"
                "### Model & pack\n\n`Qwen4-35B-A3B` (34.38 GB)\n\n"
                "### Headline results\n\nEssay **87–92 tok/s**, code **190–204 tok/s**\n\n"
                "### Measured date\n\n2026-12-06"
            ),
            "author": {"login": "BenGoldfeder17", "url": "https://github.com/BenGoldfeder17"},
            "category": {"slug": "benchmarks", "name": "Benchmarks"},
            "labels": {"nodes": [{"name": "benchmark"}]},
        }
        extra = {3: "[v0.4.1](https://github.com/BenGoldfeder17/Emerald/releases/tag/v0.4.1)"}
        row = sb.parse_discussion_node(node, extra)
        assert row is not None
        self.assertEqual(row["date"], "2026-12-06")
        self.assertEqual(row["author_md"], "[@BenGoldfeder17](https://github.com/BenGoldfeder17)")
        self.assertIn("[Discussion #3]", row["source_markdown"])
        self.assertIn("[v0.4.1]", row["source_markdown"])

    def test_parses_community_json_block(self) -> None:
        node = {
            "number": 12,
            "title": "N1X 128 GB run",
            "url": "https://github.com/BenGoldfeder17/Emerald/discussions/12",
            "createdAt": "2026-12-09T01:00:00Z",
            "body": (
                "Ran `basalt-bench --community`:\n```json\n"
                '{"submitter":"bob","date":"2026-12-09","commit":"e9bd45eb5f",'
                '"model":"Qwen4-35B-A3B","gpus":[{"name":"RTX Spark N1X","vram_gib":96}],'
                '"ram_gib":128,"os":"Windows","quant":"NVFP4","kv":"int8",'
                '"prefill_16k_tps":5510.2,"decode_tps":168.4,"decode_struct_tps":279.1,'
                '"decode_conv_tps":118.0,"decode_prose_tps":90.5}\n```'
            ),
            "author": {"login": "bob-n1x", "url": "https://github.com/bob-n1x"},
            "category": {"slug": "benchmarks", "name": "Benchmarks"},
            "labels": {"nodes": []},
        }
        row = sb.parse_discussion_node(node, {})
        assert row is not None
        self.assertEqual(row["author_md"], "[@bob-n1x](https://github.com/bob-n1x)")
        self.assertIn("RTX Spark N1X (96 GiB)", row["hardware"])
        self.assertIn("168.4 tok/s", row["results"])
        self.assertIn("5510.2 tok/s", row["results"])

    def test_sanitizes_untrusted_markup_pipes_and_odd_backticks(self) -> None:
        raw = "Fast `unclosed | [click](https://evil.example) <!-- BENCHMARKS:END --> <script>alert(1)</script>"
        cleaned = sb.sanitize_cell(raw, max_len=180)
        self.assertNotIn("https://evil.example", cleaned)
        self.assertNotIn("<!--", cleaned)
        self.assertNotIn("<script>", cleaned)
        self.assertIn(r"\|", cleaned)
        self.assertEqual(cleaned.count("`") % 2, 0)


if __name__ == "__main__":
    unittest.main()
