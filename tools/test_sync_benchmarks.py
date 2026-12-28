#!/usr/bin/env python3
"""Unit tests for tools/sync_benchmarks.py."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sync_benchmarks as sb  # noqa: E402


def opening_row(node: dict) -> dict | None:
    """The first line of a discussion without replies."""
    rows = sb.parse_discussion(node)
    return rows[0] if rows else None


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
        self.assertIsNone(opening_row(node))

    def test_parses_any_thread_in_benchmarks_category(self) -> None:
        node = {
            "number": 10,
            "title": "ASUS ProArt N1X 64 GB — Qwen4-35B-A3B",
            "url": "https://github.com/BenGoldfeder17/Emerald/discussions/10",
            "createdAt": "2026-12-08T20:00:00Z",
            "body": (
                "### Hardware & GPU share\n\nASUS ProArt PZ14, 38 GiB GPU\n\n"
                "### Emerald build\n\nv0.4.1\n\n"
                "### Model & pack\n\n`Qwen4-35B-A3B`\n\n"
                "### Headline results\n\n90 essay, **198 tok/s** code, 362 (4×)"
            ),
            "author": {"login": "alice", "url": "https://github.com/alice"},
            "category": {"slug": "benchmarks", "name": "Benchmarks"},
            "labels": {"nodes": []},
        }
        row = opening_row(node)
        assert row is not None
        self.assertEqual(row["author_md"], "[@alice](https://github.com/alice)")
        self.assertEqual(row["model"], "Qwen4-35B-A3B (0.4.1)")
        self.assertEqual(row["results"], "90 essay, 198 code, 362 (4×)")
        self.assertEqual(row["source_markdown"], "[#10](https://github.com/BenGoldfeder17/Emerald/discussions/10)")

    def test_ignores_general_non_benchmark_post(self) -> None:
        node = {
            "number": 11,
            "title": "Built a local voice assistant on Emerald",
            "url": "https://github.com/BenGoldfeder17/Emerald/discussions/11",
            "createdAt": "2026-12-08T20:00:00Z",
            "body": "### Hardware & GPU share\n\nHP OmniBook X 14\n\n### Emerald build\n\n0.4.1\n\n### Model & pack\n\n_No response_\n\n### Headline results\n\n_No response_",
            "author": {"login": "alice", "url": "https://github.com/alice"},
            "category": {"slug": "general", "name": "General"},
            "labels": {"nodes": []},
        }
        self.assertIsNone(opening_row(node))

    def test_parses_form_benchmark_and_measured_date(self) -> None:
        node = {
            "number": 3,
            "title": "HP OmniBook X 14 (37.4 GiB GPU) — Emerald 0.4.1 on Qwen4-35B-A3B",
            "url": "https://github.com/BenGoldfeder17/Emerald/discussions/3",
            "createdAt": "2026-12-08T23:59:47Z",
            "body": (
                "### Hardware & GPU share\n\nHP OmniBook X 14, 37.4 GiB GPU\n\n"
                "### Emerald build\n\n0.4.1\n\n"
                "### Model & pack\n\nQwen4-35B-A3B\n\n"
                "### Headline results\n\n87–92 essay, 190–204 code, 368 (4×), 6,321 prefill\n\n"
                "### Measured date\n\n2026-12-06"
            ),
            "author": {"login": "BenGoldfeder17", "url": "https://github.com/BenGoldfeder17"},
            "category": {"slug": "benchmarks", "name": "Benchmarks"},
            "labels": {"nodes": [{"name": "benchmark"}]},
        }
        row = opening_row(node)
        assert row is not None
        self.assertEqual(row["date"], "2026-12-06")
        self.assertEqual(row["model"], "Qwen4-35B-A3B (0.4.1)")
        self.assertEqual(row["source_markdown"], "[#3](https://github.com/BenGoldfeder17/Emerald/discussions/3)")

    def test_parses_community_json_block(self) -> None:
        node = {
            "number": 12,
            "title": "N1X 128 GB run",
            "url": "https://github.com/BenGoldfeder17/Emerald/discussions/12",
            "createdAt": "2026-12-09T01:00:00Z",
            "body": (
                "Ran `basalt-bench --community`:\n```json\n"
                '{"submitter":"bob","date":"2026-12-09","commit":"e9bd45eb5f","engine_version":"0.4.1",'
                '"model":"Qwen4-35B-A3B","gpus":[{"name":"RTX Spark N1X","vram_gib":96}],'
                '"ram_gib":128,"os":"Windows","quant":"NVFP4","kv":"int8",'
                '"prefill_16k_tps":5510.2,"decode_tps":168.4,"decode_struct_tps":279.1,'
                '"decode_conv_tps":118.0,"decode_prose_tps":90.5}\n```'
            ),
            "author": {"login": "bob-n1x", "url": "https://github.com/bob-n1x"},
            "category": {"slug": "benchmarks", "name": "Benchmarks"},
            "labels": {"nodes": []},
        }
        row = opening_row(node)
        assert row is not None
        self.assertEqual(row["hardware"], "RTX Spark N1X, 96 GiB GPU")
        self.assertEqual(row["model"], "Qwen4-35B-A3B (Basalt 0.4.1)")
        self.assertIn("90.5 prose", row["results"])
        self.assertIn("279.1 struct", row["results"])
        self.assertIn("5,510 prefill", row["results"])

    def test_sanitizes_untrusted_markup_pipes_and_formatting(self) -> None:
        raw = "Fast `unclosed | **bold** [click](https://evil.example) <!-- BENCHMARKS:END --> <script>alert(1)</script>"
        cleaned = sb.sanitize_cell(raw, max_len=180)
        self.assertNotIn("https://evil.example", cleaned)
        self.assertNotIn("<!--", cleaned)
        self.assertNotIn("<script>", cleaned)
        self.assertNotIn("`", cleaned)
        self.assertNotIn("**", cleaned)
        self.assertIn(r"\|", cleaned)

    def test_strips_what_the_page_would_autolink(self) -> None:
        cleaned = sb.sanitize_cell("181 code www.evil.example/x, 147 prose mailto:a@evil.example ftp://evil.example", max_len=180)
        self.assertEqual(cleaned, "181 code 147 prose")

    def test_cut_ends_between_words_and_leaves_no_parenthesis_open(self) -> None:
        text = "Contoso Book 16, RTX Spark N1X, 128 GB (96 GB GPU carve-out), Windows 11 ARM64"
        self.assertEqual(sb.sanitize_cell(text, max_len=42), "Contoso Book 16, RTX Spark N1X, 128 GB…")
        self.assertEqual(sb.sanitize_cell(text, max_len=64), "Contoso Book 16, RTX Spark N1X, 128 GB (96 GB GPU carve-out)…")
        self.assertEqual(sb.sanitize_cell("NVFP4: 181 / 147 / 134; MXFP8: 130 / 114 / 94", max_len=44), "NVFP4: 181 / 147 / 134; MXFP8: 130 / 114…")

    def test_long_form_fields_keep_gpu_share_build_and_every_figure(self) -> None:
        node = {
            "number": 13,
            "title": "Contoso Book 16 (128 GB, 96 GB GPU) — Emerald 0.5.68 on Qwen4-35B-A3B",
            "url": "https://github.com/BenGoldfeder17/Emerald/discussions/13",
            "createdAt": "2026-12-15T12:00:00Z",
            "body": (
                "### Hardware & GPU share\n\nContoso Book 16, RTX Spark N1X, 128 GB (96 GB GPU carve-out), Windows 11 ARM64\n\n"
                "### Emerald build\n\n0.5.68 (96e05c72), Basalt 0.7.2\n\n"
                "### Model & pack\n\nQwen4-35B-A3B NVFP4 (jesdga/Qwen4-35B-A3B-Basalt, rev 8d5b2768)\n\n"
                "### Headline results\n\nNVFP4: 181 code / 147 prose / 134 3D render (+17% vs 0.4.1); MXFP8: 130 / 114 / 94"
            ),
            "author": {"login": "carol", "url": "https://github.com/carol"},
            "category": {"slug": "benchmarks", "name": "Benchmarks"},
            "labels": {"nodes": []},
        }
        row = opening_row(node)
        assert row is not None
        self.assertIn("96 GB GPU carve-out", row["hardware"])
        self.assertEqual(row["model"], "Qwen4-35B-A3B NVFP4 (0.5.68, Basalt 0.7.2)")
        self.assertTrue(row["results"].endswith("MXFP8: 130 / 114 / 94"))
        for cell in (row["hardware"], row["model"], row["results"]):
            self.assertEqual(cell.count("("), cell.count(")"), cell)

    def test_model_cell_escapes_once_and_never_slices_entities(self) -> None:
        self.assertEqual(sb.combine_model_and_build("Qwen4 NVFP4 & MXFP8", "0.5.67 | test"), "Qwen4 NVFP4 &amp; MXFP8 (0.5.67 \\| test)")
        # Truncating near '&' must produce a complete '&amp;' entity, never '&amp…' or '&am…'.
        self.assertEqual(sb.sanitize_cell("A & B & C & D", max_len=8), "A &amp; B…")
        # Dropping asides on a fully-parenthesized string must not erase it.
        self.assertTrue(sb.combine_model_and_build("(custom experimental build over 36 chars)", "0.6.0"))

    def test_community_json_results_keep_every_fixture_and_unfenced_json(self) -> None:
        obj = {"model": "Qwen4-35B-A3B", "decode_tps": 237.1, "decode_conv_tps": 152.6, "decode_struct_tps": 314.4,
               "decode_prose_tps": 121.0, "prefill_16k_tps": 7963.7, "prefill_64k_tps": 7605.5}
        self.assertEqual(sb.summarize_community_json(obj)[4],
                         "152.6 conv, 314.4 struct, 121.0 prose, 7,964 prefill at 16K, 7,606 at 64K")
        node = {
            "number": 14,
            "title": "Unfenced run",
            "url": "https://github.com/BenGoldfeder17/Emerald/discussions/14",
            "createdAt": "2026-12-15T12:00:00Z",
            "body": (
                "### Hardware & GPU share\n\nMSI Prestige N16\n\n"
                "### Emerald build\n\n0.5.68\n\n"
                "### Model & pack\n\nQwen4-35B-A3B\n\n"
                "### Headline results\n\n_No response_\n\n"
                "### Full numbers, config & notes\n\nCOMMUNITY ROW:\n"
                '{"date":"2026-12-15","model":"Qwen4-35B-A3B","decode_tps":237.1,'
                '"decode_conv_tps":152.6,"decode_struct_tps":314.4,"decode_prose_tps":121.0,'
                '"prefill_16k_tps":7963.7,"prefill_64k_tps":7605.5}'
            ),
            "author": {"login": "dave", "url": "https://github.com/dave"},
            "category": {"slug": "benchmarks", "name": "Benchmarks"},
            "labels": {"nodes": []},
        }
        row = opening_row(node)
        assert row is not None
        self.assertEqual(row["results"], "152.6 conv, 314.4 struct, 121.0 prose, 7,964 prefill at 16K, 7,606 at 64K")

    def test_real_length_hardware_and_model_rows_survive_whole(self) -> None:
        hw = "ASUS ProArt P16 H7606, RTX Spark N1X, 128 GB (96 GB GPU share)"
        node = {
            "number": 15,
            "title": "ProArt P16",
            "url": "https://github.com/BenGoldfeder17/Emerald/discussions/15",
            "createdAt": "2026-12-16T12:00:00Z",
            "body": (
                f"### Hardware & GPU share\n\n{hw}\n\n"
                "### Emerald build\n\n0.5.68\n\n"
                "### Model & pack\n\njesdga/Qwen4-35B-A3B-Basalt NVFP4\n\n"
                "### Headline results\n\n152.6 conv, 314.4 struct, 121.0 prose, 7,964 prefill at 16K, 7,606 at 64K / 94"
            ),
            "author": {"login": "erin", "url": "https://github.com/erin"},
            "category": {"slug": "benchmarks", "name": "Benchmarks"},
            "labels": {"nodes": []},
        }
        row = opening_row(node)
        assert row is not None
        self.assertEqual(row["hardware"], hw)
        self.assertEqual(row["model"], "jesdga/Qwen4-35B-A3B-Basalt NVFP4 (0.5.68)")
        self.assertTrue(row["results"].endswith("7,606 at 64K / 94"), row["results"])
        self.assertNotIn("…", "".join((row["hardware"], row["model"], row["results"])))

    def test_asides_go_before_words_when_a_cell_is_still_too_long(self) -> None:
        hw = "Contoso Book 16 Ultra Edition, RTX Spark N1X, 128 GB LPDDR5X (96 GB GPU share), Windows 11 ARM64 Insider"
        # A cut that would leave the GPU-share aside half open ends before it instead.
        self.assertEqual(sb.sanitize_cell(hw, max_len=72), "Contoso Book 16 Ultra Edition, RTX Spark N1X, 128 GB LPDDR5X…")
        model = sb.combine_model_and_build("jesdga/Qwen4-35B-A3B-Basalt NVFP4 (pack rev 8d5b2768, calibrated)", "0.5.68 (96e05c72)")
        self.assertEqual(model, "jesdga/Qwen4-35B-A3B-Basalt NVFP4 (0.5.68)")
        # Past the caps a cut still falls at a space, never inside a word or a number.
        cut = sb.combine_model_and_build("Qwen4-35B-A3B " + "NVFP4-mixed-experts " * 4, "0.5.68")
        self.assertLessEqual(len(cut), 64)
        self.assertRegex(cut, r"NVFP4-mixed-experts…|NVFP4-mixed-experts \(0\.5\.68\)")

    def test_json_only_post_keeps_every_figure_and_names_the_basalt_version(self) -> None:
        node = {
            "number": 16,
            "title": "Only the JSON",
            "url": "https://github.com/BenGoldfeder17/Emerald/discussions/16",
            "createdAt": "2026-12-16T12:00:00Z",
            "body": (
                "```json\n"
                '{"date":"2026-12-16","engine_version":"0.7.2","model":"Qwen4-35B-A3B","gpus":[{"name":"RTX Spark N1X","vram_gib":96}],'
                '"decode_tps":237.1,"decode_conv_tps":152.6,"decode_struct_tps":314.4,"decode_prose_tps":121.0,'
                '"prefill_16k_tps":7963.7,"prefill_64k_tps":7605.5}\n```'
            ),
            "author": {"login": "frank", "url": "https://github.com/frank"},
            "category": {"slug": "benchmarks", "name": "Benchmarks"},
            "labels": {"nodes": []},
        }
        row = opening_row(node)
        assert row is not None
        self.assertEqual(row["results"], "152.6 conv, 314.4 struct, 121.0 prose, 7,964 prefill at 16K, 7,606 at 64K")
        self.assertEqual(row["model"], "Qwen4-35B-A3B (Basalt 0.7.2)")

    def test_baseline_rows_use_the_same_caps(self) -> None:
        hw = "ASUS ProArt P16 H7606, RTX Spark N1X, 128 GB (96 GB GPU share)"
        entry = {"id": "x", "date": "2026-12-01", "author": "a", "hardware": hw, "model": "jesdga/Qwen4-35B-A3B-Basalt NVFP4 (0.5.68)",
                 "results": "1 conv, 2 struct, 3 prose, 4 prefill at 16K, 5 at 64K, 6 (4×) / 94", "source_markdown": "[#1](u)"}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "b.json"
            path.write_text(json.dumps({"entries": [entry]}), encoding="utf-8")
            row = sb.load_baselines(path)[0]
        self.assertEqual((row["hardware"], row["model"], row["results"]), (hw, entry["model"], entry["results"]))

    def test_hostile_json_and_markup_do_not_crash_or_inject(self) -> None:
        # Deeply nested JSON (RecursionError) and non-numeric/non-finite floats must not crash sync.
        deep_node = {
            "number": 99,
            "title": "Deep",
            "url": "https://github.com/BenGoldfeder17/Emerald/discussions/99",
            "createdAt": "2026-12-20T00:00:00Z",
            "body": '{"a":' * 5000 + "1" + "}" * 5000,
            "author": {"login": "mallory", "url": "https://github.com/mallory"},
            "category": {"slug": "benchmarks", "name": "Benchmarks"},
            "labels": {"nodes": []},
        }
        self.assertIsNone(opening_row(deep_node))
        bad_float_node = {
            "number": 100,
            "title": "Bad numbers",
            "url": "https://github.com/BenGoldfeder17/Emerald/discussions/100",
            "createdAt": "2026-12-20T00:00:00Z",
            "body": (
                "### Measured date\n\n2099-12-31\n\n"
                '{"model":"Qwen4","decode_tps":100,"prefill_16k_tps":"fast","prefill_64k_tps":"inf"}'
            ),
            "author": {"login": "mallory", "url": "https://github.com/mallory"},
            "category": {"slug": "benchmarks", "name": "Benchmarks"},
            "labels": {"nodes": []},
        }
        self.assertIsNone(opening_row(bad_float_node))   # no model of the engine has that name
        bad_float_node["body"] = bad_float_node["body"].replace("Qwen4", "Qwen4-35B-A3B")
        row = opening_row(bad_float_node)
        assert row is not None
        self.assertEqual(row["date"], "2026-12-20")
        self.assertIn("100", row["results"])

        # Escaped-bracket protocol-relative links/images, emails, and GFM auto-reference links are stripped.
        s = sb.sanitize_cell(r"![x\]y](//evil.example/a.png) [click\]here](//evil.example/phish) someone@evil.example 120 conv", max_len=180)
        self.assertNotIn("evil.example", s)
        self.assertNotIn("@", s)
        self.assertNotIn("](", s)
        self.assertIn("120 conv", s)

    def test_strips_gfm_autoreference_links_without_breaking_model_names(self) -> None:
        for raw in (
            "attacker-org/phish-repo#1 150 conv",
            "attacker-org/phish-repo`#1 150 conv",
            "#123 150 conv",
            "GH-42 150 conv",
            "G`H-42 150 conv",
            "owner/repo@abcdef1 150 conv",
            "@attacker 150 conv",
            "ht#tps://evil.example/x 150 conv",
            "foo#bar 150 conv",
        ):
            with self.subTest(raw):
                cleaned = sb.sanitize_cell(raw, max_len=180)
                self.assertNotIn("#", cleaned)
                self.assertNotIn("@", cleaned)
                self.assertNotIn("phish-repo", cleaned)
                self.assertNotIn("evil.example", cleaned)
                self.assertNotIn("GH-42", cleaned)
                self.assertIn("150 conv", cleaned)
        # Legitimate Hugging Face repo paths and model/hardware strings survive intact.
        self.assertEqual(sb.sanitize_cell("jesdga/Qwen4-35B-A3B-Basalt NVFP4", max_len=180), "jesdga/Qwen4-35B-A3B-Basalt NVFP4")
        self.assertEqual(sb.sanitize_cell("ASUS ProArt P16, RTX Spark N1X, 128 GB (96 GB GPU share)", max_len=180),
                         "ASUS ProArt P16, RTX Spark N1X, 128 GB (96 GB GPU share)")

    def test_shorten_and_combine_handle_entity_expansion_and_small_caps(self) -> None:
        # Clamping max_len >= 1 prevents negative slicing or IndexError.
        for bad_cap in (0, -1, -39):
            with self.subTest(bad_cap=bad_cap):
                self.assertEqual(sb.shorten("Qwen4-35B-A3B", bad_cap), "…")
                self.assertEqual(sb.shorten("", bad_cap), "")
        self.assertEqual(sb.shorten("Qwen4", 1), "…")
        self.assertEqual(sb.shorten("Q", 1), "Q")

        # Entity-heavy build strings (& -> &amp; is 5x longer) must not produce negative model_cap or crash.
        for hostile_build in ("&" * 20, "<" * 20, ">" * 20, "|" * 20, "a&b&c&d&e&f&g&h&i&j&k"):
            with self.subTest(hostile_build=hostile_build):
                combined = sb.combine_model_and_build("Qwen4-35B-A3B-NVFP4", hostile_build)
                self.assertTrue(combined.startswith("Qwen4-35B-A3B-NVFP4 ("), combined)
                self.assertTrue(combined.endswith(")"), combined)
                self.assertNotIn("&am…", combined)
                self.assertNotIn("&amp…", combined)

        # Very long model with entity-heavy build still truncates cleanly without crashing.
        long_combined = sb.combine_model_and_build("Qwen4 " + "NVFP4-long-name " * 8, "&" * 20)
        self.assertIn("…", long_combined)
        self.assertTrue(long_combined.endswith(")"), long_combined)

    def test_typed_results_always_require_speed_metric_without_table(self) -> None:
        for spam in ("Buy crypto 1", "143 / 304 / 102", "[140 tok/s](https://evil.example) Buy crypto 1", "version 1.3.2 is great"):
            with self.subTest(spam=spam):
                node = {
                    "number": 101,
                    "title": "Spam",
                    "url": "https://github.com/BenGoldfeder17/Emerald/discussions/101",
                    "createdAt": "2026-12-20T00:00:00Z",
                    "body": (
                        "### Hardware & GPU share\n\nHP OmniBook X 14\n\n"
                        "### Emerald build\n\n1.3.2\n\n"
                        "### Model & pack\n\nQwen4-35B-A3B\n\n"
                        f"### Headline results\n\n{spam}"
                    ),
                    "author": {"login": "mallory", "url": "https://github.com/mallory"},
                    "category": {"slug": "benchmarks", "name": "Benchmarks"},
                    "labels": {"nodes": []},
                }
                self.assertIsNone(opening_row(node))

    def typed_cells(self, typed: str, details: str = "") -> list[str]:
        node = {
            "number": 102,
            "title": "Typed",
            "url": "https://github.com/BenGoldfeder17/Emerald/discussions/102",
            "createdAt": "2026-12-20T00:00:00Z",
            "body": (
                "### Hardware & GPU share\n\nHP OmniBook X 14\n\n"
                "### Emerald build\n\n1.3.2\n\n"
                "### Model & pack\n\nQwen4-35B-A3B\n\n"
                f"### Headline results\n\n{typed}\n\n"
                f"### Full numbers, config & notes\n\n{details}"
            ),
            "author": {"login": "grace", "url": "https://github.com/grace"},
            "category": {"slug": "benchmarks", "name": "Benchmarks"},
            "labels": {"nodes": []},
        }
        return [r["results"] for r in sb.parse_discussion(node)]

    def test_typed_speeds_in_the_words_of_the_form_give_a_line(self) -> None:
        # the form asks for "solo decode, 4-slot, prefill"
        for typed in ("solo 146, 4-slot 368", "146 solo, 368 in four", "4-slot: 368", "Writing 146, reading 7,110", "generation 146",
                      "Generation speed is 146", "speed: 146", "tok/s: 146, 304, 102",
                      "146 (1x), 368 (4×)", "368 (4x)"):
            with self.subTest(typed):
                self.assertEqual(len(self.typed_cells(typed)), 1)
        for spam in ("Buy crypto 1", "a 4-slot server, 2 of them", "read my blog", "143 / 304 / 102"):
            with self.subTest(spam):
                self.assertEqual(self.typed_cells(spam), [])

    def test_words_of_the_form_do_not_push_a_pasted_table_aside(self) -> None:
        table = "| test | t/s |\n|---|---:|\n| tg conv | 135 |\n"
        for typed in ("4-slot: 2 runs, see below", "read the table, speed: 1 run", "solo 1 run, table below"):
            with self.subTest(typed):
                self.assertEqual(self.typed_cells(typed, table), ["135 conv"])


if __name__ == "__main__":
    unittest.main()
