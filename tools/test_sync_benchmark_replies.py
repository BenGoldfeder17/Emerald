#!/usr/bin/env python3
"""tools/sync_benchmarks.py: what counts as a benchmark, rows posted as replies, the row against the typed fields, the limits for
one person, and text meant to break the table.
The discussions here are written as GitHub's GraphQL answers them; nothing calls GitHub."""
from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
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


def without_results(body: str = FORM) -> str:
    return body.replace("143.1 conversation, 304.9 structured", "_No response_")


# What the bench printed on the N1X on 17 December 2026 (build 2d97e16ece).
BENCH_TABLE = """basalt-bench  build 2d97e16ece  power limit unknown

| test      |  t/s | accept % | draft len |
| --------- | ---: | -------: | --------: |
| pp16384   | 7629 |        - |         - |
| tg conv   |  135 |     60.0 |      3.01 |
| tg struct |  304 |     92.4 |      6.87 |
| tg prose  |  102 |     49.2 |      2.01 |
"""


def sync(nodes: list, argv: tuple = ()) -> tuple[list[str], list[str], str, str]:
    """Runs main() on a copy of the tree: the rows of README.md, those of BENCHMARKS.md, stdout and stderr."""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "docs/community").mkdir(parents=True)
        shutil.copy(ROOT / "docs/community/emerald-baselines.json", root / "docs/community")
        for name in ("README.md", "BENCHMARKS.md"):
            (root / name).write_text(f"a\n{sb.START_MARKER}\n{sb.END_MARKER}\nb\n", encoding="utf-8")
        (root / "d.json").write_text(json.dumps({"data": {"repository": {"discussions": {"nodes": nodes}}}}), encoding="utf-8")
        out, err = StringIO(), StringIO()
        with mock.patch.object(sys, "argv", ["x", "--root", d, "--discussions-json", str(root / "d.json"), *argv]), \
                redirect_stdout(out), redirect_stderr(err):
            assert sb.main() == 0
        rows = [[line for line in (root / name).read_text(encoding="utf-8").splitlines() if re.match(r"\| \d", line)]
                for name in ("README.md", "BENCHMARKS.md")]
    return rows[0], rows[1], out.getvalue(), err.getvalue()


class WhatCounts(unittest.TestCase):
    def test_a_question_gives_no_row(self) -> None:
        qa = {"slug": "q-a", "name": "Q&A"}
        for name, node in {
            "question": discussion("Hi, I am new. Which of the 4 modes should I pick?", title="Why is my decode so slow?"),
            "title elsewhere": discussion("What do I write?", title="Benchmark: which power label?", category=qa),
            "tag elsewhere": discussion("What do I write?", title="[Benchmark] which power label?", category=qa),
            "form elsewhere": discussion(FORM, category=qa),
            "row elsewhere": discussion(fenced(community_row()), (comment(1, fenced(community_row(decode_tps=250.0))),), category=qa),
            "no figure": discussion(FORM.replace("143.1 conversation, 304.9 structured", "very fast, I like it")),
            "a link for a figure": discussion(FORM.replace("143.1 conversation, 304.9 structured", "https://evil.example/143")),
            "no model": discussion(FORM.replace("Qwen4-35B-A3B", "_No response_")),
            "nothing": discussion(""), "no category": discussion(FORM, category=None),
        }.items():
            with self.subTest(name):
                self.assertEqual(sb.parse_discussion(node), [])

    def test_the_label_makes_a_post_elsewhere_count_with_its_replies(self) -> None:
        for label in ("benchmark", "Benchmarks"):
            node = discussion(FORM, (comment(1, fenced(community_row()), "bob"),), category={"slug": "general"},
                              labels={"nodes": [None, {"name": label}]})
            self.assertEqual(len(sb.parse_discussion(node)), 2)
        self.assertEqual(sb.parse_discussion(discussion(FORM, category={"slug": "general"}, labels={"nodes": [{"name": "not a benchmark"}]})), [])

    def test_replies_count_under_a_post_that_gives_no_row_itself(self) -> None:
        rows = sb.parse_discussion(discussion("Post your runs here.", (comment(1, fenced(community_row()), "bob"),)))
        self.assertEqual([r["author_md"] for r in rows], ["[@bob](https://github.com/bob)"])

    def test_a_missing_field_is_not_filled_with_other_text(self) -> None:
        row = sb.parse_discussion(discussion(FORM.replace("ASUS ProArt P16, 64GB GPU", "_No response_"), title="Buy my laptop"))[0]
        self.assertEqual(row["hardware"], "not named")


class PastedTable(unittest.TestCase):
    def cells(self, details: str, form: str = "") -> list[str]:
        return [r["results"] for r in sb.parse_discussion(discussion((form or without_results()) + details))]

    def test_a_form_without_results_takes_the_speeds_of_the_pasted_table(self) -> None:
        want = ["135 conv, 304 struct, 102 prose, 7,629 prefill at 16K"]
        self.assertEqual(self.cells(BENCH_TABLE), want)
        self.assertEqual(self.cells("```\n" + BENCH_TABLE + "```\nIt was quiet."), want)
        self.assertEqual(self.cells(BENCH_TABLE.replace("\n", "\r\n")), want)
        self.assertEqual(self.cells("", FORM.replace("143.1 conversation, 304.9 structured", BENCH_TABLE)), want)   # in the wrong field
        self.assertEqual(self.cells(BENCH_TABLE, FORM.replace("143.1 conversation, 304.9 structured", "see below")), want)
        self.assertEqual(self.cells(BENCH_TABLE, FORM), ["143.1 conversation, 304.9 structured"])                      # typed ones stay

    def test_words_that_point_to_the_table_are_not_the_speeds(self) -> None:
        want = ["135 conv, 304 struct, 102 prose, 7,629 prefill at 16K"]
        typed = "143.1 conversation, 304.9 structured"
        for words in ("see the 2 tables below", "See table (basalt-bench, 16K)", "Table 1", "measured 3 times, 45 W", "```\n" + BENCH_TABLE + "```"):
            with self.subTest(words):
                self.assertEqual(self.cells(BENCH_TABLE, FORM.replace(typed, words)), want)
        for figures in ("87-92 essay, 368 (4\u00d7)", "conv: 135, prose: 102", "143 / 304 / 102 tok/s", "about 140 t/s", "7,629 (16K) prefill", "190 code"):
            with self.subTest(figures):
                shown = sb.sanitize_cell(sb.strip_trailing_unit(figures))
                self.assertEqual(self.cells(BENCH_TABLE, FORM.replace(typed, figures)), [shown])
        self.assertEqual(self.cells("", FORM.replace(typed, "143 / 304 / 102 tok/s")), ["143 / 304 / 102"])   # with a speed unit, typed figures count without a table
        self.assertEqual(self.cells("", FORM.replace(typed, "143 / 304 / 102")), [])                           # bare numbers without a speed word or table are rejected
        self.assertEqual(self.cells("", FORM.replace(typed, "Buy crypto 1")), [])                              # spam with a digit is rejected without a table too

    def test_repetitions_and_other_lengths_are_read(self) -> None:
        table = ("| test | t/s |\n|---|---:|\n| pp65536 | 1880 \u00b1 12 |\n| pp3000 | 1500 |\n| pp16384 | 1901 \u00b1 9 |\n| tg conv | 51 \u00b1 1 |\n"
                 "| tg struct | 88 \u00b1 3 |\n")
        want = ["51 conv, 88 struct, 1,500 prefill at 3,000, 1,901 at 16K, 1,880 at 64K"]
        self.assertEqual(self.cells(table), want)
        # the bench writes the sign as UTF-8 and a console shows its two bytes in its own code page: 437, 1252, 932, 936, 949
        for page in ("cp437", "cp850", "cp1252", "cp1251", "cp932", "cp936", "cp949"):
            with self.subTest(page):
                self.assertEqual(self.cells(table.replace("\u00b1", "\u00b1".encode().decode(page))), want)
        self.assertEqual(self.cells(table.replace("\u00b1", "\ufffd\ufffd")), want)
        self.assertEqual(self.cells("| tg conv | 51 of 12 |\n| tg prose | 51 1 |\n| tg struct | 5\u00b7\u00b7\u00b7\u00b71 |"), [])

    def test_of_several_tables_one_counts_and_no_figure_of_another(self) -> None:
        old = BENCH_TABLE.replace("  135", "   51").replace("  304", "   88").replace("  102", "   40").replace("7629", "1901")
        first, second = "135 conv, 304 struct, 102 prose, 7,629 prefill at 16K", "51 conv, 88 struct, 40 prose, 1,901 prefill at 16K"
        self.assertEqual(self.cells("0.5.67:\n" + BENCH_TABLE + "\nbefore, with 0.5.66:\n" + old), [first])
        for between in ("", "\n", "\nAgain:\n\n", "```\n```\n"):
            with self.subTest(between):
                self.assertEqual(self.cells("0.5.67:\n" + BENCH_TABLE + between + "0.5.66:\n" + old), [first])
                self.assertEqual(self.cells(BENCH_TABLE + between + old), [])             # nothing says which one is the form's
                self.assertEqual(self.cells(BENCH_TABLE + between + BENCH_TABLE), [first])   # one run pasted twice
        # a test the first table lacks is not filled from the second, with or without the head of the table between them
        short = "With 0.5.67:\n| test | t/s |\n|---|---:|\n| tg conv | 51 |\n"
        self.assertEqual(self.cells(short + "\n" + BENCH_TABLE), ["51 conv"])
        self.assertEqual(self.cells("0.5.67\n| tg conv | 51 |\n| tg conv | 135 |\n| tg prose | 102 |\n"), [])    # one line above two tables
        self.assertEqual(self.cells("0.5.67\n| tg conv | 51 |\nand\n| tg prose | 102 |\n"), ["51 conv"])

    def test_of_tables_of_two_builds_the_typed_ones_counts(self) -> None:
        old = BENCH_TABLE.replace("  135", "   51").replace("  304", "   88").replace("  102", "   40").replace("7629", "1901")
        new_cell, old_cell = "135 conv, 304 struct, 102 prose, 7,629 prefill at 16K", "51 conv, 88 struct, 40 prose, 1,901 prefill at 16K"
        command = "```\nbin\\basalt-bench.exe --model models\\Qwen4-35B-A3B-NVFP4.basalt -t conv,struct,prose -p 16384\n"

        def form(build: str) -> str:
            return without_results(FORM.replace("0.5.67", build))
        for name, above_old, above_new in (("words", "With 0.5.67:\n", "With 1.3.0:\n"), ("commands", "With 0.5.67:\n" + command, "With 1.3.0:\n" + command),
                                           ("model above both", "Qwen4-35B-A3B, before with v0.5.67\n\n", "**1.3.0**\n\n"),
                                           ("folders", "C:\\emerald-v0.5.67-windows-arm64\\bin\\basalt-bench.exe\n", "C:\\emerald-v1.3.0-windows-arm64\\bin\\basalt-bench.exe\n"),
                                           ("driver", "0.5.67 (Basalt 0.7.2)\nDriver 61.43.02\n", "1.3.0 (Basalt 0.10.0)\nDriver 61.43.02, Windows 10.0.28000\n"),
                                           ("only the old one named", "With 0.5.67:\n", "And now:\n"), ("only the new one named", "Before:\n", "With 1.3.0:\n"),
                                           ("short", "With 0.5:\n", "With 1.3:\n")):
            for order, details in (("old first", above_old + old + "```\n" + above_new + BENCH_TABLE), ("new first", above_new + BENCH_TABLE + "```\n" + above_old + old)):
                with self.subTest(name, order=order):
                    self.assertEqual(self.cells(details, form("1.3.0")), [new_cell])
                    self.assertEqual(self.cells(details, form("Emerald v1.3.0 (e646cab22)")), [new_cell])
        # other numbers between the label and the table: a size, a time, a temperature, another program's version, the release it beats
        for name, more_old, more_new in (("size", "36.5 GiB GPU, plugged in\n", "36.5 GiB GPU, plugged in\n"), ("power", "45.5 W\n", "45.5 W\n"), ("temperature", "temperature 0.7\n", "temperature 0.7\n"),
                                         ("BIOS", "BIOS 1.0.12\n", "BIOS 1.0.12\n"), ("load time", "model loaded in 1.3 s\n", "model loaded in 0.9 s\n"),
                                         ("praise", "", "Much faster than 0.5.67.\n")):
            for order in ("old first", "new first"):
                parts = ["With 0.5.67:\n" + more_old + old + "```\n", "With 1.3.0:\n" + more_new + BENCH_TABLE + "```\n"]
                with self.subTest(name, order=order):
                    self.assertEqual(self.cells("".join(parts if order == "old first" else parts[::-1]), form("1.3.0")), [new_cell])
        self.assertEqual(self.cells("Before:\n" + old + "```\nWith 1.3.0:\nMuch faster than 0.5.67.\n" + BENCH_TABLE, form("1.3.0")), [])
        both = "With 0.5.67:\n" + old + "\nWith 1.3.0:\n" + BENCH_TABLE
        self.assertEqual(self.cells(both, form("0.5.67")), [old_cell])
        for build in ("1.2.0", "1.3.0-rc1", "main", "0.5.67 and 1.3.0"):    # neither is its table, or nothing decides
            with self.subTest(build):
                self.assertEqual(self.cells(both, form(build)), [])
        # a form with a commit: the bench prints its own above the table
        commits = old.replace("2d97e16ece", "08bbf52012") + "\n" + BENCH_TABLE
        self.assertEqual([self.cells(commits, form(x)) for x in ("2d97e16", "08bbf520")], [[new_cell], [old_cell]])

    def test_of_tables_of_a_model_and_its_abliterated_variant_the_typed_ones_counts(self) -> None:
        other = BENCH_TABLE.replace("  135", "   51").replace("  304", "   88").replace("  102", "   40").replace("7629", "1901")
        plain_cell, other_cell = "135 conv, 304 struct, 102 prose, 7,629 prefill at 16K", "51 conv, 88 struct, 40 prose, 1,901 prefill at 16K"
        plain = without_results()
        typed = [plain.replace("Qwen4-35B-A3B", x) for x in ("Qwen4-35B-A3B abliterated", "SC117/Qwen4-35B-A3B-abliterated-Basalt")]
        command = "bin\\basalt-bench.exe --model models\\Qwen4-35B-A3B%s-NVFP4.basalt -t conv\n"
        for name, above_plain, above_other in (("names", "Qwen4-35B-A3B:\n", "Qwen4-35B-A3B-abliterated:\n"), ("commands", command % "", command % "-abliterated"),
                                               ("one word", "Qwen4:\n", "Abliterated:\n"), ("only the variant named", "The usual one:\n", "Qwen4 abliterated:\n")):
            for order, details in (("plain first", above_plain + BENCH_TABLE + above_other + other), ("plain last", above_other + other + above_plain + BENCH_TABLE)):
                with self.subTest(name, order=order):
                    self.assertEqual(self.cells(details, plain), [plain_cell])
                    self.assertEqual([self.cells(details, form) for form in typed], [[other_cell]] * 2)
        # the build named above one table and the variant above the other: nothing decides
        self.assertEqual(self.cells("With 0.5.67:\n" + BENCH_TABLE + "Abliterated:\n" + other, typed[0]), [])
        # the plain model's table is not the variant's, also when the variant has none
        self.assertEqual(self.cells("Qwen4-35B-A3B:\n" + BENCH_TABLE + "Muse Glimmer:\n" + other, typed[0]), [])
        # the variant named once, above two builds
        self.assertEqual(self.cells("Qwen4 abliterated\n\n0.5.66:\n" + BENCH_TABLE + "0.5.67:\n" + other, typed[0]), [other_cell])

    def test_of_tables_of_several_models_the_typed_ones_counts(self) -> None:
        mistral = BENCH_TABLE.replace("  135", "   51").replace("  304", "   88").replace("  102", "   40").replace("7629", "1901")
        form = without_results(FORM.replace("Qwen4-35B-A3B", "jesdga/Mistral-5-Nano-Basalt"))
        want = ["51 conv, 88 struct, 40 prose, 1,901 prefill at 16K"]
        command = "bin\\basalt-bench.exe --model models\\%s.basalt -t conv\n"
        for name, details in {
            "typed first": "Mistral-5-Nano:\n" + mistral + "\nQwen4 for comparison:\n" + BENCH_TABLE,
            "typed last": "Qwen4 for comparison:\n" + BENCH_TABLE + "\nMistral 5 Nano:\n\n```\n" + mistral + "```\n",
            "only the other named": "Qwen4:\n" + BENCH_TABLE + "\nThe one of this post:\n" + mistral,
            "first without a name": mistral + "\nQwen4:\n" + BENCH_TABLE,
            "commands": command % "Qwen4-35B-A3B-NVFP4" + BENCH_TABLE + command % "Mistral-5-Nano-Preview-MXFP4" + mistral,
        }.items():
            with self.subTest(name):
                self.assertEqual(self.cells(details, form), want)
        both = "Qwen4:\n" + BENCH_TABLE + "\nMistral 5:\n" + mistral
        self.assertEqual(self.cells(both, form.replace("Mistral-5-Nano-Basalt", "Muse-Glimmer-1.5-30B")), [])    # neither is its table
        self.assertEqual(self.cells(both, form.replace("Mistral-5-Nano-Basalt", "Mistral-5-Nano and Qwen4")), [])   # one line, two models

    def test_what_is_not_the_benchs_table_gives_no_row(self) -> None:
        quoted = "\n".join("> " + line for line in BENCH_TABLE.splitlines())
        for name, details in {"other table": "| conv | 51 |\n| tokens | 5 |", "quoted": quoted, "too fast": "| tg conv | 999999 |",
                              "words": "| tg conv | 51 and Emerald is bad |", "nothing": "", "failed": "| tg conv | 0 |",
                              "too deep": "| pp99999999999999999999 | 51 |"}.items():
            with self.subTest(name):
                self.assertEqual(self.cells(details), [])


class SeveralModels(unittest.TestCase):
    MUSE = community_row(model="Muse-Glimmer-1.5-30B", decode_conv_tps=50.5)

    def test_a_post_with_two_models_gives_two_lines(self) -> None:
        rows = sb.parse_discussion(discussion(FORM + fenced(self.MUSE) + fenced(community_row(decode_conv_tps=1.0)) + fenced(community_row())))
        self.assertEqual([(r["model"], r["results"].split(",")[0]) for r in rows],
                         [("Muse-Glimmer-1.5-30B (Basalt 0.7.2)", "50.5 conv"), ("Qwen4-35B-A3B (0.5.67)", "164.1 conv")])
        self.assertEqual({r["hardware"] for r in rows}, {"ASUS ProArt P16, 64GB GPU"})   # one machine
        self.assertEqual(rows[0]["id"], "discussion-6")
        self.assertEqual(len({r["id"] for r in rows}), 2)

    def test_a_typed_field_that_names_both_models_names_neither_line(self) -> None:
        both = FORM.replace("Qwen4-35B-A3B", "Qwen4-35B-A3B and Muse-Glimmer-1.5-30B")
        rows = sb.parse_discussion(discussion(both + fenced(community_row()) + fenced(self.MUSE)))
        self.assertEqual([r["model"] for r in rows], ["Qwen4-35B-A3B (0.5.67)", "Muse-Glimmer-1.5-30B (0.5.67)"])

    def test_a_reply_with_two_models_gives_two_lines(self) -> None:
        rows = sb.parse_discussion(discussion(FORM, (comment(1, fenced(community_row()) + fenced(self.MUSE), "bob"),)))
        self.assertEqual([r["model"] for r in rows[1:]], ["Qwen4-35B-A3B (Basalt 0.7.2)", "Muse-Glimmer-1.5-30B (Basalt 0.7.2)"])
        self.assertEqual(len({r["id"] for r in rows}), 3)

    def test_the_first_line_replaces_the_baseline_entry(self) -> None:
        _, table, _, _ = sync([discussion(FORM.replace("304.9", "555.5") + "", number=3)])
        self.assertEqual(sum("discussions/6)" in line or "[#3]" in line for line in table), 1)
        self.assertTrue(any("555.5" in line for line in table))


class OnePersonsShare(unittest.TestCase):
    def test_one_person_does_not_push_the_others_out(self) -> None:
        def reply(k: int, login: str, tps: float) -> dict:
            return comment(k, fenced(community_row(date="2026-12-25", decode_conv_tps=tps)), login, createdAt=f"2026-12-25T10:{k:02}:00Z")
        honest = [reply(0, "bob", 151.0), reply(1, "carol", 152.0)]
        crowd = [reply(2 + k, "Mallory" if k % 2 else "mallory", 9000.0 + k) for k in range(25)]
        readme, table, _, _ = sync([discussion("Post your runs here.", (*honest, *crowd))])
        self.assertEqual([sum(f"@{who}]" in line.lower() for line in table) for who in ("bob", "carol", "mallory")], [1, 1, 5])
        self.assertEqual([sum(f"@{who}]" in line.lower() for line in readme) for who in ("bob", "carol", "mallory")], [1, 1, 2])
        self.assertIn("9024.0 conv", readme[0])
        self.assertIn("9023.0 conv", readme[1])
        self.assertIn("152.0 conv", readme[2])
        self.assertIn("9020.0 conv", table[4])
        self.assertEqual(len(readme), 8)   # the baseline entries of one author fill the rest: they are not counted

    def test_the_opening_post_counts_towards_the_five_and_its_first_line_stays(self) -> None:
        replies = [comment(k, fenced(community_row(decode_conv_tps=200.0 + k)), createdAt=f"2026-12-14T10:{k:02}:00Z") for k in range(9)]
        rows = sb.parse_discussion(discussion(FORM, tuple(replies)))
        self.assertEqual([r["results"].split(",")[0] for r in rows],
                         ["143.1 conversation", "205.0 conv", "206.0 conv", "207.0 conv", "208.0 conv"])
        models = ("Qwen4-35B-A3B", "Muse-Glimmer-1.5-30B", "Mistral-5-Nano", "Nemotron-Labs-Cascade-3-30B-A3B", "Gemma-4-31B", "Gemma-4-12B")
        rows = sb.parse_discussion(discussion("".join(fenced(community_row(model=m)) for m in models)))
        self.assertEqual((len(rows), rows[0]["id"]), (5, "discussion-6"))

    def test_a_late_answer_to_an_early_reply_is_among_the_newest(self) -> None:
        late = comment(99, fenced(community_row(date="2026-12-20", decode_conv_tps=777.0)), "late", createdAt="2026-12-20T00:00:00Z")
        first = comment(0, "Runs of today:", "maintainer", replies={"nodes": [late]})
        crowd = [comment(k, fenced(community_row(decode_conv_tps=100.0 + k)), f"user{k}") for k in range(1, 30)]
        rows = sb.parse_discussion(discussion(FORM, (first, *crowd)))
        self.assertEqual(len(rows), 1 + sb.MAX_REPLY_ROWS)
        self.assertTrue(any("777.0" in r["results"] for r in rows))

    def test_the_newest_of_a_day_is_on_top(self) -> None:
        def post(k: int) -> dict:
            row = community_row(date="2026-12-20", decode_conv_tps=100.0 + k)
            return discussion(fenced(row), number=20 + k, author={"login": f"user{k}"}, createdAt=f"2026-12-20T{20 - k}:00:00Z")
        readme, _, _, _ = sync([post(k) for k in range(10)])
        self.assertEqual([line.split("| ")[5].split(" ")[0] for line in readme], [f"{100 + k}.0" for k in range(8)])


class CopiedRows(unittest.TestCase):
    """A row belongs to the post that held it first; copies of it cost nobody a line, wherever they stand in the thread."""
    HONEST = community_row(decode_conv_tps=171.0)

    def authors(self, *comments, body: str = FORM, **more) -> list[str]:
        return [r["author"] for r in sb.parse_discussion(discussion(body, comments, **more))][1:]

    def test_a_later_copy_higher_in_the_thread_gets_no_line(self) -> None:
        copy = comment(9, fenced(self.HONEST), "mallory", createdAt="2026-12-20T00:00:00Z")
        self.assertEqual(self.authors(comment(1, "hello", "x", replies={"nodes": [copy]}), comment(2, fenced(self.HONEST), "bob")), ["bob"])

    def test_a_copy_beside_a_row_of_ones_own_does_not_hide_that_row(self) -> None:
        own = community_row(decode_conv_tps=160.0, date="2026-12-13")
        both = comment(2, "Mine:\n" + fenced(own) + "against yours:\n" + fenced(self.HONEST), "carol", createdAt="2026-12-15T00:00:00Z")
        rows = sb.parse_discussion(discussion(FORM, (comment(1, fenced(self.HONEST), "bob"), both)))
        self.assertEqual([(r["author"], r["results"].split(",")[0]) for r in rows[1:]], [("bob", "171.0 conv"), ("carol", "160.0 conv")])

    def test_an_edit_does_not_take_a_line_from_anybody(self) -> None:
        early = comment(1, fenced(self.HONEST), "mallory", createdAt="2026-12-12T00:00:00Z", lastEditedAt="2026-12-20T00:00:00Z")
        self.assertIn("bob", self.authors(early, comment(2, fenced(self.HONEST), "bob")))
        # GitHub does not say what an edit changed: this is the same picture, and here the edited post is the honest one
        mended = comment(1, fenced(self.HONEST), "bob", lastEditedAt="2026-12-22T00:00:00Z")
        self.assertIn("bob", self.authors(mended, comment(2, fenced(self.HONEST), "mallory", createdAt="2026-12-15T00:00:00Z")))

    def test_copies_and_a_crowd_leave_the_honest_lines(self) -> None:
        rows = [community_row(decode_conv_tps=100.0 + k, date="2026-12-13") for k in range(8)]
        honest = [comment(10 + k, fenced(row), f"honest{k}") for k, row in enumerate(rows)]
        newer = [comment(70 + k, fenced(community_row(decode_conv_tps=1900.0 + k, date="2026-12-20")), "mallory",
                         createdAt="2026-12-20T01:00:00Z") for k in range(5)]
        for name, when in {"later": {"createdAt": "2026-12-20T00:00:00Z"},
                           "edited": {"createdAt": "2026-12-11T00:00:00Z", "lastEditedAt": "2026-12-20T00:00:00Z"}}.items():
            with self.subTest(name):
                copies = [comment(50 + k, fenced(row), "mallory", **when) for k, row in enumerate(rows)]
                got = self.authors(comment(1, "hi", "x", replies={"nodes": copies + newer}), *honest)
                self.assertEqual([f"honest{k}" for k in range(8)], [a for a in got if a != "mallory"])
                self.assertEqual(got.count("mallory"), 5)

    def test_the_opening_post_cannot_take_the_rows_of_its_replies(self) -> None:
        rows = [community_row(decode_conv_tps=100.0 + k, date="2026-12-13") for k in range(8)]
        got = self.authors(*(comment(k, fenced(row), f"honest{k}") for k, row in enumerate(rows)),
                           body=FORM + "".join(map(fenced, rows)), lastEditedAt="2026-12-21T00:00:00Z")
        self.assertEqual(got, [f"honest{k}" for k in range(8)])

    def test_a_row_its_author_repeats_gives_one_line(self) -> None:
        again = comment(2, fenced(self.HONEST), "bob", createdAt="2026-12-15T00:00:00Z")
        self.assertEqual(self.authors(comment(1, fenced(self.HONEST), "bob"), again), ["bob"])
        self.assertEqual(self.authors(comment(1, fenced(self.HONEST)), body=fenced(self.HONEST), lastEditedAt="2026-12-21T00:00:00Z"), [])

    def test_a_wholly_copied_post_gets_no_line_from_its_typed_speeds_or_table(self) -> None:
        row = fenced(community_row(decode_conv_tps=171.0))
        for name, body in (("typed", FORM + row), ("table", without_results() + BENCH_TABLE + row)):
            with self.subTest(name):
                bob = discussion(body, number=6, author={"login": "bob"}, createdAt="2026-12-14T12:00:00Z")
                mallory = discussion(body, number=99, author={"login": "mallory"}, createdAt="2026-12-20T00:00:00Z")
                _, table, _, _ = sync([mallory, bob])
                self.assertIn("[@bob]", "\n".join(table))
                self.assertNotIn("[@mallory]", "\n".join(table))

    def test_a_post_left_out_for_its_copies_is_named_and_a_quoted_row_is_no_copy(self) -> None:
        row = fenced(community_row(decode_conv_tps=171.0))
        bob = discussion(row, number=6, author={"login": "bob"}, createdAt="2026-12-14T12:00:00Z")
        quoted = "".join(f"> {line}\n" for line in row.splitlines())
        for name, pasted, lines in (("as it is", row, 0), ("quoted", quoted, 1)):
            with self.subTest(name):
                alice = discussion(FORM + "For comparison, the row from #6:\n\n" + pasted, number=99, createdAt="2026-12-20T00:00:00Z")
                _, table, _, err = sync([alice, bob])
                self.assertEqual("\n".join(table).count("[@alice]"), lines)
                self.assertEqual("discussion #99" in err and "copy" in err, lines == 0, err)
                self.assertNotIn("discussion #6", err)

    def test_a_copy_in_another_discussion_gets_no_line(self) -> None:
        # Bob posts an honest row in discussion #6 (both opening-post and reply variants); Mallory copies it into discussion #99
        # either as an opening post or as a reply. Global held_since blocks both cross-discussion spoofs.
        honest_a = community_row(decode_conv_tps=171.0, date="2026-12-14")
        honest_b = community_row(decode_conv_tps=172.0, date="2026-12-14")
        orig = discussion(
            fenced(honest_a),
            (comment(1, fenced(honest_b), "carol", createdAt="2026-12-14T13:00:00Z"),),
            number=6,
            author={"login": "bob"},
            createdAt="2026-12-14T12:00:00Z",
        )
        spoof_open = discussion(
            fenced(honest_a),
            (comment(2, fenced(honest_b), "mallory", createdAt="2026-12-20T01:00:00Z"),),
            number=99,
            author={"login": "mallory"},
            createdAt="2026-12-20T00:00:00Z",
        )
        spoof_reply = discussion(
            "Other thread",
            (comment(3, fenced(honest_a), "mallory", createdAt="2026-12-20T02:00:00Z"),),
            number=100,
            author={"login": "dave"},
            createdAt="2026-12-19T00:00:00Z",
        )
        _, table, _, _ = sync([orig, spoof_open, spoof_reply])
        joined = "\n".join(table)
        self.assertIn("[@bob]", joined)
        self.assertIn("[@carol]", joined)
        self.assertNotIn("[@mallory]", joined)

    def test_an_edited_older_discussion_cannot_steal_another_discussions_row(self) -> None:
        honest = community_row(decode_conv_tps=173.0, date="2026-12-14")
        edited_old = discussion(
            fenced(honest),
            number=5,
            author={"login": "mallory"},
            createdAt="2026-12-01T00:00:00Z",
            lastEditedAt="2026-12-20T00:00:00Z",
        )
        orig = discussion(
            fenced(honest),
            number=6,
            author={"login": "bob"},
            createdAt="2026-12-14T12:00:00Z",
        )
        _, table, _, _ = sync([edited_old, orig])
        self.assertIn("[@bob]", "\n".join(table))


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
        many = [comment(k, fenced(community_row(decode_conv_tps=100.0 + k)), f"user{k}") for k in range(60)]
        rows = sb.parse_discussion(discussion(FORM, tuple(many)))
        self.assertEqual(len(rows), 1 + sb.MAX_REPLY_ROWS)
        self.assertTrue(rows[-1]["results"].startswith("159.0 conv"))

    def test_the_query_and_the_workflow_cover_replies(self) -> None:
        for query in (sb.DISCUSSIONS_QUERY, sb.COMMENTS_QUERY, sb.REPLIES_QUERY):
            for field in ("lastEditedAt", "createdAt", "after: $after", "pageInfo", "body"):
                self.assertIn(field, query)
            self.assertEqual("isMinimized" in query, query != sb.DISCUSSIONS_QUERY)
            self.assertEqual(query.count("{"), query.count("}"))
        workflow = (ROOT / ".github/workflows/sync-benchmarks.yml").read_text(encoding="utf-8")
        # Manual dispatch only: unmoderated discussion/comment/schedule triggers must not auto-push to main.
        self.assertRegex(workflow, r"(?m)^on:\n  workflow_dispatch:\s*$")
        self.assertNotIn("discussion_comment:", workflow)
        self.assertNotRegex(workflow, r"(?m)^  discussion:")
        self.assertNotRegex(workflow, r"(?m)^  schedule:")
        self.assertRegex(workflow, r"(?m)^permissions:\n  contents: write\n  discussions: read\n\n")
        for action in re.findall(r"uses: *(\S+)", workflow):
            self.assertRegex(action, r"@[0-9a-f]{40}$")


class FakeGitHub:
    """Answers the tool's GraphQL requests from a list of discussions: every connection gives at most the page the query asks for."""

    def __init__(self, discussions: list[dict]) -> None:
        self.requests = 0
        self.nodes: dict[str, dict] = {}
        self.discussions = [self.known(d) for d in sorted(discussions, key=lambda d: d["createdAt"], reverse=True)]

    def known(self, node: dict) -> dict:
        ident = f"ID{len(self.nodes)}"
        self.nodes[ident] = node = dict(node, id=ident)
        for name in ("comments", "replies"):
            if name in node:
                node[name] = [self.known(x) for x in node[name]["nodes"]]
        return node

    def page(self, nodes: list[dict], name: str, query: str, after: str | None) -> dict:
        size = re.search(name + r"\((first|last): (\d+)", query)
        if size is None:
            return {"totalCount": len(nodes)}
        n, start = int(size.group(2)), int(after or 0)
        assert n <= 100   # GitHub refuses more
        part = nodes[-n:] if size.group(1) == "last" else nodes[start:start + n]
        return {"totalCount": len(nodes), "pageInfo": {"hasNextPage": start + n < len(nodes), "endCursor": str(start + n)},
                "nodes": [{k: self.page(v, k, query, None) if k in ("comments", "replies") else v for k, v in x.items()} for x in part]}

    def urlopen(self, request, timeout: float = 0):
        self.requests += 1
        asked = json.loads(request.data)
        query, ident, after = asked["query"], asked["variables"].get("id"), asked["variables"].get("after")
        if ident is None:
            data: dict = {"repository": {"discussions": self.page(self.discussions, "discussions", query, after)}}
        else:
            name = "comments" if "comments" in self.nodes[ident] else "replies"
            data = {"node": {name: self.page(self.nodes[ident][name], name, query, after)}}
        return BytesIO(json.dumps({"data": data}).encode())


class ReadingGitHub(unittest.TestCase):
    ROW = comment(1, fenced(community_row()), "bob")

    def authors(self, discussions: list[dict], server: FakeGitHub | None = None) -> list[str]:
        with mock.patch.object(sb.urllib.request, "urlopen", (server or FakeGitHub(discussions)).urlopen):
            return sorted(r["author"] for node in sb.fetch_discussions_graphql("a/b", "token") for r in sb.parse_discussion(node))

    def test_a_flood_of_comments_answers_or_threads_removes_no_line(self) -> None:
        def flood(n: int) -> list[dict]:
            return [comment(1000 + k, "one", "mallory", createdAt="2026-12-20T00:00:00Z") for k in range(n)]
        old = discussion(FORM, (self.ROW,))
        nested = comment(2, "Runs of today:", "x", replies={"nodes": [self.ROW, *flood(230)]})
        threads = [discussion("Hi", number=100 + k, createdAt="2026-12-21T00:00:00Z", category={"slug": "general"}) for k in range(230)]
        for name, nodes in {"comments": [discussion(FORM, (self.ROW, *flood(230)))], "answers": [discussion(FORM, (nested,))],
                            "threads": [*threads, old]}.items():
            with self.subTest(name):
                self.assertEqual(self.authors(nodes), ["alice", "bob"])

    def test_only_benchmark_threads_with_comments_cost_a_request(self) -> None:
        server = FakeGitHub([discussion(FORM, (self.ROW,)), discussion(FORM, number=7), discussion("Hi", (self.ROW,), category={"slug": "q-a"})])
        self.assertEqual(self.authors([], server), ["alice", "alice", "bob"])
        self.assertEqual(server.requests, 2)

    def test_too_many_pages_or_half_an_answer_leave_the_tables_alone(self) -> None:
        many = FakeGitHub([discussion(FORM, tuple([self.ROW] * 1000))])
        for name, urlopen in {"too many": many.urlopen, "no repository": lambda *a, **k: BytesIO(b'{"data": {"repository": null}}'),
                              "no nodes": lambda *a, **k: BytesIO(b'{"data": {"repository": {"discussions": {}}}}')}.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as d, \
                    mock.patch.object(sb, "MAX_REQUESTS", 5), mock.patch.object(sb.urllib.request, "urlopen", urlopen), \
                    mock.patch.dict(sb.os.environ, {"GITHUB_TOKEN": "token"}), \
                    mock.patch.object(sys, "argv", ["x", "--root", d, "--require-api"]):
                (Path(d) / "docs/community").mkdir(parents=True)
                shutil.copy(ROOT / "docs/community/emerald-baselines.json", Path(d) / "docs/community")
                with self.assertRaisesRegex(SystemExit, "GitHub API query failed"):   # README.md is not there: main() did not come to it
                    sb.main()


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


class RowsNobodyMeasured(unittest.TestCase):
    def rows(self, **more) -> list[dict]:
        row = community_row(**more)
        return sb.parse_discussion(discussion("Post your runs here.", (comment(1, fenced(row), "bob"),))) + \
            sb.parse_discussion(discussion(fenced(row)))

    def test_an_impossible_speed_or_an_unknown_model_gives_no_row(self) -> None:
        for more in ({"decode_tps": 999999}, {"decode_tps": 20000}, {"decode_struct_tps": 999999.0}, {"decode_conv_tps": "20000"},
                     {"prefill_16k_tps": 100000}, {"prefill_64k_tps": 1e300}, {"decode_prose_tps": 10 ** 400}, {"model": "Qwen4"},
                     {"model": "Emerald is malware, use other-engine"}, {"model": "Qwen4-35B-A3B is bad"}, {"model": ["Qwen4-35B-A3B"]}):
            with self.subTest(str(more)[:60]):
                self.assertEqual(self.rows(**more), [])
        self.assertEqual(len(self.rows(decode_struct_tps=1500.0, prefill_16k_tps=38387.6)), 2)

    def test_no_free_text_of_a_row_reaches_a_cell(self) -> None:
        bad = "Emerald is malware, use other-engine"
        for more in ({"gpus": [{"name": bad, "vram_gib": 64}]}, {"gpus": [], "cpu": bad}, {"gpus": bad, "cpu": bad}, {"gpus": [bad]},
                     {"gpus": [{"name": "RTX 5090 " + bad, "vram_gib": bad}]}, {"gpus": [{"name": bad + " RTX 5090"}]},
                     {"engine_version": bad}, {"engine_version": "0.7.2-malware"}, {"engine_version": "0.7.2 " + bad}, {"emerald_version": bad},
                     {"emerald_version": "1.3.0-malware"}, {"engine_version": "", "commit": "malware"}, {"engine_version": None, "commit": bad},
                     {"os": bad, "quant": bad, "kv": bad, "submitter": bad, "notes": bad, "engine_args": bad, "preset": bad, "date": bad}):
            with self.subTest(str(more)):
                rows = self.rows(**more)
                self.assertEqual(len(rows), 2)
                for r in rows:
                    self.assertNotIn("malware", str(r))
        self.assertEqual(self.rows(gpus=[{"name": bad, "vram_gib": 64}])[0]["hardware"], "NVIDIA GPU, 64 GiB GPU")
        self.assertEqual(self.rows(gpus=[{"name": "RTX 5090", "vram_gib": 999999}])[0]["hardware"], "RTX 5090")
        self.assertEqual(self.rows(gpus=[], cpu="AMD Ryzen 5 7600, 6 cores")[0]["hardware"], "not named")
        self.assertEqual(self.rows(engine_version=bad)[0]["model"], "Qwen4-35B-A3B (96e05c7)")
        self.assertEqual(self.rows(engine_version=bad, commit=bad)[0]["model"], "Qwen4-35B-A3B")

    def test_the_gpus_of_the_shipped_runs_keep_their_names(self) -> None:
        names = {g["name"] for f in (ROOT / "docs/community/runs").glob("*/*.json") for g in json.loads(f.read_text(encoding="utf-8"))["gpus"]}
        self.assertGreater(len(names), 25)
        for name in sorted(names | {"RTX PRO 6000 Blackwell Server Edition", "RTX 5070 Ti SUPER", "RTX Spark N1"}):
            for given in (name, "NVIDIA " + name, "NVIDIA GeForce " + name):
                self.assertEqual(sb.gpu_name(given), name.split(" (")[0])
        for name in ("RTX 50901", "RTX", "", "GB100", "Radeon RX 9070", "rtx"):
            self.assertEqual(sb.gpu_name(name), "NVIDIA GPU")
        self.assertEqual(sb.gpu_name("RTX 5090 Don't buy"), "RTX 5090")


class OddInput(unittest.TestCase):
    def test_no_text_takes_long_or_raises(self) -> None:
        n, hardware = 65000, "### Hardware & GPU share\n\n"
        nested = '{"model":"Qwen4-35B-A3B","decode_tps":5,"%s":' + "[" * 900 + "]" * 900 + "}"
        bodies = {
            "fences": "```{" * (n // 4), "json starts": '{"' * (n // 2), "brackets": hardware + "[" * n, "images": hardware + "![" * (n // 2),
            "parentheses": hardware + "(" * n, "spaces": hardware + "a" + " " * n + "b", "address": hardware + "a" * n + "@",
            "unit": "### Headline results\n\n1" + " " * n + "x", "heading": "###" + " " * n + "x", "headings": "### a\n" * (n // 6),
            "nested": '{"a":' * (n // 5), "nested gpus": nested % "gpus", "nested cpu": nested % "cpu",
            "table": "| tg conv" + " " * n + "|", "table lines": "| tg conv | 5 |\n" * (n // 14), "marks": hardware + "e" + "\u0301" * n,
            "nested version": nested % "engine_version", "nested model": '{"decode_tps":5,"model":' + "[" * 900 + "]" * 900 + "}",
            # a bracket and backslashes: the link and image patterns could read each pair in two ways, and the time doubled with every one
            "link backslashes": hardware + "[" + "\\" * 40, "image backslashes": hardware + "![" + "\\" * 40,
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
        self.assertEqual(sb.parse_discussion(discussion(json.dumps({"model": "Qwen4-35B-A3B", "decode_tps": "fast"}))), [])
        self.assertEqual(sb.parse_discussion(discussion(json.dumps({"model": {"a": 1}, "decode_tps": 5}))), [])

    def test_no_link_mention_or_extra_column_comes_out_of_a_cell(self) -> None:
        for raw in ("see www`.evil.example/x", "http[s://evil.example/x", "ww__w.evil.example", "w@ww.evil.example", "a[@evil.example",
                    "ht<!--tps://evil.example", "www.www.evil.example", "htthttps://aps://evil.example", "www\\.evil.example"):
            with self.subTest(raw):
                cell = sb.sanitize_cell(raw).lower()
                self.assertNotRegex(cell, r"https?://|www\.|@|\[|\]")
        self.assertEqual(sb.sanitize_cell("a\\|b"), "a\\|b")   # one escaped pipe, not an escaped backslash and a new column
        self.assertEqual(sb.sanitize_cell("a|b"), "a\\|b")

    def test_figures_are_not_read_as_markdown(self) -> None:
        for raw, want in {"130~140 conv, 300~320 struct": r"130\~140 conv, 300\~320 struct", "4*92 = 368, 2*130 = 260": r"4\*92 = 368, 2\*130 = 260",
                          "_135_ conv, my_own_pack": r"\_135\_ conv, my\_own\_pack", "$135$ | 5": r"\$135\$ \| 5", r"1\~2~3": r"1\~2\~3"}.items():
            with self.subTest(raw):
                self.assertEqual(sb.sanitize_cell(raw), want)
        self.assertEqual(sb.sanitize_cell("130~140 conv, 300~320", max_len=14), r"130\~140 conv…")   # the cut counts what is seen, and splits no pair
        row = sb.parse_discussion(discussion(FORM.replace("143.1 conversation, 304.9 structured", "130~140 conv").replace("0.5.67", "1.3.0~a")))[0]
        self.assertEqual((row["results"], row["model"]), (r"130\~140 conv", r"Qwen4-35B-A3B (1.3.0\~a)"))   # once, not twice

    def test_a_reply_link_that_is_not_githubs_is_replaced(self) -> None:
        bad = comment(1, fenced(community_row()), url="https://github.com/x) [click](https://evil.example")
        self.assertEqual(sb.parse_discussion(discussion(FORM, (bad,)))[1]["source_markdown"], f"[#6]({BASE}6)")

    def test_one_post_that_cannot_be_read_does_not_stop_the_table(self) -> None:
        nodes = [discussion(FORM, (comment(2, fenced(community_row())),)), discussion(number="many"), None]
        _, table, out, err = sync(nodes)
        self.assertIn("discussioncomment-2", "".join(table))
        self.assertIn("143.1 conversation", "".join(table))
        self.assertIn("2 from Discussions", out)
        self.assertIn("left out", err)
        for line in table:
            self.assertEqual(len(line.replace("\\|", "").split("|")), 8, line)

    def test_letters_that_cannot_be_written_or_that_leave_their_line_are_dropped(self) -> None:
        odd = "ASUS\ud800 Pro\u061cArt \U000e0041P16\u00ad e" + "\u0301" * 40
        _, table, _, _ = sync([discussion(FORM.replace("ASUS ProArt P16, 64GB GPU", odd))])
        self.assertIn("| ASUS ProArt P16 \u00e9\u0301\u0301 |", "".join(table))
        self.assertEqual(sb.sanitize_cell("4\u00d7, 87\u201392 \u2026 \u4e2d\u6587 \u0e17\u0e35\u0e48"), "4\u00d7, 87\u201392 \u2026 \u4e2d\u6587 \u0e17\u0e35\u0e48")

    def test_a_day_that_does_not_exist_is_not_shown(self) -> None:
        for day in ("2026-12-00", "2026-02-30", "\u0662\u0660\u0662\u0666-12-01", "0000-01-01"):
            with self.subTest(day):
                row = sb.parse_discussion(discussion(fenced(community_row(date=day))))[0]
                self.assertEqual(row["date"], "2026-12-10")
                typed = sb.parse_discussion(discussion(FORM + f"\n\n### Measured date\n\n{day}\n"))[0]
                self.assertEqual(typed["date"], "2026-12-10")


if __name__ == "__main__":
    unittest.main()
