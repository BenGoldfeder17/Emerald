"""The decode fixtures are one prompt each, ending where the model starts answering.

    python3 -m unittest tools.test_bench_fixtures
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "data" / "bench"
# DeepSeek-V4.1 chat mode (thinking off): BOS, <User>, the text, <Assistant>, </think>; no end-of-sentence token
DEEPSEEK_BOS, DEEPSEEK_USER, DEEPSEEK_ASSISTANT, DEEPSEEK_THINK_END, DEEPSEEK_EOS = 0, 128803, 128804, 128822, 1
# Cascade-3, thinking off, no system text: <|im_start|>system, <|im_end|>, <|im_start|>user, then the text up to
# <|im_end|>, <|im_start|>assistant, <think></think>
CASCADE3_VOCAB = 131072
CASCADE3_OPEN, CASCADE3_CLOSE = [10, 25708, 1010, 11, 1010, 10, 3263, 1010], [11, 1010, 10, 1503, 19464, 1010, 12, 13]
QWEN_VOCAB_ARCHS = {"qwen35", "qwen35moe", "qwen4exp"}   # the files directly in data/bench are theirs


def ids(path: Path) -> list[int]:
    lines = [l for l in path.read_text().splitlines() if l.strip()]
    assert len(lines) == 1, f"{path}: one prompt per file"
    return [int(x) for x in lines[0].split(",")]


class Fixtures(unittest.TestCase):
    def test_every_decode_fixture_is_one_prompt_of_token_ids(self):
        for d in [BENCH, *sorted(p for p in BENCH.iterdir() if p.is_dir())]:
            for name in ("conv", "struct", "prose"):
                with self.subTest(dir=d.name, fixture=name):
                    self.assertTrue(all(i >= 0 for i in ids(d / f"{name}.ids")))

    def test_deepseek_fixtures_end_at_the_generation_header(self):
        for name in ("conv", "struct", "prose"):
            with self.subTest(fixture=name):
                t = ids(BENCH / "deepseek41" / f"{name}.ids")
                self.assertEqual(t[:2], [DEEPSEEK_BOS, DEEPSEEK_USER])
                self.assertEqual(t[-2:], [DEEPSEEK_ASSISTANT, DEEPSEEK_THINK_END])
                self.assertNotIn(DEEPSEEK_EOS, t)

    def test_every_model_with_a_vocabulary_of_its_own_has_its_four_files(self):
        table = (ROOT / "src" / "models" / "registry_table.cpp").read_text(encoding="utf-8")
        entries = re.findall(r'^    \{"[^"]+", "(\w+)", .*?(?:nullptr|"([\w-]+)")\},$', table, re.M)
        self.assertGreater(len(entries), 10)
        for arch in sorted({pack or arch for arch, pack in entries} - QWEN_VOCAB_ARCHS):
            for name in ("conv", "struct", "prose", "prefill"):
                with self.subTest(arch=arch, fixture=name):
                    self.assertTrue((BENCH / arch / f"{name}.ids").is_file())

    def test_cascade3_fixtures_are_whole_chats_in_its_own_vocabulary(self):
        folder = BENCH / "nemotronh"
        for name in ("conv", "struct", "prose"):
            with self.subTest(fixture=name):
                t = ids(folder / f"{name}.ids")
                self.assertEqual(t[:8], CASCADE3_OPEN)
                self.assertEqual(t[-8:], CASCADE3_CLOSE)
                self.assertLess(max(t), CASCADE3_VOCAB)
        parts = [[int(x) for x in line.split(",")] for line in (folder / "prefill.ids").read_text().split()]
        self.assertEqual(len(parts), 3)
        self.assertEqual(parts[0][:8], CASCADE3_OPEN)
        self.assertEqual(parts[2][-8:], CASCADE3_CLOSE)
        self.assertLess(max(map(max, parts)), CASCADE3_VOCAB)
        self.assertTrue(16384 * 0.85 < len(parts[1]) < 16384 * 1.15, len(parts[1]))


if __name__ == "__main__":
    unittest.main()
