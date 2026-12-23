"""The Emerald release a build names (cmake/emerald_version.cmake; basalt-bench writes it into a community row) is the one
README.md offers for download."""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import check_benchmarks as cb  # noqa: E402


class EmeraldVersion(unittest.TestCase):
    def test_the_build_names_the_release_the_readme_offers(self):
        built = re.search(r'^set\(EMERALD_VERSION "(\d+\.\d+\.\d+)"\)$',
                          (ROOT / "cmake" / "emerald_version.cmake").read_text(encoding="utf-8"), re.M)
        offered = re.search(r"\[Download (\d+\.\d+\.\d+)\]\([^)]*/releases/tag/v(\d+\.\d+\.\d+)\)",
                            (ROOT / "README.md").read_text(encoding="utf-8"))
        self.assertIsNotNone(built)
        self.assertIsNotNone(offered)
        self.assertEqual({built[1]}, {offered[1], offered[2]})

    def test_the_checker_takes_the_version_and_rows_without_it(self):
        row = {"submitter": "a", "date": "2026-12-23", "commit": "abc1234", "engine_version": "0.10.0", "preset": "community-1",
               "model": "Nemotron-Labs-Cascade-3-30B-A3B", "gpus": [{"name": "RTX Spark N1X", "vram_gib": 36, "power_w": 80}],
               "ram_gib": 26, "os": "Windows", "quant": "NVFP4", "kv": "fp16", "prefill_16k_tps": 1.0, "prefill_64k_tps": 1.0,
               "decode_tps": 1.0}

        def problems(**more):
            out = []
            cb.check_row({**row, **more}, out.append)
            return out
        self.assertEqual(problems(), [])
        self.assertEqual(problems(emerald_version="1.2.0"), [])
        self.assertEqual(cb.row_id({**row, "emerald_version": "1.2.0"}), cb.row_id(row))
        self.assertIn('"engine_version": "0.10.0",\n  "emerald_version": "1.2.0",\n  "preset"',
                      cb.canonical_row({"emerald_version": "1.2.0", **row}))
        for bad in ("", 12, "x" * 65, "1.2\n"):
            self.assertEqual(len(problems(emerald_version=bad)), 1, bad)


if __name__ == "__main__":
    unittest.main()
