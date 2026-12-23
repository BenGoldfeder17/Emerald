"""The Emerald release a build names (cmake/emerald_version.cmake; basalt-bench writes it into a community row) is the one
README.md offers for download."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class EmeraldVersion(unittest.TestCase):
    def test_the_build_names_the_release_the_readme_offers(self):
        built = re.search(r'^set\(EMERALD_VERSION "(\d+\.\d+\.\d+)"\)$',
                          (ROOT / "cmake" / "emerald_version.cmake").read_text(encoding="utf-8"), re.M)
        offered = re.search(r"\[Download (\d+\.\d+\.\d+)\]\([^)]*/releases/tag/v(\d+\.\d+\.\d+)\)",
                            (ROOT / "README.md").read_text(encoding="utf-8"))
        self.assertIsNotNone(built)
        self.assertIsNotNone(offered)
        self.assertEqual({built[1]}, {offered[1], offered[2]})


if __name__ == "__main__":
    unittest.main()
