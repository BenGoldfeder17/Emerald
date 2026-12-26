"""The commands of the README's setup by hand ask for what the installer asks for."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ReadmeCommands(unittest.TestCase):
    def test_every_uv_sync_asks_for_the_python_of_the_installer(self):
        # plain `uv sync` takes a Python for x64 when it finds no other, and Windows on Arm then emulates the server
        lib = (ROOT / "installer" / "install-lib.ps1").read_text(encoding="utf-8")
        python = re.search(r'(?m)^\$script:UvPython = "([^"]+)"', lib).group(1)
        found = re.findall(r"uv sync[^`\n]*", (ROOT / "README.md").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(found), 4)
        self.assertEqual([c for c in found if f"--python {python} " not in c], [])


if __name__ == "__main__":
    unittest.main()
