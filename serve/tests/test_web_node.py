"""The page's own tests (test_web_*.cjs), run with node so that the server's suite covers the page too; skipped without node."""
import shutil
import subprocess
import unittest
from pathlib import Path

NODE = shutil.which("node")
SCRIPTS = sorted(Path(__file__).parent.glob("test_web_*.cjs"))


@unittest.skipUnless(NODE, "needs node")
class PageScripts(unittest.TestCase):
    def test_each_script_passes(self):
        self.assertTrue(SCRIPTS)
        for script in SCRIPTS:
            with self.subTest(script.name):
                r = subprocess.run([NODE, str(script)], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
                self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-3000:])


if __name__ == "__main__":
    unittest.main()
