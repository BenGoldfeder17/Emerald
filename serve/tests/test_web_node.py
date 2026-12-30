"""The page's own tests (test_web_*.cjs), run with node so that the server's suite covers the page too; skipped without node."""
import json
import shutil
import subprocess
import unittest
from pathlib import Path

from serve import config
from serve.router import Router
from serve.startup import Registry, Shared
from serve.tests.support import built_program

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

    def test_the_manual_says_whose_number_a_saved_chat_names(self):
        manual = (Path(__file__).parents[2] / "docs" / "console.md").read_text(encoding="utf-8")
        save = " ".join(manual.split("- **Save a chat:**")[1].split("\n- **")[0].split())
        self.assertIn("the version of Basalt", save)
        self.assertNotIn("the Emerald version", save)

    def test_a_saved_chat_names_the_number_of_the_engine_as_basalts(self):
        binary = built_program("basalt")
        if not binary.exists():
            self.skipTest("no built bin/basalt")
        shared = Shared(None)
        shared.build = config.engine_build_of(str(binary))      # as server.py does at the start
        self.assertTrue(shared.build)
        state = Router([], shared=shared, registry=Registry([("m", "m.basalt")])).starting_frame()      # what /api/state/stream sends
        script = Path(__file__).with_name("test_web_chat_details.cjs")
        r = subprocess.run([NODE, str(script), json.dumps(state)], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-3000:])


if __name__ == "__main__":
    unittest.main()
