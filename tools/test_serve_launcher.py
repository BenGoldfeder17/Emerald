"""`basalt serve` hands the Python server its arguments, with MODEL.basalt and the --config/--model paths made absolute.

    BASALT_BIN=bin/basalt python3 -m unittest tools.test_serve_launcher
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from serve.tests.support import built_program

ENGINE = built_program("basalt", "BASALT_BIN").resolve()


@unittest.skipUnless(ENGINE.is_file(), "build bin/basalt first")
class ServeLauncher(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name).resolve()
        self.dir = d
        (d / "m.basalt").write_text("")
        (d / "c.json").write_text("{}")
        self.out = d / "argv.txt"
        self.stub = self.recorder()

    def recorder(self) -> Path:
        """A stand-in for Python that writes the arguments it is started with to self.out, one per line."""
        if os.name != "nt":
            stub = self.dir / "python"
            stub.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{self.out}"\n')
            stub.chmod(0o755)
            return stub
        # Windows starts no script by its first line, but it starts a .cmd file
        (self.dir / "record.py").write_text(
            "import sys\nfrom pathlib import Path\n"
            "Path(__file__).with_name('argv.txt').write_text('\\n'.join(sys.argv[1:]), encoding='utf-8')\n", encoding="utf-8")
        stub = self.dir / "python.cmd"
        stub.write_text(f'@"{sys.executable}" "%~dp0record.py" %*\n', encoding="oem")
        return stub

    def tearDown(self):
        self.tmp.cleanup()

    def served(self, *args: str) -> list[str]:
        # with the mock engine the launcher does not ask for a GPU, its driver or cuBLAS first
        r = subprocess.run([str(ENGINE), "serve", *args, "--mock-engine", "--python", str(self.stub)],
                           capture_output=True, text=True, cwd=self.dir)
        self.assertEqual(r.returncode, 0, r.stderr)
        argv = self.out.read_text(encoding="utf-8").splitlines()
        self.assertEqual(argv[:2], ["-m", "serve.server"])
        self.assertEqual(argv[2], "--engine-bin")
        self.assertEqual(argv[-1], "--mock-engine")
        return argv[4:-1]

    def test_option_values_pass_through(self):
        self.assertEqual(self.served("--config", "c.json", "--parallel", "4"), ["--config", str(self.dir / "c.json"), "--parallel", "4"])

    @unittest.skipUnless(os.name == "posix", "symlinks")
    def test_a_symlinked_config_keeps_its_name(self):
        # the server resolves the config's relative paths against the directory of this path: the link's, not its target's
        real = self.dir / "real"
        real.mkdir()
        (real / "c.json").write_text("{}")
        (self.dir / "link.json").symlink_to(real / "c.json")
        self.assertEqual(self.served("--config", "link.json"), ["--config", str(self.dir / "link.json")])

    def test_joined_paths_are_made_absolute(self):
        self.assertEqual(self.served("--config=c.json", "--model=m.basalt", "--parallel", "4"),
                         ["--config", str(self.dir / "c.json"), "--model", str(self.dir / "m.basalt"), "--parallel", "4"])

    def test_first_bare_argument_is_the_model(self):
        self.assertEqual(self.served("m.basalt", "--parallel", "4"), ["--model", str(self.dir / "m.basalt"), "--parallel", "4"])

    def test_later_bare_word_is_not_a_model(self):
        self.assertEqual(self.served("--max-context", "4096", "--parallel", "4", "--config", "c.json"),
                         ["--max-context", "4096", "--parallel", "4", "--config", str(self.dir / "c.json")])


if __name__ == "__main__":
    unittest.main()
