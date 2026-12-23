"""The installer asks once more for a port that somebody had for a moment only (Get-PortUser in installer/common.ps1), as the
server does (serve/ports.py): another check at the same instant is no program that uses the port."""
import os
import socket
import subprocess
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.name == "nt", "the installer runs on Windows")
class PortUser(unittest.TestCase):
    def user_of(self, listen: bool, free_after: float | None) -> str:
        """What Get-PortUser says of a port this test holds; it lets go `free_after` seconds after the question."""
        powershell = Path(os.environ["SystemRoot"], "System32/WindowsPowerShell/v1.0/powershell.exe")
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            s.bind(("127.0.0.1", 0))
            if listen:
                s.listen(1)
            # in another folder than this one, whose own Python (it runs this test) the installer takes for Emerald's server
            script = (f". '{ROOT / 'installer/common.ps1'}'; $script:EmeraldRoot = 'C:\\no-such-folder'; Write-Output 'asks'; [Console]::Out.Flush(); "
                      f"$u = Get-PortUser '127.0.0.1' {s.getsockname()[1]}; if ($u -eq $null) {{ 'free' }} else {{ \"taken by $u\" }}")
            p = subprocess.Popen([str(powershell), "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.assertEqual(p.stdout.readline().strip(), "asks")
            if free_after is not None:
                threading.Timer(free_after, s.close).start()
            said = p.communicate(timeout=60)[0].strip()
        self.assertEqual(p.returncode, 0, said)
        return said

    def test_a_port_held_for_a_moment_is_free(self):
        self.assertEqual(self.user_of(listen=False, free_after=0.25), "free")

    def test_one_that_stays_taken_is_not(self):
        self.assertTrue(self.user_of(listen=False, free_after=None).startswith("taken by "))

    def test_a_listener_is_named(self):
        self.assertIn(f"(pid {os.getpid()})", self.user_of(listen=True, free_after=None))


if __name__ == "__main__":
    unittest.main()
