"""A taken port stops the start with a line the user can act on: the program that holds it, and the setting to change
where it was set (the configuration file's key, or the command line's option). `basalt doctor` and the server agree."""
from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest import mock
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import psutil

from serve import ROOT, doctor, ports
from serve.tests.test_doctor import free_port, run

ME = f"{psutil.Process().name()} (pid {os.getpid()})"


@contextlib.contextmanager
def taken():
    """A port another program (this test) listens on."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen(8)
        yield s.getsockname()[1]


@contextlib.contextmanager
def emerald():
    """A port on which a server answers /health the way ours does."""
    class Health(BaseHTTPRequestHandler):
        def do_GET(self):
            body = b'{"status": "ok", "service": "basalt"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    with HTTPServer(("127.0.0.1", 0), Health) as srv:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            yield srv.server_address[1]
        finally:
            srv.shutdown()


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.here = Path(self.dir.name)
        self.model = self.here / "m.basalt"
        self.model.write_bytes(b"x")
        self.engine = self.here / "basalt"
        self.engine.write_bytes(b"")
        self.config = self.here / "basalt_config.json"

    def configure(self, **server) -> str:
        self.config.write_text(json.dumps({"version": 2, "server": server, "models": [{"model": "m.basalt"}]}),
                               encoding="utf-8")
        return str(self.config)


class Doctor(Base):
    def lines(self, *more: str) -> list[str]:
        code, lines = run(["--tag", "basalt doctor", "--quiet", "--engine-bin", str(self.engine), *more])
        self.assertEqual(code, doctor.PROBLEMS, lines)
        self.assertEqual(len(lines), 1, lines)
        return lines

    def test_a_port_from_the_config_file_names_the_key_the_file_and_the_holder(self):
        with taken() as port:
            line = self.lines("--config", self.configure(port=port))[0]
        self.assertIn(f"port {port} on 127.0.0.1 is in use by {ME}", line)
        self.assertIn(f'set "port" under "server" in {self.config} to another number', line)
        self.assertNotIn("--port", line)

    def test_the_number_it_offers_is_free(self):
        for left in (2, 1, 0):                          # another program may take the offered port before we do
            with taken() as port:
                line = self.lines("--config", self.configure(port=port))[0]
            offered = int(line.split("for example ")[1].split(",")[0])
            self.assertNotEqual(offered, port)
            try:
                with socket.socket() as s:
                    s.bind(("127.0.0.1", offered))
                break
            except OSError:
                if not left:
                    raise

    def test_a_port_from_the_command_line_names_the_option(self):
        with taken() as port:
            for argv in (["--config", self.configure(port=free_port()), "--port", str(port)],
                         ["--config", self.configure(), f"--port={port}"],
                         ["--model", str(self.model), "--port", str(port)]):
                with self.subTest(argv=argv):
                    line = self.lines(*argv)[0]
                    self.assertIn(f"in use by {ME}", line)
                    self.assertRegex(line, r"give another with --port N \(for example --port \d+\)")
                    self.assertNotIn('under "server"', line)

    def test_a_web_port_from_the_config_file_names_its_key(self):
        with taken() as web:
            line = self.lines("--config", self.configure(**{"port": free_port(), "web-port": web}))[0]
        self.assertIn(f"port {web} on 127.0.0.1 is in use by {ME}", line)
        self.assertIn(f'set "web-port" under "server" in {self.config}', line)

    def test_our_own_server_on_the_web_port_is_not_a_stranger(self):
        with emerald() as web:
            code, lines = run(["--tag", "d", "--engine-bin", str(self.engine), "--config",
                               self.configure(**{"port": free_port(), "web-port": web})])
        self.assertEqual(code, 0, lines)
        self.assertIn(f"d: port {web} on 127.0.0.1: this server", lines)

    def test_a_holder_that_does_not_speak_http(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen(8)
            port = s.getsockname()[1]

            def talk():
                with contextlib.suppress(OSError):
                    while True:
                        c = s.accept()[0]
                        with c:
                            c.recv(1024)
                            c.sendall(b"220 hello\r\n")
            threading.Thread(target=talk, daemon=True).start()
            line = self.lines("--config", self.configure(port=port))[0]
        self.assertIn(f"port {port} on 127.0.0.1 is in use by", line)

    def test_an_address_this_computer_does_not_have_is_not_called_in_use(self):
        line = self.lines("--config", self.configure(host="192.0.2.1", port=free_port()))[0]
        self.assertIn("cannot listen on 192.0.2.1 port", line)
        self.assertNotIn("in use", line)


class Moment(unittest.TestCase):
    """Two checks at the same instant, or a program that is just ending: the port is taken, and nobody has it at the next look.

    Only the module's own `time` is replaced: a thread another test left behind (the one that follows a log) sleeps too, and would be counted."""

    @contextlib.contextmanager
    def tried_for(self, seconds):
        with socket.socket() as s:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            s.bind(("127.0.0.1", 0))        # held as another check holds it, without a listener
            port = s.getsockname()[1]
            timer = threading.Timer(seconds, s.close)
            timer.start()
            try:
                with mock.patch.object(ports, "holder", return_value=None):
                    yield port
            finally:
                timer.cancel()

    def check(self, port):
        ports.check_port(SimpleNamespace(config="", port=port, web_port=None), [], "port", "127.0.0.1", port)

    def test_a_port_held_for_a_moment_is_free(self):
        with self.tried_for(0.25) as port:
            self.check(port)

    def test_one_that_stays_taken_is_refused_soon(self):
        with self.tried_for(30) as port, mock.patch.object(ports, "time") as clock:
            with self.assertRaises(ports.PortRefused):
                self.check(port)
        self.assertEqual(sum(c.args[0] for c in clock.sleep.call_args_list), ports.TAKEN_LOOKS * ports.TAKEN_PAUSE)

    def test_a_program_that_has_it_is_named_at_once(self):
        with taken() as port, mock.patch.object(ports, "time") as clock:
            with self.assertRaisesRegex(ports.PortRefused, "in use by"):
                self.check(port)
        clock.sleep.assert_not_called()


class Holder(unittest.TestCase):
    def test_the_listener_is_known_by_having_no_peer_not_by_its_state(self):
        def socket_of(status, peer, pid):
            return SimpleNamespace(status=status, raddr=peer, pid=pid, laddr=SimpleNamespace(ip="127.0.0.1", port=5))
        # Windows build 28000 gives one listener LISTEN, NONE or CLOSE from one look to the next
        for state in ("LISTEN", "NONE", "CLOSE", "ESTABLISHED"):
            with self.subTest(state=state):
                table = [socket_of("LISTEN", ("127.0.0.1", 6), os.getpid() + 1), socket_of("TIME_WAIT", (), 0),
                         socket_of(state, (), os.getpid())]
                with mock.patch.object(psutil, "net_connections", return_value=table):
                    self.assertEqual(ports.holder("127.0.0.1", 5), ME)


class Server(Base):
    def refused(self, *argv: str) -> str:
        r = subprocess.run([sys.executable, "-m", "serve.server", "--mock-engine", *argv], cwd=ROOT,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 2, r.stderr)
        return r.stderr

    def test_a_port_from_the_config_file(self):
        with taken() as port:
            err = self.refused("--config", self.configure(port=port))
        self.assertIn(f"port {port} on 127.0.0.1 is in use by {ME}", err)
        self.assertIn(f'set "port" under "server" in {self.config}', err)
        self.assertNotIn("--port", err)

    def test_a_port_from_options_only(self):
        with taken() as port:
            err = self.refused("--port", str(port))
        self.assertIn(f"in use by {ME}", err)
        self.assertIn("--port N", err)

    def test_our_own_server_already_runs_there(self):
        with emerald() as port:
            err = self.refused("--config", self.configure(port=port))
        self.assertIn(f"an Emerald server already runs on port {port}", err)
        self.assertIn(ME, err)

    def test_an_address_this_computer_does_not_have(self):
        err = self.refused("--host", "192.0.2.1", "--port", str(free_port()))
        self.assertIn("cannot listen on 192.0.2.1 port", err)
        self.assertNotIn("in use", err)


if __name__ == "__main__":
    unittest.main()
