"""A proxy for run-scenarios.ps1 (proxy-scenarios.ps1): CONNECT and plain requests, with or without a sign-in. Loopback only.

    python -I proxy_server.py <port> <request-log> <sign-in> [name] [password]

sign-in: none; basic (the name and password given here); ntlm or negotiate (whoever is signed in to Windows, checked by
Windows itself); deny (nobody gets in, whatever is sent); deny-basic (the same, and it offers only Basic).
A host name that ends in .test is this computer, so a request for one arrives nowhere unless it came through here.
The log has a line for each request: `<method> <address> <status> <sign-in>`. What a client sends to sign in is not kept.

With `--inspect <file.pem>` at the end (only with sign-in "none") it opens HTTPS as the proxies of some companies do: it answers for every
site with the certificate and key of that file, reads the requests and asks the real site (a .test name: this computer, by http).
The log then has `TLS <host> trusted|refused -` for each connection and `<method> https://<host>/<path> <status> -` for each request.

With `--closes 1.0` (or 1.1) at the end it answers in that version of HTTP and closes the connection after a 407 without saying so, but not
in the middle of a Windows sign-in, which belongs to one connection.
"""
import base64
import ctypes
import http.client
import select
import socket
import ssl
import sys
import urllib.parse
from ctypes import wintypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

INSPECT = None
if "--inspect" in sys.argv:
    INSPECT = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    INSPECT.load_cert_chain(sys.argv.pop())
    sys.argv.pop()
CLOSES = ""
if "--closes" in sys.argv:
    CLOSES = sys.argv.pop()
    sys.argv.pop()
PORT, LOG, SIGN_IN = int(sys.argv[1]), sys.argv[2], sys.argv[3]
NAME, PASSWORD = (sys.argv[4:] + ["", ""])[:2]
OFFERS = {"none": [], "basic": ["Basic"], "ntlm": ["NTLM"], "negotiate": ["Negotiate"], "deny": ["Negotiate", "NTLM", "Basic"],
          "deny-basic": ["Basic"]}[SIGN_IN]


class Handle(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_void_p), ("hi", ctypes.c_void_p)]


class Buffer(ctypes.Structure):
    _fields_ = [("size", wintypes.ULONG), ("kind", wintypes.ULONG), ("data", ctypes.c_void_p)]


class BufferDesc(ctypes.Structure):
    _fields_ = [("version", wintypes.ULONG), ("count", wintypes.ULONG), ("buffers", ctypes.POINTER(Buffer))]


class WindowsSignIn:
    """The server's side of a Windows sign-in (SSPI), for one connection."""

    def __init__(self, package: str):
        self.sspi, self.cred, self.ctx, self.begun = ctypes.WinDLL("secur32"), Handle(), Handle(), False
        r = self.sspi.AcquireCredentialsHandleW(None, ctypes.c_wchar_p(package), 1, None, None, None, None, ctypes.byref(self.cred),
                                                ctypes.byref(ctypes.c_longlong()))
        if r:
            raise OSError(f"AcquireCredentialsHandle: {r & 0xffffffff:#x}")

    def step(self, token: bytes) -> tuple[bool, bytes]:
        """(signed in, the answer for the client); (False, b"") when Windows refuses."""
        data, room = ctypes.create_string_buffer(token, len(token)), ctypes.create_string_buffer(65536)
        into = BufferDesc(0, 1, ctypes.pointer(Buffer(len(token), 2, ctypes.addressof(data))))
        answer = Buffer(65536, 2, ctypes.addressof(room))
        out = BufferDesc(0, 1, ctypes.pointer(answer))
        r = self.sspi.AcceptSecurityContext(ctypes.byref(self.cred), ctypes.byref(self.ctx) if self.begun else None, ctypes.byref(into), 0,
                                            16, ctypes.byref(self.ctx), ctypes.byref(out), ctypes.byref(wintypes.ULONG()),
                                            ctypes.byref(ctypes.c_longlong()))
        self.begun = True
        return (r == 0, room.raw[:out.buffers[0].size] if r in (0, 0x90312) else b"")


class Whole:
    """The answers' way into a TLS connection; every write sends all of it."""

    def __init__(self, connection: ssl.SSLSocket):
        self.write, self.closed = connection.sendall, False

    def flush(self):
        pass

    def close(self):
        self.closed = True


class Proxy(BaseHTTPRequestHandler):
    protocol_version = f"HTTP/{CLOSES or '1.1'}"
    inside = None             # (host, port) of the site whose HTTPS connection was opened
    signed_in = ""            # of this connection, as NTLM and Negotiate mean it
    windows = None

    def log_message(self, *a):
        pass

    def write_log(self, line: str) -> None:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def note(self, status: int) -> None:
        site = f"https://{self.inside[0]}" if self.inside else ""
        self.write_log(f"{self.command} {site}{self.path} {status} {self.signed_in or '-'}")

    def refuse(self, token: str = "") -> None:
        self.note(407)
        body = b"<html>The proxy wants to know who you are.</html>"
        self.send_response(407, "Proxy Authentication Required")
        for o in OFFERS:
            self.send_header("Proxy-Authenticate", 'Basic realm="test"' if o == "Basic" else f"{o} {token}".strip())
        self.send_header("Content-Length", str(len(body)))
        if CLOSES and token:
            self.send_header("Proxy-Connection", "keep-alive")       # .NET goes on over HTTP/1.0 only when it is said
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        if CLOSES:
            self.close_connection = not token

    def let_in(self) -> bool:
        if not OFFERS or self.signed_in:
            return True
        scheme, _, sent = self.headers.get("Proxy-Authorization", "").partition(" ")
        if SIGN_IN == "basic" and scheme == "Basic" and base64.b64decode(sent).decode("utf-8", "replace") == f"{NAME}:{PASSWORD}":
            self.signed_in = "basic"
            return True          # for this request; the next one has to say it again
        if SIGN_IN in ("ntlm", "negotiate") and scheme.lower() == SIGN_IN and sent:
            self.windows = self.windows or WindowsSignIn(scheme)
            done, answer = self.windows.step(base64.b64decode(sent))
            if done:
                self.signed_in = SIGN_IN
                return True
            self.refuse(base64.b64encode(answer).decode())
            return False
        self.refuse()
        return False

    @staticmethod
    def connect(host: str, port: int) -> socket.socket:
        return socket.create_connection(("127.0.0.1" if host.endswith(".test") else host, port), 30)

    def do_CONNECT(self):
        if not self.let_in():
            return
        host, _, port = self.path.rpartition(":")
        if INSPECT:
            return self.open_tls(host, int(port))
        try:
            up = self.connect(host.strip("[]"), int(port))
        except OSError:
            self.note(502)
            return self.send_error(502)
        self.note(200)
        self.send_response(200, "Connection established")
        self.end_headers()
        self.close_connection = True
        with up:
            pair = {self.connection: up, up: self.connection}
            while True:
                for s in select.select(list(pair), [], [], 120)[0] or [None]:
                    data = s.recv(65536) if s else b""
                    if not data:
                        return
                    pair[s].sendall(data)

    def open_tls(self, host: str, port: int) -> None:
        self.note(200)
        self.send_response(200, "Connection established")
        self.end_headers()
        try:
            self.connection = INSPECT.wrap_socket(self.connection, server_side=True)
            self.connection.settimeout(120)
            self.rfile, self.wfile = self.connection.makefile("rb"), Whole(self.connection)
            first = self.rfile.peek(1)       # with TLS 1.3 a client that does not trust the certificate says so only now
        except OSError:
            first = b""
        self.write_log(f"TLS {host} {'trusted' if first else 'refused'} -")
        self.inside, self.close_connection = (host, port), not first

    def finish(self):
        super().finish()
        if self.inside:
            self.connection.close()

    def plain(self):
        if not self.let_in():
            return
        to = urllib.parse.urlsplit(self.path)
        host, port = self.inside or (to.hostname or "", to.port or 80)
        try:
            if self.inside and not host.endswith(".test"):
                c = http.client.HTTPSConnection(host, port, timeout=60)
                c.connect()
            else:
                c = http.client.HTTPConnection(host, port, timeout=60)
                c.sock = self.connect(host, port)
        except OSError:
            self.note(502)
            return self.send_error(502)
        skip = ("proxy-authorization", "proxy-connection", "connection")
        c.request(self.command, to.path + ("?" + to.query if to.query else ""),
                  headers={k: v for k, v in self.headers.items() if k.lower() not in skip})
        r = c.getresponse()
        self.note(r.status)
        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() not in ("connection", "transfer-encoding", "server", "date"):
                self.send_header(k, v)
        if r.length is None:     # its end is the end of the connection
            self.send_header("Connection", "close")
        self.end_headers()
        try:
            while b := r.read1(1 << 20):
                self.wfile.write(b)
        except (OSError, http.client.HTTPException):
            pass
        if r.length:             # the file was cut off, so this answer is as well
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_RDWR)
        c.close()
        if SIGN_IN == "basic":
            self.signed_in = ""

    do_GET = do_HEAD = plain


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass                     # a client that went away


Server(("127.0.0.1", PORT), Proxy).serve_forever()
