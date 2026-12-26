"""Stands in for Hugging Face (and for a running Emerald) in run-scenarios.ps1. Loopback only.

    python -I stub_server.py <port> <folder> <request-log>

A path's last part names a file in <folder> (a .json only when it is a "redistrib_*.json" or config.json); Range is honoured. A file named "<name>.refuse" beside it holds a
user-agent prefix that gets a 503 for that file. One named "<name>.faults" holds a line for each of its next answers:
`cut:<bytes>` ends it early, `whole` ignores the Range, a number is the HTTP status it gets instead; then all is well.
Wrong answers with a status of success: `page` is a web page, as a network's sign-in page, `page-open` the same without its
length, `other` a part of a file of another size; `start` and `total` a part of the right length that says it is from another place, or of a
file of another size; `bare` is a page without any header, `plain` one that is named text/plain and does not
say its length, `binary` something else than the file, without its length. `open` is the file without its length, `open:<bytes>` ends that early.
/health and /v1/models answer from <folder>/models.json when it exists.
"""
import hashlib
import json
import os
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, FOLDER, LOG = int(sys.argv[1]), sys.argv[2], sys.argv[3]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def note(self, status: int) -> None:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"{self.command} {self.path} {status} {self.headers.get('User-Agent', '')}\n")

    def plain(self, status: int, body: bytes, kind: str = "text/plain") -> None:
        self.note(status)
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def next_fault(self, path: str) -> str:
        if self.command != "GET" or not os.path.isfile(path + ".faults"):
            return ""
        with open(path + ".faults", encoding="ascii") as f:
            lines = f.read().split()
        with open(path + ".faults", "w", encoding="ascii") as f:
            f.write("\n".join(lines[1:]))
        return lines[0] if lines else ""

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        name = os.path.basename(self.path.split("?")[0])
        models = os.path.join(FOLDER, "models.json")
        if self.path in ("/health", "/v1/models"):
            if not os.path.isfile(models):
                return self.plain(404, b"no")
            if self.path == "/health":
                return self.plain(200, b'{"status":"ok"}', "application/json")
            names = json.load(open(models, encoding="utf-8"))
            body = json.dumps({"object": "list", "data": [{"id": n, "object": "model"} for n in names]})
            return self.plain(200, body.encode(), "application/json")
        path = os.path.join(FOLDER, name)
        if not name or name.endswith((".refuse", ".faults")) or (name.endswith(".json") and name != "config.json" and not name.startswith("redistrib_")) or not os.path.isfile(path):
            return self.plain(404, b"no such file")
        if os.path.isfile(path + ".refuse"):
            if self.headers.get("User-Agent", "").startswith(open(path + ".refuse").read().strip()):
                return self.plain(503, b"refused")
        fault = self.next_fault(path)
        page = b"<html><body>Sign in to this network</body></html>"
        if fault == "page":
            return self.plain(200, page, "text/html; charset=utf-8")
        if fault == "page-open" or fault.split(":")[0] == "open":
            self.note(200)
            self.send_response(200)
            self.send_header("Content-Type", "text/html" if fault == "page-open" else "application/octet-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            body = page
            if fault != "page-open":
                with open(path, "rb") as f:
                    body = f.read(int(fault[5:] or -1))
            self.wfile.write(body)
            return None
        if fault in ("bare", "plain", "binary"):
            self.note(200)
            self.close_connection = True
            kind = {"bare": b"", "plain": b"Content-Type: text/plain\r\n", "binary": b"Content-Type: application/octet-stream\r\n"}[fault]
            return self.wfile.write(b"HTTP/1.0 200 OK\r\n" + kind + b"\r\n" + (page if fault != "binary" else b"\0\1\2\3" * 500_000))
        if fault == "other":
            start = int((self.headers.get("Range", "") or "bytes=0-")[6:].split("-")[0])
            self.note(206)
            self.send_response(206)
            self.send_header("Content-Length", "4")
            self.send_header("Content-Range", f"bytes {start}-{start + 3}/{start + 4}")
            self.end_headers()
            return self.wfile.write(b"next")
        if fault in ("start", "total"):
            start, size = int((self.headers.get("Range", "") or "bytes=0-")[6:].split("-")[0]), os.path.getsize(path)
            self.note(206)
            self.send_response(206)
            self.send_header("Content-Length", str(size - start))
            more = 7 if fault == "total" else 0
            self.send_header("Content-Range", f"bytes {start + (0 if more else 7)}-{size - 1}/{size + more}")
            self.end_headers()
            return self.wfile.write(b"\0x" * ((size - start) // 2) + b"x" * ((size - start) % 2))
        if fault.isdigit():
            return self.plain(int(fault), b"no")
        size = os.path.getsize(path)
        start, end, status = 0, size - 1, 200
        rng = "" if fault == "whole" else self.headers.get("Range", "")
        if rng.startswith("bytes="):
            a, _, b = rng[6:].partition("-")
            start, end, status = int(a or 0), int(b) if b else size - 1, 206
            if start >= size:
                return self.plain(416, b"")
        self.note(status)
        self.send_response(status)
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("ETag", '"' + hashlib.sha256(name.encode()).hexdigest() + '"')
        parts = self.path.split("/")
        self.send_header("X-Repo-Commit", parts[parts.index("resolve") + 1] if "resolve" in parts else "0" * 40)
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            if fault.startswith("cut:"):
                left = min(left, int(fault[4:]))
            while left > 0:
                block = f.read(min(left, 1 << 20))
                if not block:
                    break
                self.wfile.write(block)
                left -= len(block)
        if fault.startswith("cut:"):
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_RDWR)


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
