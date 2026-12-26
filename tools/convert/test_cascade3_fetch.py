"""installer/cascade3-fetch.py against a local server that stands in for the model hub: the whole path, a download that is
cut off, wrong contents, a failed conversion. No network and no model."""
from __future__ import annotations

import contextlib
import hashlib
import http.server
import importlib.util
import io
import json
import os
import re
import shutil
import ssl
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("cascade3_fetch", ROOT / "installer" / "cascade3-fetch.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)

REPO, REV = "maker/Model", "0123456789abcdef0123456789abcdef01234567"
SHARDS = [f"model-{i:05d}-of-00003.safetensors" for i in (1, 2, 3)]

# A stand-in for tools/convert/convert.py: the pack is the names and contents of the folder's files; `fail` in the
# Emerald folder makes it exit with 9.
CONVERTER = '''
import hashlib, pathlib, sys
a = sys.argv
ck, out = pathlib.Path(a[a.index("--checkpoint") + 1]), pathlib.Path(a[a.index("--out") + 1])
if (pathlib.Path(__file__).parent / "fail").exists():
    sys.exit(9)
names = sorted(p.name for p in ck.iterdir() if p.suffix in (".safetensors", ".json", ".jinja", ".md"))
out.write_text("".join(f"{n} {hashlib.sha256((ck / n).read_bytes()).hexdigest()}\\n" for n in names))
'''


class Hub(http.server.BaseHTTPRequestHandler):
    """`files`: name -> bytes. `cut`: name -> how many bytes to send before the connection is closed, once for each entry
    of the list. `refuse`: name (or "list") -> the answers to its next requests, a code to refuse with or None to serve.
    `ranges`: whether parts of a file are served. `wrong`: name (or "list") -> what answers its next requests instead of the
    file, with a status of success: "page", a web page as a network's sign-in page; "page-open", the same without its length;
    "bare", one without any header; "plain", one that is named text/plain, without its length; "binary", something else than the
    file, without its length; "other", a part of a file of another size; "start" and "total", a part of the right length that says
    it is from another place, or of a file of another size; "open", the file without its length; "moved", a page that sends on to the file,
    as the hub does for large ones; None, the file."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def instead(self, kind, b, m):
        page = b"<html><body>Sign in to this network</body></html>"
        if kind == "moved":
            self.send_response(302)
            self.send_header("Location", self.path)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Range", "bytes 1-2/3")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            return self.wfile.write(page)
        if kind == "other":
            start = int(m[1]) if m else 0
            return self.reply(206, b"next", None, f"bytes {start}-{start + 3}/{start + 4}")
        if kind in ("start", "total"):
            start, more = int(m[1]) if m else 0, 7 if kind == "total" else 0
            return self.reply(206, b"\0" * (len(b) - start), None, f"bytes {start + 7 - more}-{len(b) - 1}/{len(b) + more}")
        if kind == "bare":
            self.close_connection = True
            return self.wfile.write(b"HTTP/1.0 200 OK\r\n\r\n" + page)
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8" if kind.startswith("page") else
                         "text/plain" if kind == "plain" else "application/octet-stream")
        if kind == "page":
            self.send_header("Content-Length", str(len(page)))
        else:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(b if kind == "open" else b"\0\1\2\3" * 2_000_000 if kind == "binary" else page)

    def do_GET(self):
        s = self.server
        self.path = re.sub("^http://[^/]+", "", self.path)            # asked as a proxy: the whole address
        s.asked.append((self.path, self.headers.get("Range")))
        if self.path.startswith(f"/api/models/{REPO}/tree/{REV}"):
            if s.down:
                return self.send_error(503)
            if code := (s.refuse.get("list") or [None]).pop(0):
                return self.send_error(code)
            if kind := (s.wrong.get("list") or [None]).pop(0):
                return self.instead(kind, b"", None)
            tree = [{"type": "directory", "path": "scripts", "size": 0, "oid": "0"},
                    {"type": "file", "path": "scripts/x.json", "size": 3, "oid": "0"},
                    {"type": "file", "path": "safety.md", "size": 3, "oid": "0"}]
            for n, b in s.listed.items():
                f = {"type": "file", "path": n, "size": len(b), "oid": hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()}
                if n.endswith(".safetensors"):
                    f["lfs"] = {"oid": hashlib.sha256(b).hexdigest(), "size": len(b)}
                tree.append(f)
            return self.reply(200, json.dumps(tree).encode())
        name = self.path.rsplit("/", 1)[1]
        if self.path != f"/{REPO}/resolve/{REV}/{name}" or name not in s.files:
            return self.send_error(404)
        if code := (s.refuse.get(name) or [None]).pop(0):
            return self.send_error(code)
        b, start = s.files[name], 0
        m = re.fullmatch(r"bytes=(\d+)-", self.headers.get("Range") or "")
        if kind := (s.wrong.get(name) or [None]).pop(0):
            return self.instead(kind, b, m)
        if m and s.ranges:
            start = int(m[1])
        cut = s.cut.get(name)
        self.reply(206 if m and s.ranges else 200, b[start:], cut.pop(0) if cut else None,
                   f"bytes {start}-{len(b) - 1}/{len(b)}" if m and s.ranges else None)

    def reply(self, code, body, cut=None, content_range=None):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        if content_range:
            self.send_header("Content-Range", content_range)
        self.end_headers()
        self.wfile.write(body if cut is None else body[:cut])
        if cut is not None:
            self.wfile.flush()
            self.close_connection = True


@unittest.skipUnless(shutil.which("curl"), "needs curl")
class Cascade3FetchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "Emerald (new) folder"
        conv = self.root / "tools" / "convert"
        conv.mkdir(parents=True)
        (conv / "convert.py").write_text(CONVERTER, encoding="utf-8")
        self.fail_mark = conv / "fail"
        self.pack = self.root / "models" / "M-NVFP4.basalt"
        self.folder = self.pack.parent / ".cascade3-bf16"
        files = {n: bytes([i]) * 700_000 + n.encode() for i, n in enumerate(SHARDS)}
        files |= {n: f"content of {n}".encode() for n in F.REQUIRED}
        files["model.safetensors.index.json"] = b"{}"
        self.hub = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
        self.hub.files, self.hub.listed = dict(files), dict(files)
        self.hub.cut, self.hub.refuse, self.hub.asked, self.hub.ranges, self.hub.down = {}, {}, [], True, False
        self.hub.wrong = {}
        threading.Thread(target=self.hub.serve_forever, daemon=True).start()
        self.addCleanup(self.hub.server_close)
        self.addCleanup(self.hub.shutdown)
        for name, v in (("ENDPOINT", f"http://127.0.0.1:{self.hub.server_port}"), ("RETRY_SECONDS", 0.01),
                        ("PACK_BYTES", 1000), ("SPARE_BYTES", 1000), ("TRIES", 3)):
            p = mock.patch.object(F, name, v)
            p.start()
            self.addCleanup(p.stop)

    def run_it(self, *options):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = F.main([REPO, REV, str(self.root), str(self.pack), "--workers", "2", *options])
        return code, out.getvalue(), err.getvalue()

    def asked_for(self, name):
        return [r for p, r in self.hub.asked if p.endswith("/" + name)]

    def expected_pack(self):
        names = sorted(self.hub.listed)
        return "".join(f"{n} {hashlib.sha256(self.hub.listed[n]).hexdigest()}\n" for n in names)

    def test_download_convert_and_remove(self):
        with mock.patch.object(F, "hash_file", side_effect=AssertionError("fresh download should hash in flight")):
            code, out, err = self.run_it()
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.pack.read_text(), self.expected_pack())
        self.assertIn("README.md ", self.pack.read_text())           # the licence fields come from it
        self.assertEqual([p.name for p in self.pack.parent.iterdir()], [self.pack.name])
        self.assertIn("sizes and hashes as listed", out)
        self.assertEqual(self.asked_for("safety.md") + self.asked_for("x.json"), [])

    def test_download_only_does_not_require_pack_disk_space(self):
        total = sum(len(b) for b in self.hub.files.values())
        with mock.patch.object(F, "PACK_BYTES", 50_000_000), \
                mock.patch.object(F.shutil, "disk_usage", return_value=mock.Mock(free=total + 20_000_000)):
            code, _, err = self.run_it("--download-only")
            self.assertEqual((code, err), (0, ""))
            code_full, _, err_full = self.run_it()
            self.assertEqual(code_full, 5)
            self.assertIn("not enough free disk space", err_full)

    def test_keep_shards_and_a_second_run_downloads_nothing(self):
        self.assertEqual(self.run_it("--keep-shards")[0], 0)
        self.assertTrue(all((self.folder / n).is_file() for n in SHARDS))
        self.hub.asked.clear()
        self.hub.down = True                                          # and it needs no connection either
        with mock.patch.object(F, "hash_file", side_effect=AssertionError("read again")):
            code, out, err = self.run_it("--keep-shards")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual([p for p, _ in self.hub.asked if "/resolve/" in p], [])
        self.assertIn("using the one saved", out)

    def test_download_only(self):
        self.assertEqual(self.run_it("--download-only")[0], 0)
        self.assertFalse(self.pack.exists())
        self.assertEqual(self.run_it()[0], 0)
        self.assertTrue(self.pack.exists())

    def test_a_cut_connection_goes_on_inside_the_file(self):
        self.hub.cut = {SHARDS[1]: [300_000, 100_000]}
        code, _, err = self.run_it()
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.asked_for(SHARDS[1]), [None, "bytes=300000-", "bytes=400000-"])
        self.assertEqual(self.pack.read_text(), self.expected_pack())

    def test_giving_up_keeps_the_part_and_the_next_run_goes_on(self):
        self.hub.cut = {SHARDS[1]: [300_000, 0, 0, 0]}
        code, _, err = self.run_it()
        self.assertEqual(code, 3)
        self.assertIn("run this again", err)
        self.assertEqual((self.folder / (SHARDS[1] + ".part")).stat().st_size, 300_000)
        self.assertTrue((self.folder / SHARDS[0]).is_file())
        self.hub.asked.clear()
        self.assertEqual(self.run_it()[0], 0)
        self.assertEqual(self.asked_for(SHARDS[0]), [])
        self.assertEqual(self.asked_for(SHARDS[1]), ["bytes=300000-"])
        self.assertEqual(self.pack.read_text(), self.expected_pack())

    def test_a_server_without_ranges_starts_the_file_again(self):
        self.hub.ranges = False
        self.hub.cut = {SHARDS[0]: [300_000]}
        self.assertEqual(self.run_it()[0], 0)
        self.assertEqual(self.pack.read_text(), self.expected_pack())

    def test_a_server_without_ranges_that_cuts_every_time_is_given_up(self):
        self.hub.ranges = False
        self.hub.cut[SHARDS[1]] = [300_000] * 50
        code, _, err = self.run_it()
        self.assertEqual(code, 3, err)
        self.assertLess(len(self.asked_for(SHARDS[1])), 12)

    def test_a_page_of_the_network_keeps_what_arrived(self):
        """A sign-in page with a status of success, for a file that is partly here: asked once more, then it stops."""
        part = self.folder / (SHARDS[1] + ".part")
        self.hub.handle_error = lambda *a: None         # curl ends a connection whose answer does not begin where it asked
        for kind in "page", "page-open", "other", "start", "total":
            with self.subTest(kind=kind):
                self.hub.cut = {SHARDS[1]: [300_000]}
                self.hub.wrong = {SHARDS[1]: [None, kind, kind]}
                self.hub.asked.clear()
                code, _, err = self.run_it()
                self.assertEqual(code, 3, err)
                self.assertIn("a page of the network answered" if kind.startswith("page") else "something else than the expected file", err)
                self.assertIn("run this again", err)
                self.assertEqual(self.asked_for(SHARDS[1]), [None, "bytes=300000-", "bytes=300000-"])
                self.assertEqual(part.read_bytes(), self.hub.files[SHARDS[1]][:300_000])
                self.assertEqual(self.run_it()[0], 0)
                self.assertEqual(self.pack.read_text(), self.expected_pack())
                self.pack.unlink()

    def test_a_page_that_does_not_say_what_it_is_keeps_what_arrived(self):
        """Without a length or a name nothing but its bytes tells it from the file: the whole answer is asked for, and it has to
        begin like what is here."""
        part = self.folder / (SHARDS[1] + ".part")
        self.hub.handle_error = lambda *a: None
        for kind in "bare", "plain", "binary":
            with self.subTest(kind=kind):
                self.hub.cut = {SHARDS[1]: [300_000]}
                self.hub.wrong = {SHARDS[1]: [None] + [kind] * 4}
                self.hub.asked.clear()
                with mock.patch.object(F, "CHUNK", 100_000):
                    code, _, err = self.run_it()
                self.assertEqual(code, 3, err)
                self.assertIn("a page of the network answered" if kind == "plain" else "something else than the expected file", err)
                self.assertIn(f"delete {part}", err)
                self.assertEqual(self.asked_for(SHARDS[1]), [None, "bytes=300000-", None, "bytes=300000-", None])
                self.assertEqual(part.read_bytes(), self.hub.files[SHARDS[1]][:300_000])
                self.assertEqual(self.run_it()[0], 0)
                self.assertEqual(self.pack.read_text(), self.expected_pack())
                self.pack.unlink()

    def test_the_status_for_sign_in_pages_is_a_page(self):
        """HTTP 511, Network Authentication Required."""
        self.hub.refuse = {"list": [511], SHARDS[1]: [None, 511, None, 511, 511]}
        self.hub.cut = {SHARDS[1]: [300_000, 100_000]}
        code, _, err = self.run_it()
        self.assertEqual(code, 3)
        self.assertIn("a page of the network answered", err)
        self.assertEqual(len(self.asked_for(SHARDS[1])), 5)
        self.assertEqual((self.folder / (SHARDS[1] + ".part")).stat().st_size, 400_000)
        (self.folder / F.LISTING).unlink()
        self.hub.refuse = {"list": [511, 511]}
        code, _, err = self.run_it()
        self.assertEqual(code, 3)
        self.assertIn("a page of the network answered", err)

    def test_the_whole_file_without_its_length_goes_on_behind_what_is_here(self):
        self.hub.handle_error = lambda *a: None
        self.hub.cut = {SHARDS[1]: [300_000, 100_000]}
        self.hub.wrong = {SHARDS[1]: [None, "open", "bare", None, "open", "open"]}      # a page in between, then the file
        with mock.patch.object(F, "CHUNK", 70_000), mock.patch.object(F, "hash_file", side_effect=AssertionError("read again")):
            code, out, err = self.run_it()
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.asked_for(SHARDS[1]), [None, "bytes=300000-", None, "bytes=300000-", "bytes=400000-", None])
        self.assertIn("something else answered instead of the file", out)
        self.assertEqual(self.pack.read_text(), self.expected_pack())

    def test_a_page_before_the_first_byte_does_not_get_into_the_file(self):
        self.hub.handle_error = lambda *a: None         # curl ends a connection whose answer does not begin where it asked
        for kind in "page", "page-open", "other", "bare", "plain":
            with self.subTest(kind=kind):
                self.hub.wrong = {SHARDS[0]: [kind], SHARDS[1]: [None, kind], F.REQUIRED[0]: [kind]}
                self.hub.cut = {SHARDS[1]: [300_000]}
                with mock.patch.object(F, "hash_file", side_effect=AssertionError("read again")) if kind != "other" else \
                        contextlib.nullcontext():
                    code, out, err = self.run_it()
                self.assertEqual((code, err), (0, ""))
                self.assertIn("something else answered" if kind in ("other", "bare") else "a page of the network", out)
                self.assertEqual(self.pack.read_text(), self.expected_pack())
                self.pack.unlink()
        self.hub.wrong = {SHARDS[0]: ["page", "page"]}
        self.assertEqual(self.run_it()[0], 3)
        self.assertFalse((self.folder / (SHARDS[0] + ".part")).exists())

    def test_a_file_without_its_length_is_no_page(self):
        self.hub.handle_error = lambda *a: None         # curl ends a connection whose answer does not begin where it asked
        self.hub.wrong = {SHARDS[0]: ["open"], SHARDS[1]: [None, "open"], SHARDS[2]: ["moved", "open"]}
        self.hub.cut = {SHARDS[1]: [300_000]}
        code, _, err = self.run_it()
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.pack.read_text(), self.expected_pack())

    def test_a_page_instead_of_the_file_list(self):
        self.hub.wrong = {"list": ["page"]}
        code, _, err = self.run_it()
        self.assertEqual(code, 3)
        self.assertIn("a page of the network answered", err)

    def test_no_pause_after_a_connection_that_brought_something(self):
        self.hub.cut = {SHARDS[1]: [100_000, 100_000, 0, 0, 100_000]}
        with mock.patch.object(F.time, "sleep") as sleep:
            self.assertEqual(self.run_it()[0], 0)
        self.assertEqual([round(c.args[0], 3) for c in sleep.call_args_list], [0.02, 0.04])

    def test_the_proxy_windows_is_set_to_use(self):
        proxy = {"http": f"http://127.0.0.1:{self.hub.server_port}"}
        with mock.patch.object(F, "ENDPOINT", "http://hub.invalid"), mock.patch("urllib.request._opener", None), \
                mock.patch("urllib.request.getproxies", return_value=proxy), \
                mock.patch("urllib.request.proxy_bypass", return_value=False):
            code, _, err = self.run_it()
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.pack.read_text(), self.expected_pack())
        with mock.patch("urllib.request.getproxies", return_value=proxy), \
                mock.patch("urllib.request.proxy_bypass", return_value=True):
            self.assertNotIn("ALL_PROXY", F.proxy_environment("http://intranet/x"))

    def test_a_proxy_that_wants_a_sign_in_is_named_at_once(self):
        asked = []

        class Refuses(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                asked.append(self.command)
                self.send_response(407, "Who are you")
                self.send_header("Proxy-Authenticate", 'Basic realm="x"')
                self.send_header("Content-Length", "0")
                self.end_headers()

            do_CONNECT = do_GET

        proxy = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Refuses)
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        self.addCleanup(proxy.server_close)
        self.addCleanup(proxy.shutdown)
        self.folder.mkdir(parents=True)
        address = f"http://someone:s3cret@127.0.0.1:{proxy.server_port}"
        for scheme in "http", "https":
            files = [{"path": n, "size": 5, "git": "0"} for n in self.hub.listed]
            for saved in False, True:         # with the saved list it is curl that meets the proxy
                if saved:
                    (self.folder / F.LISTING).write_text(json.dumps({"key": f"{REPO}@{REV}", "files": files}), encoding="utf-8")
                with self.subTest(scheme=scheme, saved=saved), mock.patch.object(F, "ENDPOINT", f"{scheme}://hub.invalid"), \
                        mock.patch("urllib.request._opener", None), \
                        mock.patch("urllib.request.getproxies", return_value={scheme: address}), \
                        mock.patch("urllib.request.proxy_bypass", return_value=False), \
                        mock.patch.object(F.subprocess, "Popen", wraps=F.subprocess.Popen) as started:
                    asked.clear()
                    code, out, err = self.run_it()
                    self.assertEqual(code, 3)
                    self.assertIn("refused the sign-in (HTTP 407)", err)
                    self.assertIn("HTTPS_PROXY", err)
                    self.assertEqual(len(asked), 1 + saved)
                    self.assertEqual(started.call_count, int(saved))
                    self.assertNotIn("s3cret", out + err + str([c.args for c in started.call_args_list]))
            (self.folder / F.LISTING).unlink()

    @unittest.skipUnless(F.msvcrt, "the lock is Windows'")
    @unittest.skipUnless(os.name == "nt", "the certificates are made by Windows PowerShell")
    def test_a_proxy_that_refuses_every_tunnel(self):
        """HTTP 403 to the request for a tunnel is a refusal like the server's: two in a row end it."""
        asked = []

        class Forbids(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_CONNECT(self):
                asked.append(self.path)
                self.send_response(403)
                self.send_header("Content-Length", "0")
                self.end_headers()

        proxy = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Forbids)
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        self.addCleanup(proxy.server_close)
        self.addCleanup(proxy.shutdown)
        self.folder.mkdir(parents=True)
        files = [{"path": n, "size": 5, "git": "0"} for n in self.hub.listed]
        (self.folder / F.LISTING).write_text(json.dumps({"key": f"{REPO}@{REV}", "files": files}), encoding="utf-8")
        address = f"http://127.0.0.1:{proxy.server_port}"
        with mock.patch.object(F, "ENDPOINT", "https://hub.invalid"), mock.patch("urllib.request._opener", None), \
                mock.patch("urllib.request.getproxies", return_value={"https": address}), \
                mock.patch("urllib.request.proxy_bypass", return_value=False):
            code, _, err = self.run_it()
        self.assertEqual(code, 3, err)
        self.assertIn("HTTP 403", err)
        self.assertEqual(len(asked), 4)                  # the list twice, then the first file twice

    @unittest.skipUnless(os.name == "nt", "the certificates are made by Windows PowerShell")
    def test_a_network_that_signs_https_again(self):
        """The hub answers with a certificate whose root is not in Windows. Nothing is put there: Python gets the root from
        SSL_CERT_FILE, and curl, which knows only Windows' list, never does."""
        certs = Path(self.root.parent) / "certs"
        subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        str(ROOT / "installer" / "tests" / "make_certs.ps1"), "-Dir", str(certs)], check=True, timeout=120)
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(certs / "site.pem")
        self.hub.socket = tls.wrap_socket(self.hub.socket, server_side=True, do_handshake_on_connect=False)
        self.hub.handle_error = lambda *a: None                  # a client that did not want the certificate
        for trusted, lists, curls in (("", 0, 0), ("other.pem", 0, 0), ("root.pem", 1, 1)):
            with self.subTest(trusted=trusted), mock.patch.object(F, "ENDPOINT", f"https://localhost:{self.hub.server_port}"), \
                    mock.patch.dict(os.environ, {"SSL_CERT_FILE": str(certs / trusted) if trusted else ""}), \
                    mock.patch("urllib.request.getproxies", return_value={}), \
                    mock.patch.object(F.subprocess, "Popen", wraps=F.subprocess.Popen) as started:
                self.hub.asked.clear()
                code, _, err = self.run_it()
                self.assertEqual(code, 3)
                self.assertIn("does not trust the certificate", err)
                self.assertEqual((len(self.hub.asked), started.call_count), (lists, curls))

    def test_a_second_run_in_the_same_folder_is_refused(self):
        self.folder.mkdir(parents=True)
        with F.one_run(self.folder):
            code, _, err = self.run_it()
        self.assertEqual(code, 8)
        self.assertIn("another installer", err)
        self.assertEqual(self.hub.asked, [])
        self.assertEqual(self.run_it()[0], 0)
        self.assertEqual([p.name for p in self.pack.parent.iterdir()], [self.pack.name])

    def test_wrong_content_of_the_right_size(self):
        good = self.hub.files[SHARDS[2]]
        self.hub.files[SHARDS[2]] = b"x" + good[1:]
        code, _, err = self.run_it()
        self.assertEqual(code, 4)
        self.assertIn(SHARDS[2], err)
        self.assertFalse((self.folder / SHARDS[2]).exists())
        self.assertFalse(self.pack.exists())
        self.assertTrue((self.folder / SHARDS[0]).is_file())
        self.hub.files[SHARDS[2]] = good
        self.assertEqual(self.run_it()[0], 0)

    def test_a_wrong_shard_stops_the_run_before_the_next_one_is_downloaded(self):
        self.hub.files[SHARDS[0]] = b"x" + self.hub.files[SHARDS[0]][1:]
        for _ in range(3):
            self.assertEqual(self.run_it()[0], 4)
        self.assertEqual(self.asked_for(SHARDS[1]), [])

    def test_a_shard_that_arrived_is_not_read_again_when_the_next_one_fails(self):
        missing, check = self.hub.files.pop(SHARDS[1]), F.check

        def slow(*args):                        # a shard of 5 GB is not renamed and recorded in no time
            time.sleep(0.2)
            return check(*args)
        with mock.patch.object(F, "check", slow):
            self.assertEqual(self.run_it()[0], 3)
        self.hub.files[SHARDS[1]] = missing
        with mock.patch.object(F, "hash_file", side_effect=AssertionError("read again")):
            self.assertEqual(self.run_it()[0], 0)

    def test_a_checked_shard_that_went_bad_is_found_after_a_wrong_pack(self):
        self.assertEqual(self.run_it("--download-only")[0], 0)
        shard = self.folder / SHARDS[0]
        st = shard.stat()                       # a power cut before Windows had written its last blocks: size and time are right
        shard.write_bytes(b"x" * st.st_size)
        os.utime(shard, ns=(st.st_atime_ns, st.st_mtime_ns))
        want = hashlib.sha256(self.expected_pack().replace("\n", os.linesep).encode()).hexdigest()     # written as text
        self.assertEqual(self.run_it("--sha256", want)[0], 7)
        self.assertEqual(self.run_it("--sha256", want)[0], 0)
        self.assertEqual(self.pack.read_text(), self.expected_pack())

    def test_a_shard_changed_on_disk_is_downloaded_again(self):
        self.assertEqual(self.run_it("--download-only")[0], 0)
        for damage in (b"short", b"x" * len(self.hub.files[SHARDS[0]])):
            shard = self.folder / SHARDS[0]
            before = shard.stat().st_mtime_ns
            shard.write_bytes(damage)
            os.utime(shard, ns=(before + 10**9, before + 10**9))   # the test is quick enough to write in the same tick of the clock
            self.hub.asked.clear()
            code, out, _ = self.run_it("--download-only")
            self.assertEqual(code, 0)
            self.assertIn(SHARDS[0], out)
            self.assertEqual((self.folder / SHARDS[0]).read_bytes(), self.hub.files[SHARDS[0]])
            self.assertEqual([p.rsplit("/", 1)[1] for p, _ in self.hub.asked if "/resolve/" in p], [SHARDS[0]])

    def test_missing_file_on_the_server(self):
        del self.hub.files[SHARDS[1]]
        code, _, err = self.run_it()
        self.assertEqual(code, 3)
        self.assertIn("404", err)
        del self.hub.listed["README.md"]
        code, _, err = self.run_it()
        self.assertEqual(code, 4)
        self.assertIn("README.md", err)

    def test_one_refusal_is_asked_again(self):
        """HTTP 403 once: a proxy, or a signed address that ran out. What is here is kept and the next request goes on."""
        self.hub.cut = {SHARDS[1]: [300_000, 100_000]}
        self.hub.refuse = {"list": [403], SHARDS[1]: [None, 403, None, 403]}        # never twice in a row
        code, out, err = self.run_it()
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.asked_for(SHARDS[1]),
                         [None, "bytes=300000-", "bytes=300000-", "bytes=400000-", "bytes=400000-"])
        self.assertIn("HTTP 403", out)
        self.assertEqual(self.pack.read_text(), self.expected_pack())

    def test_refused_twice_in_a_row_stops_and_keeps_what_arrived(self):
        self.hub.cut = {SHARDS[1]: [300_000]}
        self.hub.refuse = {SHARDS[1]: [None, 403, 403]}
        code, _, err = self.run_it()
        self.assertEqual(code, 3, err)
        self.assertIn("HTTP 403", err)
        self.assertIn("run this again", err)
        self.assertEqual(len(self.asked_for(SHARDS[1])), 3)
        self.assertEqual((self.folder / (SHARDS[1] + ".part")).stat().st_size, 300_000)

    def test_a_file_list_refused_twice_stops(self):
        self.hub.refuse = {"list": [403, 403, 403]}
        code, _, err = self.run_it()
        self.assertEqual(code, 3, err)
        self.assertIn("403", err)
        self.assertEqual(len(self.hub.asked), 2)

    def test_no_file_list(self):
        self.hub.down = True
        code, _, err = self.run_it()
        self.assertEqual(code, 3)
        self.assertIn("file list", err)

    def test_failed_conversion_keeps_the_shards_and_the_old_pack(self):
        self.pack.parent.mkdir()
        self.pack.write_text("the old pack")
        self.fail_mark.touch()
        code, _, err = self.run_it()
        self.assertEqual(code, 6)
        self.assertIn("exit code 9", err)
        self.assertTrue(all((self.folder / n).is_file() for n in SHARDS))
        self.assertEqual(self.pack.read_text(), "the old pack")
        self.fail_mark.unlink()
        self.hub.asked.clear()
        self.assertEqual(self.run_it()[0], 0)
        self.assertEqual([p for p, _ in self.hub.asked if "/resolve/" in p], [])
        self.assertEqual(self.pack.read_text(), self.expected_pack())

    def test_pack_hash(self):
        code, _, err = self.run_it("--sha256", "0" * 64)
        self.assertEqual(code, 7)
        self.assertFalse(self.pack.exists())
        self.assertTrue(all((self.folder / n).is_file() for n in SHARDS))
        want = hashlib.sha256(Path(str(self.pack) + ".converting").read_bytes()).hexdigest()
        self.assertEqual(self.run_it("--sha256", want.upper())[0], 0)
        self.assertFalse(self.folder.exists())
        self.assertEqual([p.name for p in self.pack.parent.iterdir()], [self.pack.name])

    def test_not_enough_disk_space(self):
        with mock.patch.object(F.shutil, "disk_usage", return_value=mock.Mock(free=2_000_000)):
            code, _, err = self.run_it()
        self.assertEqual(code, 5)
        self.assertIn("not enough free disk space", err)
        self.assertEqual([p for p, _ in self.hub.asked if "/resolve/" in p], [])

    def test_a_file_held_by_another_program(self):
        real, held = F.os.replace, []

        def replace(old, new):
            if str(new).endswith(SHARDS[0]) and len(held) < self.times:
                held.append(new)
                raise PermissionError(13, "in use", str(old))
            return real(old, new)

        self.times = 1000
        with mock.patch.object(F.os, "replace", replace):
            code, _, err = self.run_it()
        self.assertEqual(code, 1)
        self.assertIn("run this again", err)
        self.assertEqual((self.folder / (SHARDS[0] + ".part")).stat().st_size, len(self.hub.files[SHARDS[0]]))
        held.clear()
        self.hub.asked.clear()
        self.times = 3
        with mock.patch.object(F.os, "replace", replace):
            self.assertEqual(self.run_it()[0], 0)
        self.assertEqual(self.asked_for(SHARDS[0]), [])              # it was complete
        self.assertEqual(self.pack.read_text(), self.expected_pack())

    def test_no_converter(self):
        (self.root / "tools" / "convert" / "convert.py").unlink()
        self.assertEqual(self.run_it()[0], 2)
        self.assertEqual(self.hub.asked, [])


if __name__ == "__main__":
    unittest.main()
