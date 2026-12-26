"""Downloads the BF16 checkpoint of NVIDIA Nemotron-Labs-Cascade-3-30B-A3B at a pinned revision, checks every file
against that revision's file list, converts it on this machine to an NVFP4 .basalt pack with tools/convert/convert.py,
and then removes the checkpoint (63 GB). Used by installer/install.ps1.

    python -I cascade3-fetch.py <repo> <revision> <emerald-root> <out-pack> [options]

    --keep-shards     keep the downloaded checkpoint after the conversion
    --download-only   stop after the download and its check; a later run goes on from there
    --sha256 HEX      the pack must have this SHA-256; checked before the checkpoint is removed
    --workers N       converter processes (default: one per processor, 2 to 12)

The checkpoint is kept in <folder of out-pack>/.cascade3-bf16. An interrupted download goes on inside the file where it
stopped: huggingface_hub 2.8 does not do that (it starts each unfinished file again), so Windows' own curl.exe reads the
files here (Python's TLS would do, but on this ARM64 build it takes a whole core for 45 MB/s). No failure removes the
checkpoint: run the same command again.

Exit codes: 0 done; 1 a file could not be read or written; 2 wrong arguments or an incomplete Emerald folder; 3 download
not finished; 4 a downloaded file is not the one the revision lists; 5 not enough free disk space; 6 conversion failed;
7 the pack is not the expected one or could not be put in place; 8 another run is at work in the same folder; 130 stopped
with Ctrl+C.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import fnmatch
import hashlib
import http.client
import json
import os
import pathlib
import re
import shutil
import ssl
import subprocess
import sys
import time
import urllib.parse
import urllib.request

try:
    import msvcrt
except ImportError:             # not Windows: no lock
    msvcrt = None
try:
    from _sha2 import sha256     # Python's own code: 375 MB/s here, where hashlib's OpenSSL build does 112
except ImportError:
    from hashlib import sha256

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
# What the converter reads: README.md holds the licence fields that go into the pack.
WANTED = ("model-*.safetensors", "*.json", "*.jinja", "README.md", "LICENSE*")
REQUIRED = ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja", "README.md")
LISTING, CHECKED = "revision-files.txt", "checked-files.txt"     # not *.json: they are not the checkpoint's
PACK_BYTES = 19_800_000_000      # the converted pack, for the free-space check
SPARE_BYTES = 1 << 30
CHUNK = 4 << 20
TRIES = 8                        # attempts in a row that bring no new byte before the download gives up
RETRY_SECONDS = 2.0              # the first pause; it doubles up to a minute
PROXY_REFUSED = ("the proxy refused the sign-in (HTTP 407). Set the variable HTTPS_PROXY to its address with your name and password "
                 "(http://name:password@proxy:port) and run this again.")
NOT_TRUSTED = ("this computer does not trust the certificate that the server answered with. A company network or a security program "
               "that opens encrypted connections has to have its own certificate installed in Windows. Ask whoever runs it, or "
               "use another network, and run this again. A wrong date on this computer has the same effect.")
PAGE_ANSWERED = ("a page of the network answered instead of the file ({}). Open any page in your browser, sign in, and run this again. "
                 "When no sign-in page appears, the network may block the address: use another one. What arrived is kept.")
OTHER_ANSWERED = ("the server sent something else than the expected file ({}). The file may have been replaced there: look for a newer "
                  "Emerald. Or the network answers in its place: open any page in your browser, and if you have to sign in there, do "
                  "so and run this again. What arrived is kept.")
# What curl says about the answer after its own messages: the server's code, the proxy's to the request for a tunnel, the length,
# the place in the file and the kind of what came.
ANSWER = "<%{http_code}><%{http_connect}><%header{content-length}><%header{content-range}><%{content_type}>"


class Stop(Exception):
    """Ends the run with this message and exit code."""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def say(message: str) -> None:
    print(message, flush=True)


def gb(n: float) -> str:
    return f"{n / 1e9:.1f} GB"


def trust() -> ssl.SSLContext | None:
    """Windows' own judgement of a certificate, which curl.exe goes by as well (truststore comes with huggingface_hub). Python
    itself also reads Windows' list, but since 3.13 it refuses root certificates without key identifiers, which some
    companies have. SSL_CERT_FILE adds to the list, as it does in Python."""
    try:
        import truststore
    except ImportError:
        return None
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    if more := os.environ.get("SSL_CERT_FILE"):
        with contextlib.suppress(OSError):
            context.load_verify_locations(more)
    return context


def read_json(url: str):
    with urllib.request.urlopen(url, timeout=60, context=trust()) as r:
        return json.load(r)


def revision_files(repo: str, revision: str, folder: pathlib.Path) -> list[dict]:
    """The wanted files of the revision: [{path, size, sha256 or git}]. Kept in the folder, so that a complete download
    converts without a connection."""
    saved = folder / LISTING
    key = f"{repo}@{revision}"
    url = f"{ENDPOINT}/api/models/{repo}/tree/{revision}?recursive=true"
    try:
        try:
            tree = read_json(url)
        except OSError as e:                # a 403 or 511 is asked once more, as for a file
            if not re.search(r"(?<![\w-])(403|511)(?![\w-])", str(e)):
                raise
            say(f"the file list was refused ({e}); asking once more")
            time.sleep(RETRY_SECONDS)
            tree = read_json(url)
        files = []
        for f in tree:
            path = f.get("path", "")
            if f.get("type") == "file" and "/" not in path and any(fnmatch.fnmatchcase(path, w) for w in WANTED):
                sha = (f.get("lfs") or {}).get("oid")
                files.append({"path": path, "size": int(f["size"]), **({"sha256": sha} if sha else {"git": f["oid"]})})
        files.sort(key=lambda f: (f["path"].endswith(".safetensors"), f["path"]))      # the small files first
    except (OSError, ValueError, KeyError, http.client.HTTPException) as e:
        refused = re.search(r"(?<![\w-])407(?![\w-])", str(e))      # "HTTP Error 407: ...", "Tunnel connection failed: 407 ..."
        try:
            old = json.loads(saved.read_text(encoding="utf-8"))
            if old["key"] == key:
                say(f"the file list could not be read from {ENDPOINT} ({e}); using the one saved by the last run")
                return old["files"]
        except (OSError, ValueError, KeyError):
            pass
        if refused:
            raise Stop(3, PROXY_REFUSED) from None
        if isinstance(getattr(e, "reason", e), ssl.SSLCertVerificationError):
            raise Stop(3, NOT_TRUSTED) from None
        if re.search(r"(?<![\w-])511(?![\w-])", str(e)):      # Network Authentication Required: the status made for sign-in pages
            raise Stop(3, PAGE_ANSWERED.format("HTTP 511")) from None
        if isinstance(e, json.JSONDecodeError):
            raise Stop(3, PAGE_ANSWERED.format("no file list")) from None
        raise Stop(3, f"the file list of {repo} at {revision[:12]} could not be read from {ENDPOINT} ({e}). "
                      "Check the connection and run this again.") from None
    names = [f["path"] for f in files]
    shards = [n for n in names if n.endswith(".safetensors")]
    want = int(shards[0].split("-of-")[1].split(".")[0]) if shards else 0
    missing = [n for n in REQUIRED if n not in names]
    if missing or not shards or len(shards) != want:
        raise Stop(4, f"{repo} at {revision[:12]} does not list the files the converter needs "
                      f"(missing: {', '.join(missing) or 'none'}; shards: {len(shards)} of {want}).")
    saved.write_text(json.dumps({"key": key, "files": files}), encoding="utf-8")
    return files


def digest_for(f: dict):
    """The hash the revision lists for this file: SHA-256 for a large file, the git blob id for a small one."""
    return sha256() if "sha256" in f else hashlib.sha1(b"blob %d\0" % f["size"])


def listed_hash(f: dict) -> str:
    return f.get("sha256") or f["git"]


def rename(old: pathlib.Path, new: pathlib.Path) -> None:
    """os.replace, tried for ten seconds: a virus scanner may hold a file that was just written."""
    for left in range(20, -1, -1):
        try:
            return os.replace(old, new)
        except PermissionError:
            if left == 0:
                raise
            time.sleep(RETRY_SECONDS / 4)


def hash_file(path: pathlib.Path, h):
    with open(path, "rb") as s:
        while b := s.read(CHUNK):
            h.update(b)
    return h


class Checked:
    """Which files were already compared with the revision's hashes (by size and time of the file), so that a second
    run does not read 63 GB again."""

    def __init__(self, folder: pathlib.Path):
        self.file = folder / CHECKED
        try:
            self.seen = json.loads(self.file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.seen = {}

    @staticmethod
    def stamp(path: pathlib.Path, f: dict) -> list:
        s = path.stat()
        return [s.st_size, s.st_mtime_ns, listed_hash(f)]

    def has(self, path: pathlib.Path, f: dict) -> bool:
        return self.seen.get(f["path"]) == self.stamp(path, f)

    def add(self, path: pathlib.Path, f: dict) -> None:
        self.seen[f["path"]] = self.stamp(path, f)
        self.file.write_text(json.dumps(self.seen), encoding="utf-8")


class Progress:
    def __init__(self, total: int, have: int):
        self.total, self.have, self.fresh = total, have, 0
        self.t0 = self.last = time.monotonic()

    def add(self, n: int) -> None:
        self.have += n
        self.fresh += n
        now = time.monotonic()
        if now - self.last >= 15:
            self.last = now
            rate = max(1.0, self.fresh / (now - self.t0))
            say(f"  {gb(self.have)} of {gb(self.total)} ({100 * self.have // self.total}%), {rate / 1e6:.0f} MB/s, "
                f"about {(self.total - self.have) / rate / 60:.0f} min left")


@contextlib.contextmanager
def one_run(folder: pathlib.Path):
    """Holds <folder>.lock while it lasts: two runs at once would both write to the same unfinished file. Raises Stop."""
    path = folder.with_name(folder.name + ".lock")
    with open(path, "a+b") as f:
        if msvcrt:
            try:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise Stop(8, f"another installer is already downloading or converting Cascade-3 in {folder.parent}. Let it "
                              "finish, or end it, and run this again.") from None
        try:
            yield
        finally:
            if msvcrt:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    with contextlib.suppress(OSError):
        path.unlink()


def proxy_environment(url: str) -> dict[str, str]:
    """curl's environment, with the proxy this computer uses. curl itself reads only the *_proxy variables; the one set in
    Windows (or by a VPN client) is where urllib finds it. Not an option of the command: its address may hold a password,
    and every program can read a command line. install.ps1 sets a proxy of its own here, which signs in to the real one."""
    parts, proxies = urllib.parse.urlsplit(url), urllib.request.getproxies()
    proxy = proxies.get(parts.scheme) or proxies.get("all")
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    return env | {"ALL_PROXY": proxy} if proxy and not urllib.request.proxy_bypass(parts.hostname or "") else env


def curl_path() -> str:
    own = pathlib.Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "curl.exe"
    found = str(own) if own.is_file() else shutil.which("curl")
    if not found:
        raise Stop(2, "curl.exe, which is part of Windows 11, was not found; it does the download.")
    return found


def size_of(path: pathlib.Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def came(length: str, kind: str) -> str:
    """What an answer says that it is, for a message."""
    return (kind.split(";")[0].strip() or "something without a type") + (f", {length} bytes" if length else "")


def is_page(what: str) -> bool:
    """Whether to call it a page of the network: what comes as text. Anything else is only not the expected file."""
    return re.match(r"text/|application/([a-z.+-]*\+)?(xhtml|json|xml)\b|HTTP 511", what, re.IGNORECASE) is not None


def is_text(path: pathlib.Path) -> bool:
    """Whether a file begins as plain text. No shard does: its first 8 bytes are a number."""
    with open(path, "rb") as s:
        head = s.read(1024)
    return bool(head) and not re.search(rb"[\x00-\x08\x0e-\x1a\x1c-\x1f]", head)


def wrong_answer(code: str, length: str, place: str, kind: str, pos: int, size: int) -> str:
    """What came, in words, when an answer with a status of success is not the file from `pos` on: a sign-in or block page of the
    network, say. A 200 with the whole file instead of its rest is right. "" for the file, and when nothing tells: a whole
    file without its length, which `fetch` judges by its bytes."""
    if code not in ("200", "206"):
        return ""
    html = kind.lower().startswith(("text/html", "application/xhtml"))
    if code == "206" and (m := re.fullmatch(r"\s*bytes\s+(\d+)-\d+/(\d+|\*)\s*", place)):
        wrong = int(m[1]) != pos or m[2] not in (str(size), "*")
    elif length.strip().isdigit():
        wrong = int(length) != (size - pos if code == "206" else size)
    else:
        wrong = html or code == "206"               # a part that says neither its place nor its length
    return came(length, kind) if wrong else ""


def fetch(curl: str, url: str, part: pathlib.Path, size: int, progress: Progress, hasher_factory=None) -> str | None:
    """The bytes of one file into `part`, going on from the ones an earlier run left there. When starting from byte 0
    with `hasher_factory`, hashes bytes in flight and returns the hex digest so `check()` need not re-read the file from
    disk. Raises Stop."""
    name = part.name[:-len(".part")]
    if size_of(part) > size:
        part.unlink()
    if size_of(part):
        say(f"  {name}: going on at {gb(size_of(part))} of {gb(size)}")
    failures, best, whole, proxy = 0, size_of(part), False, proxy_environment(url)
    h = hasher_factory() if hasher_factory is not None and best == 0 else None
    hashed, refused = 0, 0
    again = False                                   # the next request is for the whole file, whose bytes up to `pos` are here
    while (pos := size_of(part)) < size:
        if pos != hashed:
            h = None
        # -q: no .curlrc; --speed-*: a connection that brings under 1 kB/s for a minute is given up and opened again;
        # --ssl-revoke-best-effort: a proxy that blocks the certificates' revocation servers is no reason to stop (every
        # file's hash is checked). The bytes come through a pipe: when this process is ended, curl ends too, and no other
        # program writes the file.
        cmd = [curl, "-q", "--fail", "--location", "--silent", "--show-error", "--connect-timeout", "30", "--speed-limit", "1000",
               "--speed-time", "60", "--ssl-revoke-best-effort", "--continue-at", str(0 if again else pos), "--output", "-",
               "--write-out", "%{stderr}" + ANSWER, url]
        full, skip, other = None, pos if again else 0, False        # other: it does not begin like what is here
        with open(part, "ab", buffering=0) as out, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=proxy) as p:
            try:
                if skip:
                    first = p.stdout.read(min(skip, CHUNK))
                    with open(part, "rb") as s:
                        other = s.read(len(first)) != first
                    if other and len(first) == min(skip, CHUNK):    # a shorter one has ended, and curl says what it was
                        p.kill()
                    skip -= len(first)
                while not other and (b := memoryview(p.stdout.read(min(skip, CHUNK) or CHUNK))):
                    if skip:
                        skip -= len(b)
                        continue
                    progress.add(len(b))
                    if h is not None:
                        h.update(b)
                        hashed += len(b)
                    while b:                        # a disk that is filling up may take a part of them
                        b = b[out.write(b):]
            except OSError as e:
                p.kill()
                h = None
                full = e
            except BaseException:
                p.kill()
                raise
            why = p.stderr.read().decode("utf-8", "replace")
        status = re.search(r"<(\d+)><(\d+)><(.*?)><(.*?)><(.*?)>", why)      # ANSWER
        why = (why[:status.start()] + why[status.end():] if status else why).strip()
        end = size_of(part)
        page = wrong_answer(status[1], status[3], status[4], status[5], pos, size) if status else ""
        open_end = bool(status) and status[1] == "200" and not status[3].strip()          # a whole file without its length, or a page
        if other:
            page = page or (came(status[3], status[5]) if status else "something else than what is here")
        elif open_end and not pos and end and not page:
            if is_text(part) if name.endswith(".safetensors") else p.returncode == 0 and end != size:
                page = came("", status[5])
        if status and "511" in status.groups()[:2]:             # Network Authentication Required: the status made for sign-in pages
            page = "HTTP 511"
        if page and end > pos:                      # its bytes go again (when the rest was asked for and the whole came, curl wrote none)
            os.truncate(part, pos)
            progress.add(pos - end)
            if pos == 0:
                h, hashed = hasher_factory() if hasher_factory is not None else None, 0
        if status and "407" in status.groups()[:2]:
            raise Stop(3, f"{name}: {PROXY_REFUSED}")
        if p.returncode == 60:
            raise Stop(3, f"{name}: {NOT_TRUSTED}")
        if p.returncode == 33 and open_end and not page:
            say(f"  {name}: the whole file comes again; going on behind the {gb(pos)} that are here")
            again = whole = True                    # refused stays as it is: a page answers the same way
            continue
        again = False
        # A 403, from the server or from a proxy asked for a tunnel, may be a signed address that ran out or a passing
        # refusal: asked once more, as install.ps1 does for its downloads. Two in a row end it. So it is with a page.
        refused = refused + 1 if page or (status and "403" in status.groups()[:2]) else 0
        if page and refused >= 2:
            if not size_of(part):
                part.unlink(missing_ok=True)
            raise Stop(3, f"{name}: {(PAGE_ANSWERED if is_page(page) else OTHER_ANSWERED).format(page)}" + (
                f" If it is the same over another network, what is here may be damaged: delete {part} and run this again." if other else ""))
        if refused >= 2 or (status and status[1] in ("401", "404", "410")):
            raise Stop(3, f"{name}: the server refused it (HTTP {403 if refused else status[1]}). What is here is kept; "
                          "run this again to go on from there.")
        if refused:
            what = f"{'a page of the network' if is_page(page) else 'something else'} answered instead of the file ({page})"
            say(f"  {name}: {what if page else 'refused (HTTP 403)'}; asking once more")
            time.sleep(RETRY_SECONDS)
            continue
        if full or shutil.disk_usage(part.parent).free < 2 * CHUNK:
            raise Stop(5, f"{name}: writing failed at {gb(end)} ({full or why}); {gb(shutil.disk_usage(part.parent).free)} free. "
                          "What is here is kept.")
        if p.returncode == 33:                      # the server does not send parts of a file: start it again
            whole = True
            part.unlink(missing_ok=True)
            progress.add(-end)
            h = hasher_factory() if hasher_factory is not None else None
            hashed = 0
        if end < size:
            failures = 0 if end > best else failures + 1      # further than ever: a file begun again is no progress
            best = max(best, end)
            if failures >= TRIES:
                raise Stop(3, f"{name}: stopped at {gb(end)} of {gb(size)} ({why or 'the connection ended early'}). "
                              + ("The server, or a proxy before it, does not send a file from the middle, so each cut-off starts "
                                 "it again." if whole else "What is here is kept; run this again to go on from there.")
                              + " Behind a proxy that Windows does not know, set the HTTPS_PROXY variable first.")
            if failures:                            # one that brought new bytes is followed by the next at once
                time.sleep(min(60.0, RETRY_SECONDS * 2 ** failures))
    return h.hexdigest() if h is not None and hashed == size and size_of(part) == size else None


def check(part: pathlib.Path, path: pathlib.Path, f: dict, prehashed: str | None = None) -> None:
    """Gives a complete .part its name when it holds what the revision lists. Raises Stop."""
    got = prehashed if prehashed is not None else hash_file(part, digest_for(f)).hexdigest()
    if size_of(part) != f["size"] or got != listed_hash(f):
        rename(part, path.with_name(path.name + ".bad"))
        raise Stop(4, f"{f['path']} is not the file the revision lists (hash {got[:16]}, listed {listed_hash(f)[:16]}). It "
                      f"was renamed to {path.name}.bad; run this again to download that file again.")
    rename(part, path)


def download(repo: str, revision: str, folder: pathlib.Path, download_only: bool = False) -> None:
    """Every wanted file of the revision in `folder`, each with the listed size and hash. Raises Stop."""
    files = revision_files(repo, revision, folder)
    total = sum(f["size"] for f in files)
    checked = Checked(folder)
    todo, have = [], 0
    for f in files:
        path = folder / f["path"]
        if path.is_file():
            wrong = ""
            if path.stat().st_size != f["size"]:
                wrong = f"is {path.stat().st_size:,} bytes, the revision lists {f['size']:,}"
            elif not checked.has(path, f):
                if f["size"] > 1 << 30:
                    say(f"  checking {f['path']}, which is already here")
                if hash_file(path, digest_for(f)).hexdigest() != listed_hash(f):
                    wrong = "has the wrong content"
            if not wrong:
                checked.add(path, f)
                have += f["size"]
                continue
            say(f"  {f['path']} {wrong}; renamed to {path.name}.bad and downloaded again")
            rename(path, path.with_name(path.name + ".bad"))
        todo.append(f)
    if todo:
        for f in todo:
            part = folder / (f["path"] + ".part")
            if part.is_file() and part.stat().st_size <= f["size"]:
                have += part.stat().st_size
        pack_need = 0 if download_only else PACK_BYTES
        need, free = total - have + pack_need + SPARE_BYTES, shutil.disk_usage(folder).free
        if free < need:
            extra = "" if download_only else f" and {gb(PACK_BYTES)} for the pack"
            raise Stop(5, f"not enough free disk space on {folder.drive or folder.anchor}: {gb(need)} needed "
                          f"({gb(total - have)} still to download{extra}), {gb(free)} free.")
        say(f"downloading {repo} @ {revision[:12]}: {gb(total - have)} of {gb(total)} still to come. "
            "It can be stopped and run again; it goes on where it stopped.")
        progress, curl = Progress(total, have), curl_path()
        with concurrent.futures.ThreadPoolExecutor(1) as hasher:        # a file continued from an earlier run is hashed while the next one arrives
            checks = []
            for f in todo:
                path = folder / f["path"]
                part = path.with_name(path.name + ".part")
                got = fetch(curl, f"{ENDPOINT}/{repo}/resolve/{revision}/{f['path']}", part, f["size"], progress,
                            hasher_factory=lambda f=f: digest_for(f))
                if got is not None:             # hashed as it came: a wrong one stops here, a right one is not read again
                    check(part, path, f, got)
                    checked.add(path, f)
                else:
                    checks.append((f, path, hasher.submit(check, part, path, f)))
                while checks and (checks[0][2].done() or f is todo[-1]):
                    g, done, result = checks.pop(0)
                    result.result()
                    checked.add(done, g)
        seconds = max(0.001, time.monotonic() - progress.t0)
        say(f"downloaded {gb(progress.fresh)} in {seconds / 60:.1f} min ({progress.fresh / seconds / 1e6:.0f} MB/s)")
    say(f"checked: {len(files)} files, {total:,} bytes, sizes and hashes as listed at {revision[:12]}")


def convert(root: pathlib.Path, folder: pathlib.Path, tmp_out: pathlib.Path, workers: int) -> None:
    # what a converter that was killed left behind (it writes to .<out>.<id>.partial and renames that at the end)
    for old in tmp_out.parent.glob(f".{tmp_out.name}.*.partial"):
        old.unlink(missing_ok=True)
    tmp_out.unlink(missing_ok=True)
    free = shutil.disk_usage(tmp_out.parent).free
    if free < PACK_BYTES + SPARE_BYTES:
        raise Stop(5, f"not enough free disk space for the pack: {gb(PACK_BYTES + SPARE_BYTES)} needed, {gb(free)} free. "
                      f"The checkpoint is kept in {folder}.")
    say(f"converting to NVFP4 with {workers} processes (about 8 minutes)")
    t0 = time.monotonic()
    rc = subprocess.call([sys.executable, "-I", str(root / "tools" / "convert" / "convert.py"), "--checkpoint", str(folder),
                          "--out", str(tmp_out), "--name", "Nemotron-Labs-Cascade-3-30B-A3B", "--workers", str(workers)])
    if rc != 0 or not tmp_out.is_file():
        raise Stop(6, f"the conversion failed (converter exit code {rc}); its message is above. The checkpoint is kept in "
                      f"{folder}, so running this again starts at the conversion.")
    say(f"converted in {(time.monotonic() - t0) / 60:.1f} min")


def run(a: argparse.Namespace) -> None:
    root, out_pack = a.root.resolve(), a.out_pack.resolve()
    if not (root / "tools" / "convert" / "convert.py").is_file():
        raise Stop(2, f"{root / 'tools' / 'convert' / 'convert.py'} is missing; Cascade-3 cannot be converted here.")
    folder = out_pack.parent / ".cascade3-bf16"
    tmp_out = out_pack.with_name(out_pack.name + ".converting")
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise Stop(2, f"{folder} cannot be made ({e}).") from None
    with one_run(folder):
        fetch_and_convert(a, root, folder, tmp_out, out_pack)


def fetch_and_convert(a: argparse.Namespace, root: pathlib.Path, folder: pathlib.Path, tmp_out: pathlib.Path,
                      out_pack: pathlib.Path) -> None:
    download(a.repo, a.revision, folder, download_only=a.download_only)
    if a.download_only:
        return
    convert(root, folder, tmp_out, a.workers)
    if a.sha256:
        got = hash_file(tmp_out, sha256()).hexdigest()
        if got != a.sha256.lower():
            (folder / CHECKED).unlink(missing_ok=True)      # the next run hashes every shard again and finds one that went bad
            raise Stop(7, f"the converted pack has SHA-256 {got}, expected {a.sha256.lower()}. It is {tmp_out}; the "
                          f"checkpoint is kept in {folder}.")
        say("pack SHA-256 as expected")
    try:
        rename(tmp_out, out_pack)
    except OSError as e:
        raise Stop(7, f"{tmp_out} could not be renamed to {out_pack.name} ({e}). Is Emerald running with the old pack? "
                      f"Stop it and run this again; the checkpoint is kept in {folder}.") from None
    say(f"pack: {out_pack} ({out_pack.stat().st_size:,} bytes)")
    if a.keep_shards:
        say(f"the checkpoint is kept in {folder}")
        return
    say(f"removing the checkpoint in {folder}")
    shutil.rmtree(folder, ignore_errors=True)
    if folder.exists():
        say(f"some of it could not be removed; {folder} can be deleted by hand")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cascade3-fetch.py", description="Download and convert Cascade-3.")
    ap.add_argument("repo")
    ap.add_argument("revision")
    ap.add_argument("root", type=pathlib.Path, metavar="emerald-root")
    ap.add_argument("out_pack", type=pathlib.Path, metavar="out-pack")
    ap.add_argument("--keep-shards", action="store_true")
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--sha256", metavar="HEX")
    ap.add_argument("--workers", type=int, default=max(2, min(12, os.cpu_count() or 8)))
    a = ap.parse_args(argv)
    try:
        run(a)
        return 0
    except Stop as e:
        print(f"error: {e}", file=sys.stderr, flush=True)
        return e.code
    except OSError as e:
        print(f"error: {e}. What was downloaded is kept; run this again to go on.", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        print("stopped. What was downloaded is kept; run this again to go on.", file=sys.stderr, flush=True)
        return 130


if __name__ == "__main__":
    sys.exit(main())
