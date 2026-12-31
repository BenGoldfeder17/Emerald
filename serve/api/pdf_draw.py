"""A PDF page drawn as a viewer shows it, for the pages pypdf cannot hand over (serve/api/pdf_scans.py says which).

PDFium (the package pypdfium2) does it, C++ that reads files from strangers. So it runs in a process of its own
(pdf_draw_child.py), one for a file, started when the first page needs it: no window, no handles but its three pipes, no
variables of the server's, a limit of memory, of time for each page and for the file, no process of its own and, on
Windows, no right to read or change the memory of another program (what it keeps: it can read the user's files and open a
connection). It ends with the file, with the client that sent the file and with the server. The file goes to it through the
pipe, so nothing is written to a disk. Whatever goes wrong in it costs the page. Without the package nothing is drawn."""
from __future__ import annotations

import functools
import importlib.util
import math
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import NamedTuple

from serve import flag_table
from serve.api.pdf_draw_child import ANSWER, ASKED, LENGTH, LONG_SIDE, LONGEST, PAGES, PIXELS
from serve.engine import lifeline
from serve.engine.beat import Wait
from serve.engine.errors import ClientGone

MEMORY = 1 << 30                    # the process's: the file, the picture and what one page is unpacked to
START_SECONDS = 60                  # to its first answer, the file read: the first start after an installation is slow
PAGE_SECONDS = 20
FILE_SECONDS = 120                  # of drawing: the pages after that keep their notes, well before MAX_PDF_SECONDS
MOST_FAILURES = 3                   # processes that crashed; the file's other pages are not tried after that, nor after one that hung
WAIT_SECONDS = 300                  # for one of the places, two files at a time that are drawn: each ends within FILE_SECONDS and some
_places = threading.Semaphore(2)
_CHILD = Path(__file__).with_name("pdf_draw_child.py")
_ENGINE_CONTEXT = flag_table.facts(flag_table.load()["engine"]["max-context"])["default"]      # what an engine takes that is told none
_LIBRARIES = {"win32": "pdfium.dll", "darwin": "libpdfium.dylib"}


class Drawn(NamedTuple):
    width: int
    height: int
    failed: int                     # the pixels of the pictures PDFium could not read
    rows: bytes                     # blue, green, red; each row filled up to 4 bytes

    def picture(self):
        from PIL import Image
        return Image.frombuffer("RGB", (self.width, self.height), self.rows, "raw", "BGR", (self.width * 3 + 3) // 4 * 4, 1)


@functools.cache
def library() -> str | None:
    """Where PDFium is; None when the package is not installed. It is not loaded here."""
    try:
        spec = importlib.util.find_spec("pypdfium2_raw")
    except (ImportError, ValueError):
        return None
    for folder in (spec.submodule_search_locations or ()) if spec else ():
        path = Path(folder) / _LIBRARIES.get(sys.platform, "libpdfium.so")
        if path.is_file():
            return str(path)
    return None


def most_pages(svc) -> int:
    """How many pages one request may have drawn: at most half of the model's context, each counted as the most a page can
    cost it. A long scan that the server could only name was cheap, and a chat that holds one must go on. They are counted
    from the beginning of the request (documents.sources), as asked for and not as drawn, and by nothing else: so a chat
    that grows at its end sends the same beginning, whatever happened to a drawing."""
    if svc.vision is None:
        return 0                    # the picture would be refused
    engine, dialect = svc.engine, svc.dialect
    # the last: not loaded yet, and no max-context in the settings. So the first message gets what the later ones get
    context = engine.max_context or getattr(engine, "known_ctx", 0) or getattr(engine, "configured_ctx", 0) or _ENGINE_CONTEXT
    # 2,000 x 2,000 pixels is the largest page (pdf_draw_child.size_of); a mark stands before and after each picture
    page = min(dialect.picture_rows, math.ceil(LONG_SIDE / dialect.picture_cell) ** 2) + 2
    return max(0, context // 2 // page)


class Drawer:
    """The drawing of one PDF: `with Drawer(data, client) as drawer`, then `drawer.draw(k, ...)` for the pages that need it.
    `client` gives the event that is set when the client that waits for the file has left. Of the pages it is asked for it
    draws the first `most`; `over` has the others' numbers, from 1. `parse` is the caller's place among the files that are
    parsed: it is given back while a page is drawn or waits for that, so slow pages keep no other file waiting.

    Two locks, _places and `parse`: one that waits for a place here does not hold the other one."""

    def __init__(self, data: bytes, client=None, most: int | None = None, parse=None):
        self.data, self.client, self.gone, self.parse = data, client, None, parse
        self.placed, self.waited = False, 0.0       # `waited`: seconds for places, which are no work on this file
        self.most, self.asked, self.over = most, 0, []
        self.proc = self.job = self.asking = None
        self.failures, self.left, self.drawn = 0, float(FILE_SECONDS), 0
        self.unlucky = False                        # a page has no drawing, and another try may give one

    def __enter__(self) -> Drawer:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def able(self) -> bool:
        return library() is not None and self.failures < MOST_FAILURES and self.left > 0

    def draw(self, number: int, pages: int, check: int) -> Drawn | None:
        """Page `number` (from 0) of a file that has `pages`; None when it cannot be drawn. Raises ClientGone."""
        if self.most is not None and self.asked >= self.most:
            self.over.append(number + 1)
            return None
        self.asked += 1
        if not self.able():
            self.unlucky |= self.left <= 0
            return None
        if self.client is not None and self.gone is None:
            self.gone = self.client()
        if self.parse is None:
            return self._drawn(number, pages, check)
        self.parse.leave()
        client_gone = False
        try:
            return self._drawn(number, pages, check)
        except ClientGone:
            client_gone = True
            self.close()                            # before the wait below
            raise
        finally:
            if not client_gone:
                began = time.monotonic()
                self.parse.enter(self.gone)
                self.waited += time.monotonic() - began

    def _drawn(self, number: int, pages: int, check: int) -> Drawn | None:
        Wait.look(self.gone)                    # quick pages: no wait for one is long enough to look
        began, waited = time.monotonic(), self.waited
        try:
            if self.proc is None:
                self._place()
                self._start()
                found = self._wait(self._open, START_SECONDS)
                if found != pages:              # -1: it cannot read the file. Another number: its page k may be another one
                    self.failures = MOST_FAILURES
                    self.close()
                    return None
            drawn = self._wait(lambda proc: self._page(proc, number, check), PAGE_SECONDS)
        except _Failed as e:
            self.failures += MOST_FAILURES if e.hung else 1
            self.unlucky = True
            self.close()
            print(f"[server] warning: page {number + 1} of a PDF could not be drawn: {e}", flush=True)
            return None
        finally:
            self.left -= time.monotonic() - began - (self.waited - waited)
        self.drawn += drawn is not None
        return drawn

    def _place(self) -> None:
        """One of the places for files that are drawn, kept until the process ends."""
        began = time.monotonic()
        try:
            while not _places.acquire(timeout=0.2):
                Wait.look(self.gone)
                if time.monotonic() - began > WAIT_SECONDS:
                    raise _Failed("others were being drawn all the time", hung=True)
            self.placed = True
        finally:
            self.waited += time.monotonic() - began

    def _start(self) -> None:
        # not sys.executable: in a virtual environment for Windows that is a program that starts the real one
        python = getattr(sys, "_base_executable", None) or sys.executable
        env = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "WINDIR", "LANG", "LC_ALL")}
        try:
            self.proc = lifeline.popen([python, "-I", "-S", str(_CHILD), library(), str(MEMORY)], stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, cwd=str(_CHILD.parent),
                                       creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))      # no console, so no window
            self.proc.helper = True                 # no engine, for the server's last word
            if lifeline.WINDOWS:
                self.job = _limited(self.proc)      # before it gets the file
        except OSError as e:
            raise _Failed(f"its process did not start ({type(e).__name__})") from None

    def _open(self, proc) -> int:
        proc.stdin.write(LENGTH.pack(len(self.data)))
        proc.stdin.write(self.data)
        proc.stdin.flush()
        return PAGES.unpack(proc.stdout.read(PAGES.size))[0]

    @staticmethod
    def _page(proc, number: int, check: int) -> Drawn | None:
        proc.stdin.write(ASKED.pack(number, check))
        proc.stdin.flush()
        w, h, failed = ANSWER.unpack(proc.stdout.read(ANSWER.size))
        if not w:
            return None
        if not h or max(w, h) > LONGEST or w * h > 2 * PIXELS:      # more than it is asked for: it is not itself any more
            raise ValueError("size")
        size = (w * 3 + 3) // 4 * 4 * h
        rows = proc.stdout.read(size)
        if len(rows) != size:
            raise ValueError("cut")
        return Drawn(w, h, failed, rows)

    def _wait(self, ask, seconds: float):
        """What `ask` of the process gives, waited for on a thread of its own: a pipe has no time limit."""
        proc, answer = self.proc, queue.SimpleQueue()

        def work():
            try:
                answer.put((ask(proc), None))
            except Exception:  # noqa: BLE001  the pipe closed, or an answer that is none
                answer.put((None, _Failed("its process ended")))
        self.asking = threading.Thread(target=work, name="pdf-draw", daemon=True)
        self.asking.start()
        ends = time.monotonic() + min(seconds, max(5.0, self.left))
        while True:
            try:
                value, error = answer.get(timeout=0.2)
            except queue.Empty:
                Wait.look(self.gone)
                if time.monotonic() > ends:
                    raise _Failed("it took too long", hung=True) from None
                continue
            if error is not None:
                raise error
            return value

    def close(self) -> None:
        """Ends the process, whatever it is doing."""
        try:
            self._end()
        finally:
            if self.placed:
                self.placed = False
                _places.release()

    def _end(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            proc.kill()
            proc.wait(5)
        except (OSError, subprocess.TimeoutExpired):
            pass
        if self.asking is not None:             # its read has ended with the process: only then can the pipes be closed
            self.asking.join(5)
        for pipe in (proc.stdin, proc.stdout):
            try:
                pipe.close()
            except (OSError, ValueError):
                pass
        if self.job is not None:
            self.job()
            self.job = None


class _Failed(Exception):
    """The process crashed, hung or did not start, in words for the log. `hung`: another page would only cost the time again."""

    def __init__(self, why: str, hung: bool = False):
        super().__init__(why)
        self.hung = hung


def _limited(proc):
    """Windows: the process in a Job Object of its own, with MEMORY as its limit, no process beside it and an end without a
    report when it crashes. Returns what closes the job, and ends the process with it. OSError when that is not possible:
    the file is not given to a process without limits."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    k32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    job = k32.CreateJobObjectW(None, None)          # its handle is not inherited
    if not job:
        raise OSError("no Job Object")
    limits = lifeline.job_limits()
    limits.LimitFlags = 0x2000 | 0x100 | 0x8 | 0x400    # KILL_ON_JOB_CLOSE, PROCESS_MEMORY, ACTIVE_PROCESS, DIE_ON_UNHANDLED_EXCEPTION
    limits.ActiveProcessLimit, limits.ProcessMemoryLimit = 1, MEMORY
    interface = wintypes.DWORD(0xff)                # the clipboard, the desktop, the display and the windows of others
    if not (k32.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            and k32.SetInformationJobObject(job, 4, ctypes.byref(interface), ctypes.sizeof(interface))
            and k32.AssignProcessToJobObject(job, int(proc._handle))):
        k32.CloseHandle(job)
        raise OSError("no limits")
    return lambda: k32.CloseHandle(job)
