"""The encoders' work folders in the temp folder (`basalt-vision-XXXXXXXX`: pictures on their way in, embeddings out): whose
they are, and the removal of those whose server was ended by force, by Stop Emerald, a closed window or a crash.

A server holds a lock file open in its folder for as long as it lives. Windows gives nobody else exclusive access to a file
that is open, so whoever gets it knows that the server has ended, however it ended. installer/common.ps1 has the same rule
for the scripts that stop and remove Emerald (Remove-OldPictures). It rests on Windows' file sharing: elsewhere nothing is
held and nothing is removed.
"""
from __future__ import annotations

import os
import re
import shutil
import stat
import tempfile
import threading
import time
from pathlib import Path

from serve.util.console import tagged

NAME = re.compile(r"basalt-vision-[a-z0-9_]{8}")     # what mkdtemp and _labeled_dir make, and nothing else
MADE = (".sve", ".img", ".part", ".vid")            # the endings of every file that any version puts there
LOCK = "server.lock"
OLD_S = 3 * 86400                                   # a folder of a version without the lock file: no write for so long
WINDOWS = os.name == "nt"


def hold(folder: Path):
    """The open lock file that says a server lives in `folder`; None where there can be none (the server works without)."""
    if not WINDOWS:
        return None
    try:
        return open(folder / LOCK, "xb")
    except OSError:
        return None


def leave(folder: Path, held) -> None:
    """The end of a server: let go of its folder and delete it. What another process still has open stays for the next start."""
    if held is not None:
        held.close()                                # first: Windows deletes no file that is open
    files = _files(folder)
    if files is None:
        shutil.rmtree(folder, ignore_errors=True)
    else:
        _remove(folder, files)


def _files(folder: Path) -> dict[str, os.stat_result] | None:
    """The files of a work folder by name. None when it is not one: a link or junction, or something else than files in it."""
    def linked(st) -> bool:
        return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)

    try:
        st = os.lstat(folder)
        if linked(st) or not stat.S_ISDIR(st.st_mode):
            return None
        files = {name: os.lstat(folder / name) for name in os.listdir(folder)}
    except OSError:
        return None
    return files if all(stat.S_ISREG(s.st_mode) and not linked(s) for s in files.values()) else None


def _remove(folder: Path, files, claim=None) -> bool:
    """Delete a work folder: its files, the lock file last, so that what cannot be deleted now is found again."""
    left = False
    for name in files:
        if name != LOCK:
            try:
                os.unlink(folder / name)
            except FileNotFoundError:
                pass
            except OSError:
                left = True
    _let_go(claim)
    if left:
        return False
    try:
        if LOCK in files:
            os.unlink(folder / LOCK)
        os.rmdir(folder)                            # never with anything in it
    except OSError:
        return False
    return True


def _claim(lock: Path):
    """Exclusive access to a lock file as a handle; None when somebody has it open, a living server first of all."""
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                                wintypes.DWORD, wintypes.HANDLE)
    # GENERIC_READ, shared with nobody, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT (a link is not followed)
    handle = k32.CreateFileW(str(lock), 0x80000000, 0, None, 3, 0x00200000, None)
    return None if handle == wintypes.HANDLE(-1).value else handle


def _let_go(claim) -> None:
    if claim is not None:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
        k32.CloseHandle(claim)


def sweep(temp=None) -> tuple[int, int]:
    """Remove the work folders that nobody lives in any more: how many, and their bytes. Only folders with a server's name and
    nothing but a server's files (a user may have a folder basalt-vision-pictures), never through a link. One without a lock
    file is of a version that made none: it goes after three days without a write."""
    folders = size = 0
    if not WINDOWS:
        return folders, size
    temp = Path(temp if temp is not None else tempfile.gettempdir())
    try:
        names = [n for n in os.listdir(temp) if NAME.fullmatch(n)]
    except OSError:
        return folders, size
    for name in names:
        folder = temp / name
        files = _files(folder)
        if files is None or not all(n == LOCK or n.endswith(MADE) for n in files):
            continue
        claim = None
        if LOCK in files:
            claim = _claim(folder / LOCK)
            if claim is None:
                continue
        else:
            try:
                last = max(s.st_mtime for s in (os.lstat(folder), *files.values()))
            except OSError:
                continue
            if time.time() - last < OLD_S:
                continue
        if _remove(folder, files, claim):
            folders += 1
            size += sum(s.st_size for n, s in files.items() if n != LOCK)
    return folders, size


def sweep_and_say() -> None:
    """`sweep`, with a line in the log when it removed something."""
    try:
        folders, size = sweep()
    except Exception as e:                          # housekeeping: no start fails for it
        print(tagged("warning", f"encoded pictures of earlier runs were not removed: {type(e).__name__}: {e}"), flush=True)
        return
    if folders:
        print(tagged("images", f"removed {folders} folder{'s' if folders > 1 else ''} with encoded pictures of earlier runs "
                               f"from the temp folder, {size / (1 << 20):,.1f} MiB"), flush=True)


def sweep_later() -> None:
    """At a start: clean up behind servers that were ended by force, while the model loads."""
    threading.Thread(target=sweep_and_say, daemon=True, name="old-pictures").start()
