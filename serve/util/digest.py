"""SHA-256 of large data: a scanned page's rows are 56 MB. The hashlib of the Python this server runs with on Windows on Arm
reads 114 MB/s on the N1X, and Windows' own library 1,778 MB/s for the same digest."""
from __future__ import annotations

import ctypes
import hashlib

BLOCK = 1 << 20                                 # bytes of a file in memory at a time
SHA256 = 0x41                                   # BCRYPT_SHA256_ALG_HANDLE: Windows 10 and later


def _library():
    """Windows' cryptography library; None elsewhere."""
    try:
        lib = ctypes.WinDLL("bcrypt")
        ptr, ulong = ctypes.c_void_p, ctypes.c_ulong
        lib.BCryptCreateHash.argtypes = [ptr, ctypes.POINTER(ptr), ptr, ulong, ptr, ulong, ulong]
        lib.BCryptHashData.argtypes = [ptr, ctypes.c_char_p, ulong, ulong]
        lib.BCryptFinishHash.argtypes = [ptr, ctypes.c_char_p, ulong, ulong]
        lib.BCryptDestroyHash.argtypes = [ptr]
        return lib
    except (OSError, AttributeError):
        return None


_lib = _library()


def _by_library(parts) -> str | None:
    """The digest of `parts`, which are asked for one at a time; None when the library fails."""
    if _lib is None:
        return None
    handle, out = ctypes.c_void_p(), ctypes.create_string_buffer(32)
    if _lib.BCryptCreateHash(SHA256, ctypes.byref(handle), None, 0, None, 0, 0) != 0:
        return None
    try:
        if all(_lib.BCryptHashData(handle, p, len(p), 0) == 0 for p in parts) and _lib.BCryptFinishHash(handle, out, 32, 0) == 0:
            return out.raw.hex()
    finally:
        _lib.BCryptDestroyHash(handle)
    return None


def sha256(*parts: bytes) -> str:
    """The SHA-256 of `parts` one after the other, in hex."""
    if all(len(p) < 1 << 32 for p in parts) and (found := _by_library(parts)) is not None:      # a length is 32 bits there
        return found
    digest = hashlib.sha256()
    for p in parts:
        digest.update(p)
    return digest.hexdigest()


def file_digest(path, out=None) -> tuple[str, int]:
    """The SHA-256 of a file and its size. It is read once and in blocks, and the blocks read go to `out`: the rows of a video of
    five minutes are 1.9 GB."""
    with open(path, "rb") as f:
        start = 0 if out is None else out.tell()

        def blocks():
            f.seek(0)
            if out is not None:
                out.seek(start)
                out.truncate()
            while block := f.read(BLOCK):
                if out is not None:
                    out.write(block)
                yield block
        found = _by_library(blocks())
        if found is None:
            digest = hashlib.sha256()
            for block in blocks():
                digest.update(block)
            found = digest.hexdigest()
        return found, f.tell()
