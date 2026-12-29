"""The file that hands a request's encoded pictures and videos to the engine, and the memory of those it has read."""
from __future__ import annotations

import errno
import functools
import os
import struct
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import NamedTuple

from serve.engine.errors import DiskFull
from serve.util.digest import sha256
from serve.util.short_paths import short

DISK_FULL = "the server could not write its temporary files: check that its disk is not full"
MEDIA_HEAD = struct.Struct("<4iQ")              # ahead of a picture or video in a request's file: magic, parts, rows, 0, identity
MEDIA_MAGIC = 0x31495653                        # "SVI1"
MEDIA_NEEDED = "media rows needed "             # the engine's refusal of a request that names media it does not hold: their places
MEDIA_READ_MAX = 4096                           # pictures and videos the engine has read, remembered by key


_DISK_FULL_ERRNO = frozenset(x for x in (errno.ENOSPC, getattr(errno, "EDQUOT", None)) if x is not None)
_DISK_FULL_WINERROR = frozenset((39, 112, 1295))  # ERROR_HANDLE_DISK_FULL, ERROR_DISK_FULL, ERROR_DISK_QUOTA_EXCEEDED


def disk_full(e: BaseException) -> bool:
    """A write that failed for lack of room (ENOSPC, EDQUOT; Windows: 39, 112, 1295)."""
    return (isinstance(e, DiskFull)
            or isinstance(e, OSError) and (e.errno in _DISK_FULL_ERRNO
                                           or getattr(e, "winerror", None) in _DISK_FULL_WINERROR))


def encoder_refusal(what: str, reason: str) -> Exception:
    """The error for an image or video encoder's `reason`, which may name a file of the server: a file it could not write
    is the server's disk (DiskFull), anything else the picture's (ValueError). No folder reaches the client; the log has it."""
    failed = reason.startswith(("cannot write ", "short write to "))
    cut = short(reason)
    if failed or cut != reason:
        print(f"[server] error: the {what} encoder: {reason}", flush=True)
    return DiskFull(DISK_FULL) if failed else ValueError(f"the {what} could not be read: {cut}")


def _writes(method):
    """A file written while the reply runs, where an OSError would count as the client leaving."""
    @functools.wraps(method)
    def written(*args):
        try:
            return method(*args)
        except OSError as e:
            if not disk_full(e):
                raise
            raise DiskFull(DISK_FULL) from e
    return written


def trim_raw_keys(raw_keys: dict[str, str]) -> None:
    """Keep the latest raw image keys. Caller holds the vision lock."""
    while len(raw_keys) > 256:
        raw_keys.pop(next(iter(raw_keys)))


def _unlink_quietly(path: Path) -> None:
    """Drop a scratch file; on Windows the encoder can still hold it open, and a request must not fail for that."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


class VideoRows(NamedTuple):
    """An encoded video: `groups` records of `rows` rows each, and each group's time in seconds."""
    groups: int
    rows: int
    times: list


def video_rows(line: str) -> VideoRows:
    """A video reply's `OK <groups> <nx> <ny> <ms> <time,...>` as VideoRows."""
    w = line.split()
    return VideoRows(int(w[1]), int(w[2]) * int(w[3]), [float(t) for t in w[5].split(",")])


class Media(NamedTuple):
    """A picture or video of a request: its key in the server's cache, its name for the engine (the digest of its rows as
    they were first encoded), its rows (an image's token count or a video's VideoRows), and whether these go with the
    request or its name stands for them."""
    key: str
    name: str
    rows: object
    carried: bool
    fit: tuple[int, int] | None = None   # debug canvas survives when only the name remains


class ReadMedia:
    """The pictures and videos the engine has read, by key; the latest MEDIA_READ_MAX of them. Under a lock of its own: a
    request notes its media while another one's encode, waiting for the engine, holds the vision lock."""

    def __init__(self):
        self.lock, self.media = threading.Lock(), OrderedDict()

    def note(self, media: list[Media]) -> None:
        with self.lock:
            for m in media:
                self.media[m.key] = m
                self.media.move_to_end(m.key)
            while len(self.media) > MEDIA_READ_MAX:
                self.media.popitem(last=False)

    def get(self, key: str) -> Media | None:
        with self.lock:
            return self.media.get(key)

    def clear(self) -> None:
        with self.lock:
            self.media.clear()


class MediaFile(os.PathLike):
    """A request's embeddings file. Each picture or video has a head with its identity (from its name), then its rows; one
    the engine has read before is named by its head alone, since the conversation that read it needs no rows of it. An
    engine that has to read one again refuses the request before its first token, and `supply` puts those rows in the
    file. `digest`: of the file's bytes, in so far as two files with the same one hold the same.

    No picture's or video's rows are in memory whole: a scanned page has 56 MB of them on Muse Glimmer, a clip of five minutes
    1.9 GB."""

    def __init__(self, vision, jobs: list, media: list[Media]):
        self.vision, self.jobs, self.path = vision, jobs, None
        self._write(media)

    def __fspath__(self):
        return os.fspath(self.path)

    def __str__(self):
        return str(self.path)

    def _write(self, media: list[Media]) -> None:
        path = self.vision._ensure_workdir() / f"req-{uuid.uuid4().hex[:12]}.sve"
        whole = []
        try:
            with open(path, "wb") as f:
                for job, m in zip(self.jobs, media):
                    parts, rows = (m.rows.groups, m.rows.rows) if isinstance(m.rows, VideoRows) else (1, m.rows)
                    whole.append(MEDIA_HEAD.pack(MEDIA_MAGIC, parts, 0 if m.carried else rows, 0, int(m.name[:16], 16)))
                    f.write(whole[-1])
                    if m.carried:
                        whole.append(self.vision.rows_of(job, m.key, out=f)[1].encode())
        except BaseException:
            _unlink_quietly(path)
            raise
        if self.path is not None:
            _unlink_quietly(self.path)
        self.path, self.digest, self.media = path, sha256(b"".join(whole)), [m._replace(carried=False) for m in media]
        self.with_rows = {i for i, m in enumerate(media) if m.carried}

    def read(self) -> None:
        """The engine has read this request's prompt: from now on its media can be named."""
        if (seen := getattr(self.vision, "seen", None)) is not None:
            seen.note(self.media)

    @_writes
    def supply(self, error: str) -> bool:
        """Put the rows `error` (the engine's refusal) asks for in the file; False when it asks for none this file lacks."""
        if not error.startswith(MEDIA_NEEDED):
            return False
        need = {int(i) for i in error[len(MEDIA_NEEDED):].split(",")} | self.with_rows
        if need == self.with_rows:
            return False
        print(f"[server] media={len(self.jobs)} read again: {len(need - self.with_rows)} (their conversation is gone)", flush=True)
        pins = []
        for job, m in zip(self.jobs, self.media):
            self.vision.keep_name(job, m.key)
        try:
            self._write(self.vision._gather(self.jobs, pins, need))
        finally:
            self.vision._unpin(pins)
            # Keep all of this request's keys through the gather, even for a large retry.
            with self.vision.lock:
                trim_raw_keys(getattr(self.vision, "raw_keys", {}))
        return True


class MediaManifest(os.PathLike):
    """Engine-owned media handles with a verified-byte fallback for cache eviction or restart."""

    def __init__(self, path: Path, blobs: list[bytes], invalidate):
        self.path, self.blobs = path, blobs
        self.invalidate = invalidate

    def __fspath__(self):
        return os.fspath(self.path)

    def __str__(self):
        return str(self.path)

    @_writes
    def legacy_path(self) -> Path:
        self.invalidate()
        with open(self.path, "wb") as f:
            for blob in self.blobs:
                f.write(blob)
        return self.path
