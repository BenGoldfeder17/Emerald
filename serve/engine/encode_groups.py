"""Many pictures of one request, encoded a group at a time. Each group is an encode command of its own, with a time limit of
its own and a bounded amount of work; other requests get their turn between two groups, and a request that cannot fit the
context ends as soon as that is certain instead of after its last picture.

A command borrows room on the card and gives it back: 44 pages in two commands took 3 to 4 s longer than in one on Qwen4 and
Mistral 5, and 17 s longer on Muse Glimmer. So a group is as large as the time limit safely allows, and only a long document is split.

Locks, in the order they are taken: the service's turn (`fifo`), the encoder's `lock`, the engine's control lines. A group
takes them in that order and gives all of them back before the next one: nothing is held while a request waits for its turn."""
from __future__ import annotations

import hashlib
import io
import time
from contextlib import contextmanager

from serve.engine import vision_debug as debug
from serve.engine.errors import ClientGone
from serve.engine.media_file import trim_raw_keys
from serve.prompt import CTX_SLACK, room_error

GROUP_S = 130.0                                 # estimated work in one command, whose time limit is 300 s
FIRST_GROUP = 8                                 # pictures in the first command of a request that may not fit the context
TURN_GAP_S = 0.05                               # the turn stays free this long: a plain lock does not go to who waits for it
PAGE_ROWS = 2700                                # a scanned page's rows
MOST_ROWS = 16384                               # Dialect.picture_rows: serve.models needs packages that the check of a configuration does not have
KINDS_MAX = 4096


def set_limits(vision, dialect) -> None:
    """What the server knows of the model's image encoder, kept with it."""
    if vision is not None:
        vision.least_s, vision.most_rows = dialect.picture_s, dialect.picture_rows


def encode_seconds(rows: int, least: float = 0.0) -> float:
    """About what a picture of `rows` rows takes on the N1X: part of the work grows with their square. Measured: Qwen4 0.7 s for
    2,145 rows and 31.6 s for 16,264; Mistral 5 1.9 s for 2,200, its weights read from the file; Muse Glimmer 2.0 s for 2,728, in
    one run 4 s. `least`: an encoder whose weights find no room in RAM reads them from the file for every picture, however small."""
    return max(0.5e-3 * rows + 1.15e-7 * rows * rows, least)


def _header(data: bytes) -> tuple[tuple | None, int | None]:
    """(what decides a picture's rows: its format, mode and size, or None for a format that is converted first; its pixels),
    from its header."""
    from serve.engine.vision import PILLOW_FORMATS      # it imports this module
    try:
        from PIL import Image
        Image.init()
        with Image.open(io.BytesIO(data), formats=[f for f in PILLOW_FORMATS if f in Image.OPEN]) as im:
            kind = (im.format, im.mode, im.size) if data[:4] == b"\x89PNG" or data[:2] == b"\xff\xd8" else None
            return kind, im.size[0] * im.size[1]
    except Exception:  # noqa: BLE001 - the encoder says what is wrong with it
        return None, None


def _known(vision) -> dict:
    return vision.__dict__.setdefault("_rows_of_kind", {})


def learn(vision, data: bytes, rows: int) -> None:
    """Remember how many rows a picture of this kind gave."""
    kind, _ = _header(data)
    if kind is not None:
        known = _known(vision)
        if len(known) >= KINDS_MAX:
            known.clear()
        known[kind] = rows


def _likely_rows(vision, data: bytes) -> int:
    """A picture's rows: those of its kind, else as many as a model may make of its pixels (a row stands for 28 x 28 or more)."""
    kind, pixels = _header(data)
    if (rows := _known(vision).get(kind)) is not None:
        return rows
    return PAGE_ROWS if pixels is None else min(max(pixels // 784, 64), getattr(vision, "most_rows", MOST_ROWS))


def next_group(vision, pictures: list[bytes], most: int | None = None) -> int:
    """How many of `pictures`, from the first, go into the next command: at least one."""
    total, least = 0.0, getattr(vision, "least_s", 0.0)
    for n, data in enumerate(pictures):
        total += encode_seconds(_likely_rows(vision, data), least)
        if n and (total > GROUP_S or n == most):
            return n
    return len(pictures)


@contextmanager
def encoded_ahead(svc, pictures: list[bytes]):
    """Encode all but the last group of a request's new pictures, each group in a turn of its own, and keep them for the
    request's own encode, which follows inside and finds them. Yields the ms that took. There is nothing to do for pictures
    that make one group, unless more than FIRST_GROUP of them may not fit the context. Raises ContextOverflow once the
    request cannot fit whatever follows."""
    if next_group(svc.vision, pictures) == len(pictures) and (len(pictures) <= FIRST_GROUP or sum(
            _likely_rows(svc.vision, data) for data in pictures) <= _room(svc)):
        yield 0.0
        return
    request = _Request(svc, pictures)
    try:
        ms = request.encode()
        yield ms
    finally:
        request.close()


def count_rows(svc, pictures: list[bytes]) -> tuple[list[int], float] | None:
    """For a token count: the rows of every picture and the ms their encode took, for pictures that make more than one
    group; None for fewer, which are encoded as for a request. No request follows, so a group's rows are not kept for it:
    those of a 600-page scan are 10 to 16 GB."""
    if next_group(svc.vision, pictures) == len(pictures):
        return None
    request = _Request(svc, pictures, count=True)
    try:
        ms = request.encode()
        return [request.rows[name] for name in request.places], ms
    finally:
        request.close()


def _room(svc) -> float:
    """The longest prompt that leaves room for one token of an answer; no bound while the context is unknown."""
    ctx = _context(svc)
    return ctx - CTX_SLACK - 1 if ctx > 0 else float("inf")


def _context(svc) -> int:
    ctx = svc.engine.max_context
    return ctx if ctx > 0 else getattr(svc.engine, "known_ctx", 0)      # not loaded: the context it had


class _Request:
    """`count`: every group is encoded, whether or not all fit the context, and none is kept."""

    def __init__(self, svc, pictures: list[bytes], count: bool = False):
        self.svc, self.vision, self.pins, self.lines, self.count = svc, svc.vision, [], {}, count
        self.places = [hashlib.sha256(data).hexdigest()[:32] for data in pictures]     # a picture sent twice counts twice
        self.data = dict(zip(self.places, pictures))
        self.rows: dict[str, int] = {}                  # what is certain: encoded now or before
        self.kinds: dict[str, tuple | None] = {}
        self.good: dict[str, bool] = {}
        vision = self.vision
        with vision.lock:
            raw_keys = getattr(vision, "raw_keys", {})
            self.names = {k: raw_keys[k] for k in self.data if k in raw_keys}          # converted ones: sent as they came
            for name in self.data:
                key = self.names.get(name, name)
                if (known := vision._named(key)) is not None:
                    self.rows[name] = known.rows
                elif key in vision.cache:
                    self.rows[name] = vision.cache[key][1]
                    vision._pin(key, self.pins)
                if count and name in self.rows:         # no encode follows that would note it
                    fit = known.fit if known else getattr(vision, "_fits", {}).get(key)
                    self.lines[name] = debug.ImageInfo(self.rows[name], 0.0, True, fit)

    def encode(self) -> float:
        svc, vision, ms = self.svc, self.vision, 0.0
        watched = getattr(svc.embeddings, "client", None)
        client_left = watched() if watched is not None else None                # an event, set when the client hangs up
        most = None
        if not self.count:
            self.refuse_too_long()
            if sum(self.rows.get(name) or _likely_rows(vision, self.data[name]) for name in self.places) > _room(svc):
                most = FIRST_GROUP                      # a few pages tell how many rows a page has
        todo = [name for name in self.data if name not in self.rows]
        while (n := next_group(vision, [self.data[name] for name in todo], most)) < len(todo) or (self.count and todo):
            group, todo, most = todo[:n], todo[n:], None
            with svc.fifo:
                if getattr(vision, "in_engine", False) or svc._vision_down():
                    svc.ensure_loaded()
                started = time.monotonic()
                self.keep_names()
                with debug.set_aside(self.lines, group):
                    media = vision._encode_pinned([self.data[name] for name in group], self.pins)
                self.rows.update((name, m.rows) for name, m in zip(group, media))
                del media                               # tens of MiB a picture: they wait in the cache's files
                ms += (time.monotonic() - started) * 1000
                svc.last_request_at = time.time()       # not idle: an idle unload must not take the gap
            if self.count:
                vision._unpin(self.pins)
                self.pins.clear()
            else:
                self.refuse_too_long()
            time.sleep(TURN_GAP_S)
            if client_left is not None and client_left.is_set():
                raise ClientGone
        self.keep_names()
        return ms

    def keep_names(self) -> None:
        """The map of converted pictures is short and shared: others may have pushed this request's out since it was read."""
        if self.names:
            with self.vision.lock:
                self.vision.raw_keys.update(self.names)

    def close(self) -> None:
        debug.put_back(self.lines, self.places)
        self.vision._unpin(self.pins)
        if self.names:
            with self.vision.lock:
                trim_raw_keys(self.vision.raw_keys)

    def refuse_too_long(self) -> None:
        """Raise when the rows that are certain leave no room in the context, as the finished prompt would. A picture still
        to come counts when one of its format, mode and size was encoded, since a picture's rows follow from its size, and
        when it can be read to its end: one that cannot may be left out of the prompt."""
        room = _room(self.svc)
        certain = sum(self.rows.get(name, 0) for name in self.places)
        if certain <= room:
            known = _known(self.vision)
            ahead = [(name, known[self.kind(name)]) for name in self.places
                     if name not in self.rows and self.kind(name) in known]
            if certain + sum(n for _, n in ahead) <= room:
                return
            for name, n in ahead:
                if certain > room:
                    break
                certain += n if self.reads(name) else 0
        if certain > room:
            raise room_error(certain, _context(self.svc), least=True)

    def kind(self, name: str) -> tuple | None:
        if name not in self.kinds:                      # sent as it came, a converted picture may be a turned one
            self.kinds[name] = None if name in self.names else _header(self.data[name])[0]
        return self.kinds[name]

    def reads(self, name: str) -> bool:
        if name not in self.good:
            self.good[name] = _reads(self.data[name])
        return self.good[name]


def _reads(data: bytes) -> bool:
    from serve.engine.vision import _decodes
    try:
        from PIL import Image
        with _decodes, Image.open(io.BytesIO(data), formats=["PNG", "JPEG"]) as im:
            im.load()
        return True
    except Exception:  # noqa: BLE001
        return False
