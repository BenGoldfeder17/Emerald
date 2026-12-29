"""A request's pictures and videos on their way through the encoder. Each group is an encode command of its own, with a time
limit of its own and a bounded amount of work, in a turn of its own: other requests get theirs between two groups, and a request
that cannot fit the context ends as soon as that is certain instead of after its last picture. What is encoded already needs no
turn.

Locks, in the order they are taken: the service's turn (`fifo`), the engine's control lines (`ctl`), the separate encoder's pipe
(`Vision.work`), and the encoder's bookkeeping (`Vision.lock`), held for a few lines each time: nothing is encoded, read or
digested under it. An encode holds the turn and then takes the lines, so nobody loads, ends or resizes the engine meanwhile;
whoever holds the lines never waits for the turn. A request that runs already, and has to send rows again, takes the lines alone.
Requests that run in slots do not wait for a turn that an encode holds (`Service.encoding`): they go on to the lines, where
the shorter ones go first."""
from __future__ import annotations

import io
import time
from contextlib import contextmanager, nullcontext

from serve.engine import vision_debug as debug
from serve.engine.beat import Wait
from serve.engine.errors import ClientGone
from serve.engine.media_file import trim_raw_keys
from serve.prompt import CTX_SLACK, room_error
from serve.util.digest import sha256

GROUP_S = 30.0                                  # estimated work in one command: how long a new request may wait for its turn
FIRST_GROUP = 8                                 # pictures in the first command of a request that may not fit the context
TURN_GAP_S = 0.05                               # the turn stays free this long, also for who looks at its client just then
PAGE_ROWS = 2700                                # a scanned page's rows
MOST_ROWS = 16384                               # Dialect.picture_rows: serve.models needs packages that the check of a configuration does not have
KINDS_MAX = 4096


class EncodeTurns:
    """The turns a request takes while it is prepared, one for each command to the encoder. `ms`: the time they took."""

    def __init__(self, svc):
        self.svc, self.ms, self.media, self.since, self.left, self.seen = svc, 0.0, frozenset(), 0.0, None, None

    @contextmanager
    def used(self):
        """Every encode of this thread takes its turn here."""
        wait = Wait.current()
        with wait.as_current():
            wait.turns = self
            try:
                yield self
            finally:
                wait.turns = None

    @contextmanager
    def take(self, media: frozenset):
        svc, wait = self.svc, Wait.current()
        in_engine = getattr(svc.vision, "in_engine", False)
        wait.is_set()                                   # its client is watched from here on
        seen = svc.load_failures
        self.seen = seen
        with wait.holding(svc.fifo, media):
            if in_engine or svc._vision_down():
                svc.ensure_loaded(seen)
            svc.encoding = in_engine and bool(getattr(svc.engine, "batch", 0))
            self.media, self.since, self.left = media, time.monotonic(), None
            try:
                yield
            finally:
                svc.encoding = False
                self.ms += (time.monotonic() - self.since) * 1000
                svc.last_request_at = time.time()       # not idle: an idle unload must not come before the next turn

    def gives_up(self, wait) -> bool:
        """Whether the encode of a client that has left ends now. A stream's does. A program that waits for a whole answer gives up by
        its own clock, and often asks again: its encode goes on, for the cache, until somebody else needs the engine: a text, a request
        with other pictures, a resize, another model's request, an unload or sleep. Not while somebody waits for these very media,
        nor in the first second: a program that sent several requests leaves with all and comes back with all. Media whose encode was
        ended for a request go on to their end the next time, since a stopped video leaves nothing: two programs that rest between
        their tries would end each other's encodes for ever."""
        svc, now = self.svc, time.monotonic()
        if wait.send is not None:
            return True
        self.left = now if self.left is None else self.left
        line = svc.fifo.wanted()
        if now - self.left < 2 * wait.LOOK_S or any(wants and not self.media.isdisjoint(wants) for wants in line):
            return False
        if wait.wanted_out(self.since):
            return True
        if not (line or getattr(svc.engine, "waiting", 0) or svc.status["queued"]) or not self.media.isdisjoint(svc.encodes_ended):
            return False
        svc.encodes_ended.extend(self.media)
        return True

    def engine_again(self) -> None:
        """The next engine for the turn that is taken: the last one ended before the turn's command was sent."""
        svc = self.svc
        passing, svc.encoding = svc.encoding, False     # until it is there the others wait for this turn, as for any load
        svc.ensure_loaded(self.seen)
        svc.encoding = passing


def encode_turn(media=()):
    """The turn for one command to the encoder, which reads `media` (their names); nothing to take for a request that runs already."""
    turns = Wait.current().turns
    return nullcontext() if turns is None else turns.take(frozenset(media))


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
    request's own encode, which follows inside and finds them. There is nothing to do for pictures
    that make one group, unless more than FIRST_GROUP of them may not fit the context. Raises ContextOverflow once the
    request cannot fit whatever follows."""
    if next_group(svc.vision, pictures) == len(pictures) and (len(pictures) <= FIRST_GROUP or sum(
            _likely_rows(svc.vision, data) for data in pictures) <= _room(svc)):
        yield
        return
    request = _Request(svc, pictures)
    try:
        request.encode()
        yield
    finally:
        request.close()


def count_rows(svc, pictures: list[bytes]) -> list[int] | None:
    """For a token count: the rows of every picture, for pictures that make more than one
    group; None for fewer, which are encoded as for a request. No request follows, so a group's rows are not kept for it:
    those of a 600-page scan are 10 to 16 GB."""
    if next_group(svc.vision, pictures) == len(pictures):
        return None
    request = _Request(svc, pictures, count=True)
    try:
        request.encode()
        return [request.rows[name] for name in request.places]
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
        self.places = [sha256(data)[:32] for data in pictures]     # a picture sent twice counts twice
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

    def encode(self) -> None:
        vision, wait = self.vision, Wait.current()
        most = None
        if not self.count:
            self.refuse_too_long()
            if sum(self.rows.get(name) or _likely_rows(vision, self.data[name]) for name in self.places) > _room(self.svc):
                most = FIRST_GROUP                      # a few pages tell how many rows a page has
        todo = [name for name in self.data if name not in self.rows]
        while (n := next_group(vision, [self.data[name] for name in todo], most)) < len(todo) or (self.count and todo):
            group, todo, most = todo[:n], todo[n:], None
            self.keep_names()
            with debug.set_aside(self.lines, group):
                media = vision._encode_pinned([self.data[name] for name in group], self.pins)
            self.rows.update((name, m.rows) for name, m in zip(group, media))
            if self.count:
                vision._unpin(self.pins)
                self.pins.clear()
            else:
                self.refuse_too_long()
            time.sleep(TURN_GAP_S)
            if wait.left():
                raise ClientGone
        self.keep_names()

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
