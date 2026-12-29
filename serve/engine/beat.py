"""The signs of life of a streamed request that waits: a keep-alive whenever its client has heard nothing for ten seconds."""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar

from serve.engine.errors import ClientGone

BEAT_S = 10.0           # proxies and clients drop a stream that is quiet for longer, some after 15 s


class Beat:
    """When a request's client last heard something. A request has one, and each of its waits asks it, from the router's line
    to the reply's own windows: with a clock of their own, two waits of nine seconds would be eighteen seconds of silence."""
    __slots__ = ("at",)

    KEY = "beat"        # where the server's `stamps` of a request hold it

    def __init__(self, at: float | None = None):
        self.at = time.monotonic() if at is None else at

    @classmethod
    def of(cls, stamps: dict | None) -> Beat:
        """The one in a request's `stamps`; a new one where the caller brought none."""
        if stamps is None:
            return cls()
        if cls.KEY not in stamps:
            stamps[cls.KEY] = cls()
        return stamps[cls.KEY]

    def heard(self, now: float) -> None:
        """Something goes out to the client now. An API that sends nothing of an event it was given puts the earlier time back."""
        self.at = now

    def left(self, now: float, every: float = BEAT_S) -> float:
        """How long a wait may last before the next keep-alive is due."""
        return max(0.0, min(every, self.at + every - now))

    def due(self, now: float, every: float = BEAT_S) -> bool:
        """Whether a keep-alive is due. Then it counts as sent: the caller yields it at once."""
        if now - self.at < every:
            return False
        self.at = now
        return True


class Wait:
    """The request this thread serves, for the waits of the server that can yield nothing to its stream: whether its client
    has left, and keep-alives sent at once. A thread that serves no request has one that is never left and says nothing."""
    EVERY_S = BEAT_S
    LOOK_S = 0.5            # how often a wait looks at the client
    turns = None            # how a request that is being prepared takes a turn for each encode (encode_groups.EncodeTurns)
    _of_thread: ContextVar = ContextVar("wait", default=None)

    def __init__(self, client=None, beat: Beat | None = None, send=None, wanted_out=lambda since: False):
        """`client()`: the event that is set when the client leaves, watched from the first call. `send()`: a keep-alive to
        a stream; None for a reply that is no stream. `wanted_out(since)`: Router.wanted_out for the request's model."""
        self._client, self._left, self.beat, self.send, self.wanted_out = client, None, beat or Beat(), send, wanted_out

    @classmethod
    def current(cls) -> Wait:
        return cls._of_thread.get() or cls()

    def set_current(self) -> None:
        self._of_thread.set(self)

    @contextmanager
    def as_current(self):
        token = self._of_thread.set(self)
        try:
            yield
        finally:
            self._of_thread.reset(token)

    @property
    def cancel(self) -> threading.Event:
        if self._left is None:
            self._left = threading.Event() if self._client is None else self._client()
        return self._left

    def is_set(self) -> bool:
        """Whether the client has left: this stands for its event where a wait takes one."""
        return self.cancel.is_set()

    def say(self) -> None:
        """A keep-alive now. A client that cannot be written to has left."""
        if self.send is not None:
            try:
                self.send()
            except OSError:
                self.cancel.set()

    def left(self) -> bool:
        """What a wait asks at every look: whether the client has left; it gets its keep-alive when one is due."""
        if self.beat.due(time.monotonic(), self.EVERY_S):
            self.say()
        return self.is_set()

    @classmethod
    def look(cls, gone=None) -> None:
        """At each step of work or a wait on this thread: its request hears something when it is time, and ClientGone ends it when
        the client has left. `gone`: the client's event, for a caller that brings its own."""
        if cls.current().left() or gone is not None and gone.is_set():
            raise ClientGone

    @contextmanager
    def holding(self, turn, wants=None):
        """`turn` (serve.util.turn.Turn), waited for with looks at the client; ClientGone when it has left. `wants`: Turn.place."""
        with turn.place(wants) as place:
            while not turn.acquire(timeout=self.LOOK_S, place=place):
                if self.left():
                    raise ClientGone
        try:
            yield
        finally:
            turn.release()
