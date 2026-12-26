"""The signs of life of a streamed request that waits: a keep-alive whenever its client has heard nothing for ten seconds."""
from __future__ import annotations

import time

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
