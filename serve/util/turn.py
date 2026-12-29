"""A lock that goes to whoever has waited longest, also to one that waits in steps."""
from __future__ import annotations

import threading
from contextlib import contextmanager


class Turn:
    """Used as a threading.Lock. That one goes to whoever has stood in one wait the longest, so a waiter that looks at its
    client twice a second starts again at the back each time, and beside others that wait ten seconds at a stretch its turn
    never came."""

    class _Place:
        here = False                # somebody stands at it now, in `acquire`
        wants = None                # the media it is to encode (their names), of an encode's place

    def __init__(self):
        self._cv, self._held, self._line = threading.Condition(threading.Lock()), False, []

    @contextmanager
    def place(self, wants=None):
        """A place in the line for a wait in steps: each `acquire(timeout=..., place=it)` goes on with the same one. Between two
        steps the turn never waits for its owner: it goes to the next who is there, and the place stays where it is."""
        place = self._Place()
        place.wants = wants
        with self._cv:
            self._line.append(place)
        try:
            yield place
        finally:
            with self._cv:
                if place in self._line:
                    self._line.remove(place)

    def acquire(self, blocking: bool = True, timeout: float = -1, place=None) -> bool:
        with self._cv:
            if not blocking:            # who does not wait does not go before those who do
                if self._held or any(p.here for p in self._line):
                    return False
                self._held = True
                return True
            passing, got = place is None, False
            place = self._Place() if passing else place
            if place not in self._line:
                self._line.append(place)
            place.here = True
            try:
                got = self._cv.wait_for(lambda: not self._held and next(p for p in self._line if p.here) is place,
                                        None if timeout < 0 else timeout)
                self._held = self._held or got
                return got
            finally:
                place.here = False
                if got or passing:
                    self._line.remove(place)
                self._cv.notify_all()   # the next one is the first now

    def release(self) -> None:
        with self._cv:
            if not self._held:
                raise RuntimeError("release of a turn that nobody has")
            self._held = False
            self._cv.notify_all()

    def wanted(self) -> list:
        """What each of those in the line wants to encode; None: something else."""
        with self._cv:
            return [place.wants for place in self._line]

    def locked(self) -> bool:
        return self._held

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()
