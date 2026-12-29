"""Who goes next: the requests waiting for the control lines, and first-come admission to the batch slots."""
from __future__ import annotations

import itertools
from collections.abc import Set

class Waiter:
    __slots__ = ("ticket", "pinned_session")

    def __init__(self, ticket: int, pinned_session: str | None):
        self.ticket = ticket
        self.pinned_session = pinned_session


class LineWaiter:
    """A request waiting for the control lines: the tokens it still has to read, whether it is a read that gave way, the
    tokens later requests were let read ahead of it, and whether it is a reply already under way that only goes on (its
    thinking reached its limit, or it moves into a slot). `weighs`: the tokens it counts as for those it passes, for an encode,
    which reads none and takes long. Compared by identity."""
    __slots__ = ("to_read", "gave_way", "passed", "goes_on", "weighs")

    GOES_ON_MAX = 256       # tokens: with more to read its conversation is gone from its slot, and it waits like a new one

    def __init__(self, to_read: int, gave_way: bool = False, goes_on: bool = False, weighs: int = 0):
        self.to_read, self.gave_way, self.passed, self.weighs = to_read, gave_way, 0, weighs
        # `to_read` is the server's guess. A pass that turned out to read more, and gave way, is no exception any more: two of
        # them would give way to each other for ever.
        self.goes_on = goes_on and not gave_way and to_read <= self.GOES_ON_MAX


class LineOrder:
    """Who goes first among the requests that wait for the control lines, by what each still has to read. A request with
    at most half as much to read passes another one, and a read that gave way lets no other pass. Each request that came
    later and goes first counts against the one it passes (at least `PASS_MIN` tokens); once they add up to what that one
    has to read, nobody passes it any more: it waits at most about twice as long as its own read. A reply that only goes on
    is before all of them, for its client sees it stand still and it costs the others one short step; it had its own turn as
    a new request before, so there are never more of them than replies under way. `waiters` is in order of arrival. All
    calls are made under the caller's lock."""
    PASS_MIN = 256          # an admission takes the engine about as long as this many tokens, however little it reads

    @staticmethod
    def much_shorter(a: int, b: int) -> bool:
        return a * 2 <= b

    @staticmethod
    def due(waiters: list[LineWaiter]) -> LineWaiter | None:
        """The request nobody goes before: a reply that goes on, else the first that has been passed enough."""
        return next((w for w in waiters if w.goes_on), None) or next((w for w in waiters if w.passed >= w.to_read), None)

    @classmethod
    def behind(cls, w: LineWaiter, waiters: list[LineWaiter]) -> bool:
        """Whether another waiting request goes before `w`."""
        due = cls.due(waiters)
        if due is not None:
            return due is not w
        return any(e is not w and (cls.much_shorter(e.to_read, w.to_read) or
                                   (e.gave_way and not w.gave_way and not cls.much_shorter(w.to_read, e.to_read)))
                   for e in waiters)

    @classmethod
    def worth_yielding(cls, left: int, waiters: list[LineWaiter]) -> bool:
        """Whether a read with `left` tokens to go should give way: the request that goes next is much shorter."""
        due = cls.due(waiters)
        return any(cls.much_shorter(e.to_read, left) for e in (waiters if due is None else [due]))

    @classmethod
    def went(cls, w: LineWaiter, waiters: list[LineWaiter]) -> None:
        """`w` got the lines: those that came before it were passed."""
        for e in waiters:
            if e is w:
                break
            e.passed += max(w.to_read, w.weighs, cls.PASS_MIN)


class RoomWaiter:
    """A request's place in the line for KV room: `arrival` orders it, `ends` is the slot-end count when it last asked."""
    __slots__ = ("arrival", "ends")

    def __init__(self, arrival: int):
        self.arrival, self.ends = arrival, None


class AdmissionQueue:
    """The oldest eligible request takes the next free slot. All calls are made under the caller's lock."""

    def __init__(self):
        self.waiters, self._tickets = [], itertools.count()
        self.room, self._arrivals = [], itertools.count()

    def join(self, pinned_session: str | None = None) -> Waiter:
        w = Waiter(next(self._tickets), pinned_session)
        self.waiters.append(w)
        return w

    def leave(self, w: Waiter) -> None:
        if w in self.waiters:
            self.waiters.remove(w)

    def may_go(self, w: Waiter, busy_sessions: Set[str] = frozenset()) -> bool:
        """Waiters pinned to a busy session keep their place without blocking free slots."""
        if not self.waiters:
            return True
        first = next((waiter for waiter in self.waiters if waiter.pinned_session not in busy_sessions), None)
        return first is w

    def arrive(self) -> RoomWaiter:
        """A request's place for KV room, fixed for its life: older requests are served first."""
        return RoomWaiter(next(self._arrivals))

    def _room_enter(self, w: RoomWaiter) -> None:
        if w not in self.room:
            self.room.append(w)
            self.room.sort(key=lambda x: x.arrival)

    def room_may_ask(self, w: RoomWaiter, ends: int, idle: bool) -> bool:
        """Whether `w` may ask the engine for room now. With nobody waiting for room any request may; once one waits,
        only the oldest asks, and only after a slot ended since its last ask (or when no slot runs)."""
        if not self.room:
            return True
        self._room_enter(w)
        return self.room[0] is w and (w.ends is None or w.ends != ends or idle)

    def room_refused(self, w: RoomWaiter, ends: int) -> None:
        """The engine had no room for `w`: it keeps its place and asks again after the next slot end."""
        self._room_enter(w)
        w.ends = ends

    def room_leave(self, w: RoomWaiter) -> None:
        """`w` was admitted, or gave up; the next oldest asks at once."""
        if w not in self.room:
            return
        head = self.room[0] is w
        self.room.remove(w)
        if head and self.room:
            self.room[0].ends = None

    def __len__(self) -> int:
        return len(self.waiters)
