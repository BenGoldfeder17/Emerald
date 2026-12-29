"""Whose turn it is: the order in which the router lets requests go and changes the loaded model."""
from __future__ import annotations

import collections
import time

WAITING, LEFT = "waiting", "left"
POOL_PREFIX_CHARS = 4096

# A change of model costs 6 to 14 s on a laptop, so a loaded model does a little more work before it goes. While a
# request waits for another model, a later request for the loaded one still goes first when
#   * it can start at once (the model has a free slot),
#   * the model is known for short replies (below),
#   * fewer than PASS_MAX requests went ahead of the waiting one, in its whole wait, and
#   * the waiting one has waited less than PASS_S, counted from the load of the model that is in its way.
# The two limits hold for each waiting request, so nobody starves: past either one the rule is strictly first come, first
# served, and the change starts when the running replies end. They bound how many requests go ahead and when they start,
# not how long they run: a reply that went ahead is finished first, however long it gets.
PASS_MAX = 8
PASS_S = 15.0
# Nothing says beforehand how long a reply will be, so the model's last ones have to: requests go ahead only on a model
# whose last RECENT replies, KNOWN of them at the least, all took LONG_S or less. One long reply can still go ahead after
# short ones. It is then the last until RECENT short ones have followed it.
LONG_S = 15.0
RECENT = 8
KNOWN = 3
# A program that sends one request after the other has none in the queue between two of them. When another model's request
# was already waiting while such a request ran, the change is held for this long after its end, for the next one to come.
# A hold that was for nothing is the model's last, until requests for it follow each other that closely again.
FOLLOW_UP_S = 1.0


class Turn:
    """A request's place: waiting in the queue, then granted until it leaves. A preload holds nothing once granted;
    a `home` preload (home-model) also gives way to any request for another model queued before its load starts."""
    __slots__ = ("svc", "state", "error", "holds", "at", "replica", "generation", "forced", "session", "prefix", "home",
                 "passed", "granted", "replied")

    def __init__(self, svc, holds: bool = True, *, generation: bool = False, session: bytes | None = None, prefix: str = "",
                 forced: bool = False, at: float | None = None, home: bool = False):
        self.svc, self.holds, self.state, self.error = svc, holds, WAITING, None
        self.at = time.time() if at is None else at
        self.home = home
        self.passed = 0                                 # the later requests that went ahead of it
        self.granted = self.at                          # when it was let go
        self.replied = True                             # the request got its reply (False: refused, given up, failed)
        self.replica, self.generation, self.session = svc, generation, session
        self.forced = forced
        self.prefix = prefix[:POOL_PREFIX_CHARS]


class RouterTurns:
    """Router's rule for the queue. Router supplies the queue, the loaded models and their books, `_victims` and the
    grants; every method's caller holds the router's lock."""

    def _wanting_out(self, svc):
        """The first waiting turn for a model not loaded that needs `svc` gone, queued before any of its own; else None."""
        for turn in self.queue:
            if turn.svc is svc:                         # its own waiting request is ahead of any swap
                return None
            if turn.svc not in self.active:
                return turn if svc in self._victims(turn.svc) else None
        return None

    def _leaving(self, svc) -> bool:
        """`svc` takes no turn whatever waits: it is not loaded, or being unloaded or swapped out."""
        return svc not in self.active or self._unloading is svc or (
            self.swap is not None and svc in self.swap["victims"])

    def _held_back(self, svc) -> bool:
        """Whether turns for `svc` wait rather than go: it is leaving, or a request queued before its own needs it gone."""
        return self._leaving(svc) or self._wanting_out(svc) is not None

    def _note_reply(self, turn) -> None:
        """`turn` has ended: how long its reply took. Requests that generate nothing say nothing about replies, nor does
        one refused after its turn, given up or ended by an error, unless it took long."""
        took = time.time() - turn.granted
        if turn.generation and (turn.replied or took > LONG_S):
            self.reply_s.setdefault(turn.svc, collections.deque(maxlen=RECENT)).append(took)

    def _replies_short(self, svc) -> bool:
        """Whether the model's last replies were all short, and enough of them to tell."""
        took = self.reply_s.get(svc, ())
        return len(took) >= KNOWN and max(took) <= LONG_S

    def _patient(self, waiting, svc) -> bool:
        """Whether requests for the loaded `svc` may still go ahead of `waiting`. Not once an engine of it has died: the
        next request would load it again, only for the change to end it."""
        since = max(waiting.at, self.loaded_at.get(svc, 0.0))
        return (waiting.holds and waiting.passed < PASS_MAX and time.time() - since < PASS_S
                and self._replies_short(svc) and all(getattr(r, "loaded", lambda: True)() for r in self.replicas_for(svc)))

    def _pass(self, svc) -> bool:
        """Let one request for `svc` go ahead of the one that waits for `svc` to leave, if the limits allow it; it is
        counted on every request that waits for a load."""
        waiting = None if self._leaving(svc) else self._wanting_out(svc)
        if waiting is None or not self._patient(waiting, svc):
            return False
        replicas = self.replicas_for(svc)
        if self.busy[svc] >= sum(self._replica_slots(r) for r in replicas):
            return False
        if any(getattr(r.engine, "asleep", False) is True for r in replicas):   # it would have to wake first
            return False
        for turn in self.queue:
            turn.passed += turn.svc not in self.active
        return True

    def _follow_up_wait(self, waiting, victims) -> float:
        """The seconds the swap for `waiting` is still held for the next request of a program that uses a victim now."""
        now = time.time()
        return max((min(self.left_at[v] + FOLLOW_UP_S - now, FOLLOW_UP_S) for v in victims
                    if v not in self.no_follow_up and waiting.at < self.left_at.get(v, 0.0) and self._patient(waiting, v)),
                   default=0.0)

    def _note_arrival(self, svc) -> None:
        """A request for `svc` came: whether it followed the last one closely."""
        if time.time() - self.left_at.get(svc, 0.0) < FOLLOW_UP_S:
            self.no_follow_up.discard(svc)

    def _next_swap(self):
        """((the model to load next, the loaded models it ends), None) once its swap may start, else (None, the seconds
        after which to look again, None: at the next change). The queued requests that may go, go first."""
        for turn in [t for t in self.queue if t.home and any(o.holds and o.svc is not t.svc for o in self.queue)]:
            self.queue.remove(turn)                     # the home load gives way: a request wants another model
            turn.state = LEFT
        for svc in dict.fromkeys(t.svc for t in self.queue):
            if not self._held_back(svc):
                self._grant_batch(svc)
                continue
            for turn in [t for t in self.queue if t.svc is svc and t.holds]:
                if not self._has_slot(turn) or not self._pass(svc):
                    break
                self.queue.remove(turn)
                self._grant(turn)
                self.cv.notify_all()
        head = next((t for t in self.queue if t.svc not in self.active), None)
        if head is None or self._unloading:
            return None, None
        victims = self._victims(head.svc)
        if any(self.busy[v] for v in victims):
            return None, None
        wait = self._follow_up_wait(head, victims)
        if wait > 0:
            return None, wait
        self.no_follow_up.update(v for v in victims if time.time() - self.left_at.get(v, 0.0) >= FOLLOW_UP_S)
        return (head.svc, victims), None

    asked_out = 0.0             # when a sleep, an unload or a pause was last asked for (time.monotonic)

    def ask_out(self) -> None:
        """A sleep, an unload or a pause is asked for. "busy" may be its answer now; an encode whose client has left ends for it,
        so that the next try finds the engine free. The caller holds no lock."""
        self.asked_out = time.monotonic()

    def wanted_out(self, svc, since: float) -> bool:
        """Whether `svc` is to go: a request waits for a model in its place, or `ask_out` came after `since`. Takes the lock."""
        with self.cv:
            return self.asked_out > since or self._wanting_out(self.primary.get(svc, svc)) is not None
