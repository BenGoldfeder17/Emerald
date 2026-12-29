"""A request's wait for its turn: the VRAM resize queue and the single-stream FIFO, with keep-alives."""
from __future__ import annotations

import time
from contextlib import nullcontext

from serve.engine.beat import Wait
from serve.engine.errors import NotSent
from serve.service_core import QUEUE_BEAT_S


class ServiceTurn:
    """Service's queue: where a request waits until the engine is its own."""

    def _vram_gate(self, cancel, beat):
        """A request waits here while a resize is queued, with keep-alives (`beat`: its Beat); False when it was cancelled."""
        while True:
            with self.vram_cv:
                if self.vram_queued is None:
                    return True
                self.vram_cv.wait(timeout=beat.left(time.monotonic(), QUEUE_BEAT_S))
                if self.vram_queued is None:
                    return True
            if cancel.is_set():
                return False
            if beat.due(time.monotonic(), QUEUE_BEAT_S):
                yield "ping", None

    def _loaded_turn(self, par, cancel, beat, seen, ping=("ping", None)):
        """The engine loaded for a request that stands in `live_reqs`, yielding `ping` keep-alives; False when its client left.
        `seen`: ensure_loaded's, from when the request began to wait, for its turn or for the engine.
        Requests that run in slots (`par`) take turns at that on the FIFO; the others hold it already. While others' pictures
        are encoded it is loaded, and stays so for a request in `live_reqs`: the place to wait is the engine's own line."""
        with self.fifo.place() if par else nullcontext() as place:
            while par:
                if (self.encoding and self.loaded() and not self.external_sleep and self.boot_error is None
                        and not self._vision_down() and getattr(self.engine, "asleep", False) is not True):
                    return True
                if self.fifo.acquire(timeout=Wait.LOOK_S, place=place):
                    break
                if cancel.is_set():
                    return False
                if beat.due(time.monotonic(), QUEUE_BEAT_S):
                    yield ping
        try:
            self.ensure_loaded(seen)
        finally:
            if par:
                self.fifo.release()
        return True

    def _engine_run(self, par, first, beat, prompt, cap, sampling, cancel, **kw):
        """`engine.generate`. The engine may end while a request waits for it, with nothing of the request sent: its `first`
        run then starts once more, on the engine the request loads again."""
        seen = self.load_failures       # a wait looks at the engine now and then: somebody else may have tried to load it by then
        while True:
            gen, wrote = self.engine.generate(prompt, cap, sampling, cancel, **kw), False
            try:
                for t in gen:
                    wrote = wrote or t is not None
                    yield t
                return
            except NotSent:
                if wrote or not first or cancel.is_set():
                    raise
            finally:
                gen.close()
            first = False
            if not (yield from self._loaded_turn(par, cancel, beat, seen, ping=None)):
                return

    def _unqueue(self, wait_key) -> None:
        """The request is no longer waiting."""
        with self.status_lock:
            self.status["queued"] -= 1
            self.waiting.pop(id(wait_key), None)

    def _wait_turn(self, cancel, wait_key, turn, beat, par):
        """Wait for the request's turn, yielding ("ping", None) keep-alives; the FIFO's release is registered on `turn`.
        False when it was cancelled while queued (already unqueued, `turn` closed). `par`: the request saw batch slots.
        It keeps to that and takes no FIFO here: an engine that is being started again has no slots for a moment, and
        the request waits for that start on the same FIFO."""
        try:
            open_gate = yield from self._vram_gate(cancel, beat)   # a queued VRAM resize goes first
        except BaseException:                        # the consumer closed us at a ping: no longer queued
            self._unqueue(wait_key)
            raise
        if not open_gate:                            # cancelled while queued
            self._unqueue(wait_key)
            return False
        if par or getattr(self.engine, "batch", 0):  # batch slots run requests concurrently, so no fifo
            return True
        # A request waiting for the single turn sends a keep-alive now and then, so a client with a stream idle
        # timeout does not abort a healthy queued request; one that left while queued gives its place up.
        got = False
        try:
            with self.fifo.place() as place:
                while not got and not cancel.is_set():
                    got = self.fifo.acquire(timeout=beat.left(time.monotonic(), QUEUE_BEAT_S), place=place)
                    if got:
                        turn.callback(self.fifo.release)
                    elif cancel.is_set():
                        break
                    elif beat.due(time.monotonic(), QUEUE_BEAT_S):
                        yield "ping", None
        except BaseException:                        # the consumer closed us at a ping: no longer queued
            self._unqueue(wait_key)
            raise
        if not got or cancel.is_set():
            turn.close()                             # cancellation may win while the FIFO is acquired
            self._unqueue(wait_key)
            return False
        return True
