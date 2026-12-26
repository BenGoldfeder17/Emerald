"""A request's wait for its turn: the VRAM resize queue and the single-stream FIFO, with keep-alives."""
from __future__ import annotations

import time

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
            while not got and not cancel.is_set():
                got = self.fifo.acquire(timeout=beat.left(time.monotonic(), QUEUE_BEAT_S))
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
