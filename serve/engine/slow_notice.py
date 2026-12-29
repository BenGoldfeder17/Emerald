"""What the console says when the engine finds its replies much slower than they were (src/program/serve/slow_notice.hpp).

    INFO slow=clock slow_times=<n>
    INFO slow=none

The first line comes once when the notice begins, the second when replies run at their usual speed again. Both stay in the
engine's facts, where GET /metrics shows them (`engine.slow`, `engine.slow_times`) and the page reads them.
"""
from __future__ import annotations

import threading
import time

KEYS = ("slow", "slow_times")


def slow_text(facts: dict) -> str | None:
    """The console's sentence for an engine's `slow` fact; None for one this server does not know."""
    cause, times = facts.get("slow"), facts.get("slow_times")
    if cause == "none":
        return "replies run at their usual speed again"
    if cause == "clock" and isinstance(times, int):
        return (f"replies are about {times} times slower than after the start, probably because the GPU's clock is stuck. "
                "Close other programs that use the GPU and wait a minute. If it stays slow, save your work, click Stop Emerald, "
                "then hibernate the laptop (type shutdown /h in a Terminal window)")
    return None


class SlowConsole:
    """Says one engine's notice in the console, from a thread of its own: the thread that reads the engine's output carries
    every reply, and a console takes nothing while text is marked in its window. The thread lives only while there is
    something to say. A second warning comes no sooner than QUIET_S after the one before, and only if it still holds then."""

    QUIET_S = 900.0

    def __init__(self, quiet_s: float = QUIET_S):
        self.quiet_s = quiet_s
        self._cv = threading.Condition()                # never held over a write
        self._want = self._said = "none"
        self._text = ""
        self._next = 0.0                                # when the next warning may come
        self._running = self._closed = False

    def feed(self, facts: dict) -> None:
        """The facts of an INFO line; returns at once."""
        text = slow_text(facts) if "slow" in facts else None
        if text is None:
            return
        with self._cv:
            self._want, self._text = facts["slow"], text
            self._cv.notify_all()
            if not self._running and not self._closed:
                try:
                    threading.Thread(target=self._say, name="slow_notice", daemon=True).start()
                    self._running = True
                except RuntimeError:                    # no thread to be had: /metrics has the fact all the same
                    pass

    def close(self) -> None:
        """The engine ended: what was not said yet is no longer true."""
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    def _next_line(self) -> str | None:
        """Waits until there is a line to say; None when there is none."""
        with self._cv:
            while not self._closed and self._want != self._said:
                left = 0.0 if self._want == "none" else self._next - time.monotonic()
                if left <= 0:
                    self._said = self._want
                    if self._want == "none":
                        return self._text
                    self._next = time.monotonic() + self.quiet_s
                    return "warning: " + self._text
                self._cv.wait(left)
            self._running = False
            return None

    def _say(self) -> None:
        while (line := self._next_line()) is not None:
            try:
                print(f"[server] {line}", flush=True)
            except (OSError, ValueError):               # a full disk, a closed console: no reason to stop anything
                pass


def without_slow(info: dict) -> dict:
    """An engine's facts for the engine that starts after it: whether it was slow is not among them."""
    return {k: v for k, v in info.items() if k not in KEYS}
