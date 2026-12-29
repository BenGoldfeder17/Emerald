"""The thinking tokens a reply may still write: the engine's `think_cap=` key (src/program/serve/think_cap.hpp).

The engine ends the reply on the limit's own token, wherever in a decode window it lies, so the server can close the
thinking there. This side follows the same tokens by the same rule: a request that the engine runs in several parts (alone,
in a batch slot, alone again) names in each part what is left and the start of an opening or a close it stopped in, and
`reached` tells the limit's end from any other.

A run for the thinking alone (`alone`: the thinking has a temperature of its own) also ends where the thinking ends: on the
token that completes its close, or, before the model opened it, on the first token that is none of its opening's. `ended`
tells that end from the limit's. Only an engine that says `INFO think_cap=2` knows it.
"""
from __future__ import annotations

from collections import deque

THINK_CAP_KEY = "_think_cap"        # sampling key: the pass's ThinkCap
TAIL = 16                           # the last tokens kept, and the longest close or opening
NO_LIMIT = 2**31 - 1                # the largest count the engine reads: a run for the thinking alone may have no limit


class ThinkCap:
    """`ends`: the spellings (token ids) that close the thinking. `opening`: the ids with which the model opens a block
    itself, empty when the prompt opened it. `inside`: the pass starts in the thinking. `left`: the thinking tokens it may
    write; None until the server has settled the limit, and then nothing is sent. `alone`: the run ends with the thinking."""

    def __init__(self, ends=(), opening=(), inside: bool = True, left: int | None = None, alone: bool = False):
        self.ends = [e for e in (tuple(int(t) for t in e) for e in ends) if 0 < len(e) <= TAIL]
        self.opening = tuple(int(t) for t in opening) if len(opening) <= TAIL else ()
        self.inside, self.left, self.alone = inside, left, alone
        self.ended = self.past = False      # the thinking ended and the run with it; the engine went on past that
        self.tail: deque[int] = deque(maxlen=TAIL)

    @classmethod
    def parse(cls, text: str) -> "ThinkCap":
        """The value of a think_cap= key (tests)."""
        left, inside, ends, opening, *begun = text.split(":")
        cap = cls([e.split(",") for e in ends.split("/") if e], opening.split(",") if opening else (), inside[0] == "1", int(left),
                  inside[1:] == "e")
        cap.tail.extend(int(t) for b in begun for t in b.split(","))
        return cap

    @property
    def reached(self) -> bool:
        """The thinking is open and has written all it may, or it ended in a run for it alone: the engine ends the run here."""
        return self.ended or self.left is not None and self.inside and self.left <= 0

    @property
    def missed(self) -> bool:
        """The reply went on past that token: the engine did not end the run there."""
        return self.past or self.reached and self.left < 0

    def note(self, token: int) -> None:
        """One token of the reply. It counts when the thinking is open after it."""
        if self.left is None or not self.inside and not self.opening:
            return
        if self.ended:
            self.past = True
            return
        self.tail.append(int(token))
        if self.inside:
            if any(self._ends_with(e) for e in self.ends):
                self.inside, self.ended = False, self.alone
                self.tail.clear()
            else:
                self.left -= 1
        elif self._ends_with(self.opening):
            self.inside = True
            self.left -= 1
            self.tail.clear()
        elif self.alone and tuple(self.tail) != self.opening[:len(self.tail)]:
            self.ended = True

    def _ends_with(self, ids: tuple[int, ...]) -> bool:
        return len(self.tail) >= len(ids) and tuple(self.tail)[-len(ids):] == ids

    def begun(self) -> tuple[int, ...]:
        """The last tokens, as far as they begin what the rule waits for next: a close inside the thinking, else the opening."""
        last = tuple(self.tail)
        waits = self.ends if self.inside else [self.opening]
        for n in range(len(last), 0, -1):
            if any(len(ids) > n and ids[:n] == last[-n:] for ids in waits):
                return last[-n:]
        return ()

    def key(self) -> str:
        """The key for a run that goes on from here ("": this reply has no limit any more)."""
        if self.left is None or not self.inside and not self.opening:
            return ""
        ends = "/".join(",".join(map(str, e)) for e in self.ends)
        begun = ",".join(map(str, self.begun()))
        return f" think_cap={max(1, self.left)}:{int(self.inside)}{'e' if self.alone else ''}:{ends}:{','.join(map(str, self.opening))}" + \
            (f":{begun}" if begun else "")
