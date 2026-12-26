"""What a waiting prompt still has to be read, as far as the server can tell before the engine matches it.

The engine says what its slots hold of a prompt (`PMATCH`) only to the request that has the control lines, and a waiting
request does not have them. `ReadBook` keeps the prompts the slots served last, and those whose conversation left its slot
for the conversation cache, and compares a new prompt with them. Its answer orders the waiting requests and nothing else:
what is reused is the engine's own match. Where the book does not know, it says that nothing is held, so a prompt then
counts with its whole length.
"""
from __future__ import annotations

import threading
from array import array

from serve.engine.flags import flag_int, flag_value
from serve.models.kv_formats import saved_sizes
from serve.prompt import PromptText


# Bringing a saved conversation back, against reading it: 13,000 tokens took 80 to 160 ms and 193,552 tokens 224 ms on
# Qwen4 (about 2 s and 30 s to read), 61,602 tokens 1,081 ms at worst. A share on the careful side of most of them.
SAVED_SHARE = 1 / 16
SAVED_STATES = 4                # three or four in most chats, nine at most
SAVED_BYTES = 16 << 10          # a token of a model or format that `saved_sizes` does not know, checkpoints included
DISK_MIN_TOKENS = 8192          # the disk cache's own floor for most models (--conversation-cache-disk-min-tokens)
RAM, DISK = "evictions", "disk_evicted"     # each tier's count of evictions in the engine's CONV line


def prompt_key(prompt):
    """A prompt as one string that compares fast: its text, or the bytes of its ids (a picture's request)."""
    return prompt.text if isinstance(prompt, PromptText) else array("i", map(int, prompt)).tobytes()


def shared_start(a, b) -> int:
    """The length of the start two keys share."""
    if type(a) is not type(b):
        return 0
    lo, hi = 0, min(len(a), len(b))
    if a[:hi] == b[:hi]:
        return hi
    while hi - lo > 1:          # a[:lo] == b[:lo], a[:hi] != b[:hi]
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


class Chat:
    """A conversation as its last prompt: `marks` are the ends of its prompts, (length of the key, tokens), where the
    engine keeps a checkpoint; `read` is false while the last of them is still being read. Once it has left its slot,
    `held` is what it held there, `tier` the cache that took it, `seen` that cache's evictions at that moment and
    `ahead` the conversations it evicts before this one (`early`: beside those it held when the engine started)."""
    __slots__ = ("key", "tokens", "marks", "read", "held", "tier", "seen", "ahead", "early", "tok", "reply")

    # The engine's turn checkpoint is before the header that opens the reply, which the next turn may write in other
    # words (without its thinking): a prompt that parts from the last one inside this much of its end continues it.
    HEADER = 64
    OPENING = 8                 # tokens of the reply that tell whether a prompt goes on with it
    MARKS = 6                   # the engine keeps this many checkpoints of a conversation (--prompt-cache)

    def __init__(self, key, tokens: int, marks=(), tok=None, reply=()):
        self.key, self.tokens = key, tokens
        self.marks = [m for m in marks if m[0] < len(key)][-(self.MARKS - 1):] + [(len(key), tokens)]
        self.read, self.held, self.tier, self.seen, self.ahead, self.early = False, 0, None, 0, 0, False
        self.tok, self.reply = tok, reply       # the prompt's tokenizer (None: the key is ids), and the reply so far

    def covers(self, key, held: int = 0) -> int:
        """The tokens of `key`'s prompt this conversation can give back; `held`: its tokens with the reply."""
        same = shared_start(self.key, key)
        marks = self.marks if self.read else self.marks[:-1]
        found = max((t for at, t in marks if at - self.HEADER <= same and 2 * same >= at), default=0)
        if self.read and same == len(self.key) < len(key) and self._replied(key[same:]):
            return max(found, held)
        return found

    def _replied(self, rest) -> bool:
        """Whether `rest`, what a prompt holds after this one, goes on with the reply (its thinking may be left out)."""
        ids = [int(t) for t in self.reply[:self.OPENING]]
        if not ids:
            return False
        opening = array("i", ids).tobytes() if self.tok is None else self.tok.decode(ids).rstrip("\ufffd")
        return bool(opening) and rest[:len(opening)] == opening


class ReadBook:
    CHATS = 32                  # conversations out of their slot that the book remembers
    CHARS = 24 << 20            # and the length of their keys together

    def __init__(self, args=(), arch: str | None = None):
        self.lock = threading.Lock()
        self.slots: dict[int, Chat] = {}
        self.left: list[Chat] = []              # out of their slot, the one that left first ahead
        self.ram = (flag_int(args, "--conversation-cache-mib") or 0) << 20
        self.disk = (flag_int(args, "--conversation-cache-disk-mib") or 0) << 20
        low = flag_int(args, "--conversation-cache-disk-min-tokens")
        self.disk_min = DISK_MIN_TOKENS if low is None or low < 0 else low
        self.found: int | None = None           # what the disk cache held when the engine started; None: not known yet
        self.cleared, self.moved = 0, False     # the times the cache was emptied, and whether a slot's chat may be gone with it
        self.state_bytes, self.token_bytes = saved_sizes(arch, flag_value(args, "--kv")) or (0, SAVED_BYTES)

    def size(self, tokens: int) -> int:
        """About the bytes a conversation of `tokens` tokens takes in a cache."""
        return SAVED_STATES * self.state_bytes + tokens * self.token_bytes if tokens > 0 else 0

    def tier(self, tokens: int) -> str | None:
        """The cache that takes a conversation of `tokens` tokens when its slot is given up; None: it is lost."""
        size = self.size(tokens)
        if self.disk_min <= tokens and 0 < size <= self.disk:
            return DISK
        return RAM if 0 < size <= self.ram else None

    def loss(self, tokens: int) -> float:
        """What giving up a slot with `tokens` tokens costs when its conversation comes back, in tokens to read."""
        return tokens * (SAVED_SHARE if self.tier(tokens) else 1.0)

    def _look(self, cache: dict) -> None:
        """Work out from the first CONV line what the disk cache held at the start: it outlives the engine, whose
        counts begin at 0 and whose first line comes only with the first conversation that leaves a slot."""
        if self.found is None and "disk_files" in cache:
            self.found = max(0, cache["disk_files"] + cache.get(DISK, 0) - cache.get("disk_written", 0))
        if cache.get("cleared", 0) != self.cleared:         # what was in the caches is gone, also what came before the start
            self.cleared, self.moved, self.found = cache.get("cleared", 0), True, 0
            self.left.clear()

    def _leave(self, chat: Chat, held: int, cache: dict) -> None:
        """`chat` leaves its slot with `held` tokens. Its cache evicts the conversation used longest ago, so all that it
        holds now go first; the way to the disk leads through RAM, so those parked there for the disk do too."""
        chat.held, chat.tier = held, self.tier(held)
        chat.seen, chat.ahead, chat.early = cache.get(chat.tier, 0), cache.get("parked", 0), False
        if chat.tier == DISK:
            chat.ahead = min(chat.ahead, sum(1 for c in self.left if c.tier == DISK)) + cache.get("disk_files", 0)
            chat.early = "disk_files" not in cache
        self.left.append(chat)

    def _come_back(self, chat: Chat, cache: dict) -> None:
        """`chat` is in a slot again: it is not evicted ahead of those that left after it any more."""
        at, saved = self.left.index(chat), self._still_saved(chat, cache)
        self.left.pop(at)
        for c in self.left[at:]:
            if saved and c.tier == chat.tier:
                c.ahead -= 1

    def _still_saved(self, chat: Chat, cache: dict) -> bool:
        """Whether `chat`, out of its slot, is still in its cache: more evictions since than went ahead of it mean no."""
        ahead = max(0, chat.ahead + ((self.found or 0) if chat.early else 0))
        return chat.tier is not None and cache.get(chat.tier, 0) - chat.seen <= ahead

    def to_read(self, prompt, n: int, held, busy, cache: dict | None = None) -> int:
        """The tokens a prompt of `n` tokens still has to be read, with a saved conversation's way back counted as
        `SAVED_SHARE` of its tokens. `held`, `busy`: the slots' tokens and whether they run; `cache`: the CONV line."""
        key, best, cache = prompt_key(prompt), 0.0, cache or {}
        with self.lock:
            self._look(cache)
            if self.moved:                      # an idle slot that holds nothing: its conversation was in the cache as well
                self.moved = False
                for slot in [s for s in self.slots if s < len(held) and not busy[s] and held[s] == 0]:
                    del self.slots[slot]
            for slot, chat in self.slots.items():
                idle = slot < len(held) and not busy[slot]
                got = min(chat.covers(key, held[slot] if idle else 0), n - 1)
                if idle and got > held[slot]:   # the engine moved it out of the slot, or its request was cancelled
                    got = got * (1 - SAVED_SHARE) if held[slot] == 0 and self.tier(chat.tokens) else held[slot]
                best = max(best, got)
            for chat in self.left:
                got = min(chat.covers(key, chat.held), n - 1) * (1 - SAVED_SHARE)
                if got > best and self._still_saved(chat, cache):
                    best = got
        return max(1, int(n - best))

    def start(self, slot: int, prompt, n: int, held: int = 0, meet: int = 0, cache: dict | None = None,
              reply=()) -> None:
        """`slot` reads this prompt from now on; `held`: the tokens it held until now, `meet`: those the engine matched,
        `reply`: the list its reply's tokens are added to."""
        key, cache = prompt_key(prompt), cache or {}
        with self.lock:
            self._look(cache)
            old, parent = self.slots.pop(slot, None), None
            if old is not None and old.read and type(old.key) is not type(key) and meet >= old.tokens:
                # a further pass of the same request, as ids (the end of its thinking): the next turn is text again
                old.read = False
                self.slots[slot] = old
                return
            if old is not None and old.covers(key):
                parent = old
            else:
                if old is not None and old.read:
                    self._leave(old, max(old.tokens, held), cache)
                back = max(self.left, key=lambda c: c.covers(key), default=None)
                if back is not None and back is not old and back.covers(key) >= back.tokens:
                    parent = back               # it comes back from the cache
                    self._come_back(back, cache)
            same = shared_start(parent.key, key) if parent is not None else 0
            marks = [m for m in (parent.marks if parent.read else parent.marks[:-1]) if m[0] - Chat.HEADER <= same] \
                if parent is not None else ()
            self.slots[slot] = Chat(key, n, marks, getattr(prompt, "tok", None), reply)
            while len(self.left) > self.CHATS or (len(self.left) > 1 and sum(len(c.key) for c in self.left) > self.CHARS):
                self.left.pop(0)

    def done(self, slot: int) -> None:
        """`slot` has read its prompt to the end."""
        with self.lock:
            if slot in self.slots:
                self.slots[slot].read = True
