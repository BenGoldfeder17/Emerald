"""Which waiting request goes first (by what it still has to read), and which slot a new conversation takes over."""
import threading
import time
import unittest
import unittest.mock

from serve.engine.process import ProcessEngine
from serve.tests.test_parallel import ParallelCase
from serve.util.text import ByteTokenizer


def engine(held, ago, args=()):
    """An engine whose idle slots hold `held` tokens, last used `ago` seconds ago."""
    e = ProcessEngine("missing-executable", list(args), lazy=True)
    n, now = len(held), time.time()
    e.batch, e.slot_order = n, list(range(n))
    e.slot_busy, e.slot_held, e.slot_used = [False] * n, list(held), [now - a for a in ago]
    e.slot_epoch, e.slot_owner, e.slot_thread = [0] * n, {}, [None] * n
    return e


DISK = ["--conversation-cache-mib", "2048", "--conversation-cache-disk-mib", "8192"]
RAM = ["--conversation-cache-mib", "2048"]


class SlotToGiveUp(unittest.TestCase):
    # what the slots hold, how long ago each was used, the caches -> the slot a new conversation takes
    CASES = [
        ("an empty slot first", [190000, 0, 2000, 2000], [900, 1, 60, 30], (), 1),
        ("of like sizes the one used longest ago", [5000, 5200, 4900, 5100], [40, 300, 20, 60], (), 1),
        ("a short one before the long one used a while ago", [190000, 2000, 2000, 2000], [600, 60, 30, 10], (), 1),
        ("also when the cache on disk keeps the long one", [190000, 2000, 2000, 2000], [300, 60, 30, 20], DISK, 1),
        ("the long one goes when nobody came back to it", [190000, 2000, 2000, 2000], [36000, 60, 30, 10], (), 0),
        ("a conversation the cache keeps costs little", [100000, 8000], [60, 60], DISK[2:], 0),    # 8,000: under its floor
        ("one that no cache keeps stays", [100000, 8000], [60, 60], (), 1),
        ("a long one in use, a short one left for an hour", [190000, 2000], [5, 3600], DISK, 1),
    ]

    def test_cases(self):
        for name, held, ago, args, want in self.CASES:
            with self.subTest(name):
                self.assertEqual(engine(held, ago, args).pick_slot([0] * len(held), 50000), want)

    def test_a_long_conversation_does_not_keep_its_slot_for_good(self):
        """Short chats come every 10 s, none continues another: the long conversation nobody continues loses its slot."""
        for args in ((), DISK):
            e = engine([190000, 300, 300, 300], [0, 0, 0, 0], args)
            e.slot_used = [0.0] * 4
            with unittest.mock.patch("serve.engine.process_slots.time.time", side_effect=lambda: now):
                for now in range(10, 36000, 10):
                    slot = e.pick_slot([0] * 4, 300)
                    if slot == 0:
                        break
                    e.slot_used[slot] = now
            self.assertEqual(slot, 0)
            self.assertLess(now, 7200)
            self.assertGreater(now, 60)


class Line(unittest.TestCase):
    """The order of the requests that wait for the control lines (LineOrder)."""

    # in order of arrival: (name, tokens still to read, gave way, tokens let ahead of it) -> who goes next
    CASES = [
        ("half as much passes", [("a", 1000, False, 0), ("b", 500, False, 0)], {"b"}),
        ("more than half does not have to", [("a", 1000, False, 0), ("b", 501, False, 0)], {"a", "b"}),
        ("the shortest of three", [("a", 9000, False, 0), ("b", 3000, False, 0), ("c", 100, False, 0)], {"c"}),
        ("a read that gave way before a new one", [("new", 3000, False, 0), ("gave", 2800, True, 0)], {"gave"}),
        ("and only a much shorter one passes it", [("gave", 2800, True, 0), ("b", 1500, False, 0)], {"gave"}),
        ("what is left of it counts", [("new", 1500, False, 0), ("gave", 700, True, 0)], {"gave"}),
        ("one passed enough goes before a short one", [("a", 9000, False, 9000), ("b", 10, False, 0)], {"a"}),
        ("the first of two passed enough", [("a", 9000, False, 9100), ("b", 500, False, 600), ("c", 9, False, 0)], {"a"}),
    ]

    def test_cases(self):
        from serve.engine.slots import LineOrder, LineWaiter
        for name, waiting, want in self.CASES:
            with self.subTest(name):
                line = []
                for _, n, gave_way, passed in waiting:
                    line.append(LineWaiter(n, gave_way))
                    line[-1].passed = passed
                self.assertEqual({waiting[i][0] for i, w in enumerate(line) if not LineOrder.behind(w, line)}, want)

    def test_somebody_always_goes_next(self):
        import random
        from serve.engine.slots import LineOrder, LineWaiter
        rnd = random.Random(1)
        for _ in range(3000):
            line = [LineWaiter(rnd.choice([1, 50, 100, 199, 200, 400, 401, 9000]), rnd.random() < 0.4) for _ in range(rnd.randint(1, 7))]
            for w in line:
                w.passed = rnd.choice([0, 0, 0, w.to_read])
            self.assertTrue(any(not LineOrder.behind(w, line) for w in line))

    def test_a_stream_of_short_requests_does_not_starve_a_long_one(self):
        from serve.engine.slots import LineOrder, LineWaiter
        for short in (1, 256, 5000, 95000):
            long = LineWaiter(190000)
            line, read = [long, LineWaiter(short)], 0
            for _ in range(5000):
                w = next(w for w in line if not LineOrder.behind(w, line))
                LineOrder.went(w, line)
                line.remove(w)
                if w is long:
                    break
                read += short
                line.append(LineWaiter(short))
            self.assertIs(w, long)
            self.assertLessEqual(read, 190000 + short)

    def test_a_read_gives_way_only_to_the_one_that_goes_next(self):
        from serve.engine.slots import LineOrder, LineWaiter
        short, long = LineWaiter(100), LineWaiter(9000)
        self.assertTrue(LineOrder.worth_yielding(5000, [long, short]))
        self.assertFalse(LineOrder.worth_yielding(150, [long, short]))      # nearly done
        long.passed = 9000                                                  # the long one is due: it would go first
        self.assertFalse(LineOrder.worth_yielding(5000, [long, short]))
        self.assertTrue(LineOrder.worth_yielding(20000, [long, short]))


class WhatTheServerKnows(unittest.TestCase):
    """ReadBook: what a prompt still has to be read, from the prompts read before."""

    HEAD = "<|im_start|>user\n"
    OPEN = "<|im_end|>\n<|im_start|>assistant\n"

    def setUp(self):
        from serve.engine.read_book import ReadBook
        from serve.prompt import PromptText
        self.Book = ReadBook
        self.text = lambda *turns: PromptText(ByteTokenizer(), "".join(
            self.HEAD + t + self.OPEN + (r + "<|im_end|>\n" if r is not None else "") for t, r in turns))

    def read(self, book, slot, prompt, held=0, **kw):
        n = len(prompt.text)                    # a token a character
        book.start(slot, prompt, n, held, **kw)
        book.done(slot)
        return n

    def test_the_next_turn_of_a_conversation_in_its_slot(self):
        book, first = self.Book(), self.text(("x" * 9000, None))
        n = self.read(book, 0, first)
        after = self.text(("x" * 9000, "a reply"), ("more", None))
        new = len(after.text) - n
        self.assertEqual(book.to_read(after, n + new, [n + 6, 0], [False, False]), new)
        self.read(book, 0, first, reply=list(b"a reply"))                                       # ids: its bytes
        self.assertEqual(book.to_read(after, n + new, [n + 6, 0], [False, False]), new - 6)     # the reply too
        self.read(book, 0, first, reply=list(b"thinking about it, then a reply"))
        self.assertEqual(book.to_read(after, n + new, [n + 30, 0], [False, False]), new)        # not its thinking
        self.assertEqual(book.to_read(after, n + new, [n, 0], [True, False]), new)              # it is running
        self.assertEqual(book.to_read(first, n, [n, 0], [False, False]), 1)                     # asked again
        other = self.text(("y" * 9000, None))
        self.assertEqual(book.to_read(other, len(other.text), [n, 0], [False, False]), len(other.text))

    def test_a_reply_written_back_without_its_thinking(self):
        from serve.prompt import PromptText
        book, first = self.Book(), PromptText(None, "x" * 9000 + self.OPEN + "<think>\n")
        n = self.read(book, 0, first)
        after = PromptText(None, "x" * 9000 + self.OPEN + "a reply" + self.OPEN)
        left = book.to_read(after, len(after.text), [n + 500], [False])
        self.assertLessEqual(left, len(after.text) - 9000)

    def test_an_edited_turn_goes_back_to_the_turn_before(self):
        book, a = self.Book(), "x" * 5000
        n1 = self.read(book, 0, self.text((a, None)))
        n2 = self.read(book, 0, self.text((a, "ok"), ("y" * 4000, None)), held=n1 + 2)
        edited = self.text((a, "ok"), ("y" * 100 + "z" * 3900, None))
        self.assertEqual(book.to_read(edited, len(edited.text), [n2], [False]), len(edited.text) - n1)

    def test_a_prompt_that_is_still_being_read_counts_for_nobody(self):
        book, first = self.Book(), self.text(("x" * 9000, None))
        book.start(0, first, 9000)
        self.assertEqual(book.to_read(first, 9000, [0], [True]), 9000)
        book.done(0)
        self.assertEqual(book.to_read(first, 9000, [0], [True]), 1)

    def test_a_conversation_out_of_its_slot(self):
        long, short = self.text(("x" * 30000, None)), self.text(("y" * 50, None))
        after = self.text(("x" * 30000, "ok"), ("more", None))
        n = len(after.text)
        for args, saved in ((DISK, True), (RAM, True), ((), False)):
            with self.subTest(args=args):
                book = self.Book(args)
                held = self.read(book, 0, long)
                self.read(book, 0, short, held=held)
                left = book.to_read(after, n, [90], [False], {})
                self.assertEqual(left < n / 8, saved, left)
                self.assertGreaterEqual(left, 30000 / 16 if saved else n)    # its way back is not free
        book = self.Book(DISK)
        held = self.read(book, 0, long)
        self.read(book, 0, short, held=held)
        # it comes back to a slot: known there again
        held = self.read(book, 0, after, held=90)
        self.assertEqual([c.tokens for c in book.left], [len(short.text)])
        self.assertEqual(book.to_read(after, n, [held], [False]), 1)

    def saved(self, book, prompt, cache):
        """Whether the book says that the cache still holds the conversation of `prompt`, at the CONV line `cache`."""
        n = len(prompt.text)
        return book.to_read(prompt, n, [0] * 4, [False] * 4, cache) < n / 8

    # the caches, the size of the chat that leaves its slot, the engine's CONV line before that (None: none yet), and
    # the CONV lines after it -> whether the chat is still saved. The caches evict the one used longest ago.
    GONE = [
        ("a full disk cache: one of the 8 it held went", DISK, 30000, {"disk_files": 8, "disk_evicted": 3},
         [({"disk_files": 8, "disk_evicted": 4}, True), ({"disk_files": 8, "disk_evicted": 11}, True),
          ({"disk_files": 8, "disk_evicted": 12}, False)]),
        ("the same after a restart, before any CONV line: it went straight to disk", DISK, 30000, None,
         [({"disk_files": 8, "disk_evicted": 1, "disk_written": 1}, True),
          ({"disk_files": 8, "disk_evicted": 8, "disk_written": 8}, True),
          ({"disk_files": 8, "disk_evicted": 9, "disk_written": 9}, False)]),
        ("after a restart, first to RAM", DISK, 30000, None,
         [({"parked": 1, "disk_files": 8, "disk_evicted": 0, "disk_written": 0}, True),
          ({"parked": 1, "disk_files": 8, "disk_evicted": 8, "disk_written": 8}, True),
          ({"parked": 1, "disk_files": 8, "disk_evicted": 9, "disk_written": 9}, False)]),
        ("an empty disk cache", DISK, 30000, {"disk_files": 0, "disk_evicted": 0},
         [({"disk_files": 1, "disk_evicted": 0}, True), ({"disk_files": 1, "disk_evicted": 1}, False)]),
        ("RAM only: what is parked there counts, whatever its size", RAM, 3000, {"parked": 3, "evictions": 5},
         [({"parked": 3, "evictions": 8}, True), ({"parked": 3, "evictions": 9}, False)]),
        ("a short one beside long ones on their way to disk", DISK, 3000, {"parked": 2, "evictions": 0, "disk_evicted": 0},
         [({"parked": 3, "evictions": 2, "disk_evicted": 7}, True), ({"parked": 3, "evictions": 3}, False)]),
    ]

    def test_when_a_conversation_is_gone_from_the_cache(self):
        for name, args, size, before, later in self.GONE:
            book, chat = self.Book(args), self.text(("x" * size, None))
            held = self.read(book, 0, chat)
            self.read(book, 0, self.text(("y" * 50, None)), held=held, cache=before)
            for cache, want in later:
                with self.subTest(name, cache=cache):
                    self.assertEqual(self.saved(book, chat, cache), want)

    def test_the_conversations_before_it_in_ram_reach_the_disk_before_it(self):
        """What leaves a slot goes to RAM and from there to disk, in turn: those ahead of it are evicted first."""
        book, line = self.Book(DISK), {"parked": 0, "evictions": 0, "disk_files": 0, "disk_evicted": 0}
        chats = [self.text((c * 30000, None)) for c in "abcd"]
        held = self.read(book, 0, chats[0])
        for i in (1, 2, 3):
            self.read(book, 0, chats[i], held=held, cache={**line, "parked": i - 1})
        for evicted, want in ((0, [True] * 3), (1, [False, True, True]), (2, [False, False, True]), (3, [False] * 3)):
            now = {**line, "disk_files": 3 - evicted, "disk_evicted": evicted, "disk_written": 3}
            with self.subTest(evicted=evicted):
                self.assertEqual([self.saved(book, c, now) for c in chats[:3]], want)

    def test_one_that_came_back_is_not_ahead_any_more(self):
        book = self.Book(RAM)
        a, b, c = (self.text((x * 30000, None)) for x in "abc")
        n = self.read(book, 0, a)
        self.read(book, 0, b, held=n, cache={"parked": 0, "evictions": 0})
        self.read(book, 0, c, held=n, cache={"parked": 1, "evictions": 0})       # RAM: a, b
        self.read(book, 1, a, cache={"parked": 2, "evictions": 0})               # a is in a slot again: b is next to go
        self.assertTrue(self.saved(book, b, {"parked": 1, "evictions": 0}))
        self.assertFalse(self.saved(book, b, {"parked": 1, "evictions": 1}))

    def test_a_cleared_cache_holds_nothing(self):
        """`cleared` counts the engine's CACHE lines: what had left its slot by then is read again, what a slot holds stays."""
        line = {"parked": 0, "disk_files": 3, "disk_evicted": 2, "disk_written": 1}
        for args in (DISK, RAM):
            for first in (None, line):                      # also when the engine had said nothing of its cache yet
                with self.subTest(args=args, first=first):
                    book = self.Book(args)
                    gone, moved, kept, running, new = (self.text((c * 30000, None)) for c in "abcde")
                    n = self.read(book, 0, gone, cache=first)
                    self.read(book, 0, moved, held=n, cache=first)
                    self.read(book, 1, kept, cache=first)
                    book.start(2, running, n, cache=first)
                    held, busy = [0, n, 0], [False, False, True]    # the engine moved slot 0's conversation to the cache
                    left = lambda chat, cache: book.to_read(chat, n, held, busy, cache)
                    self.assertTrue(all(left(c, first) < n / 8 for c in (gone, moved, kept)))
                    now = {**(first or {}), "cleared": 1}
                    self.assertEqual([left(gone, now), left(moved, now), left(kept, now)], [n, n, 1])
                    book.done(2)                                    # it was read while the cache was cleared
                    held[2], busy[2] = n, False
                    self.assertEqual(left(running, now), 1)
                    self.read(book, 1, new, held=n, cache=now)      # what leaves a slot from now on is saved again
                    self.assertLess(left(kept, now), n / 8)
                    self.assertEqual(left(gone, now), n)

    def test_the_line_before_the_next_look_can_be_a_start(self):
        book, a, b = self.Book(RAM), self.text(("a" * 30000, None)), self.text(("b" * 30000, None))
        n = self.read(book, 0, a, cache={})
        self.read(book, 1, b, cache={"cleared": 1})
        self.assertEqual(book.to_read(a, n, [0, n], [False, False], {"cleared": 1}), n)

    def test_the_size_of_a_saved_conversation(self):
        """MiB of the engines' own lines "the outgoing conversation of N tokens went to RAM (M MiB)" on the presets' settings."""
        q4, muse, m5, c3 = (["--kv", kv, "--conversation-cache-mib", "1"] for kv in ("int8", "int8", "fp8", "fp16"))
        for arch, args, tokens, mib in (
                ("qwen4exp", q4, 11059, 377), ("qwen4exp", q4, 36055, 660), ("qwen4exp", q4, 131502, 1740),
                ("qwen4exp", ["--kv", "nvfp4"], 193539, 1427), ("qwen4exp", ["--kv", "nvfp4"], 949412, 6571),
                ("museglimmer", muse, 8426, 223), ("museglimmer", muse, 69471, 635),
                ("mistral5", m5, 16865, 226), ("mistral5", m5, 58692, 488),
                ("nemotronh", c3, 8929, 243), ("nemotronh", c3, 60538, 642)):
            with self.subTest(arch, tokens=tokens):
                self.assertAlmostEqual(self.Book(args, arch).size(tokens) / 2 ** 20 / mib, 1.0, delta=0.2)
        self.assertEqual(self.Book([], None).size(1000), 1000 << 14)            # a model nobody measured

    def test_whether_a_cache_can_take_a_conversation(self):
        """The figure of one chat of 11,000 tokens, 34 KiB a token, would call a chat of 250,000 tokens too large for 8 GiB."""
        shipped = ["--kv", "int8", "--conversation-cache-mib", "2048", "--conversation-cache-disk-mib", "8192"]
        self.assertEqual(self.Book(shipped, "qwen4exp").tier(262144), "disk_evicted")
        small = ["--kv", "int8", "--conversation-cache-mib", "300", "--conversation-cache-disk-mib", "300"]
        self.assertIsNone(self.Book(small, "qwen4exp").tier(11059))             # 377 MiB; 16 KiB a token said 173
        long = ["--kv", "int8", "--conversation-cache-disk-mib", "8192"]
        self.assertEqual(self.Book(long, "museglimmer").tier(1000000), "disk_evicted")      # 6.6 GiB, not 15

    def test_the_pass_after_the_thinking_limit_keeps_the_conversation(self):
        """The wrap-up pass sends ids, the next turn is text again."""
        book, first = self.Book(), self.text(("x" * 9000, None))
        n = self.read(book, 0, first)
        ids = [120] * (n + 40)
        book.start(0, ids, len(ids), n + 39, n + 39)
        book.done(0)
        after = self.text(("x" * 9000, "ok"), ("more", None))
        self.assertLess(book.to_read(after, len(after.text), [n + 60], [False]), 90)

    def test_a_picture_conversation(self):
        book = self.Book()
        book.start(0, [7, 8, 9] * 1000, 3000)
        book.done(0)
        self.assertEqual(book.to_read([7, 8, 9] * 1000 + [1, 2, 3], 3003, [3000], [False]), 3)

    def test_the_book_stays_small(self):
        book = self.Book(DISK)
        for i in range(200):
            self.read(book, i % 4, self.text((f"{i} " * 100000, None)), held=1)
        self.assertLessEqual(len(book.left), book.CHATS)
        self.assertLessEqual(sum(len(c.key) for c in book.left), book.CHARS)
        for c in list(book.slots.values()) + book.left:
            self.assertLessEqual(len(c.marks), c.MARKS)


class OverTheServer(ParallelCase):
    """The same through the server, with the fake engine behind it."""

    def turns(self, *texts):
        body, out = [], None
        for t in texts:
            body += ([{"role": "assistant", "content": out}] if out is not None else []) + [{"role": "user", "content": t}]
            out = self.say(body)
        return body + [{"role": "assistant", "content": out}]

    def say(self, messages):
        import json
        import urllib.request
        body = {"model": "basalt", "messages": messages, "max_tokens": 16, "reasoning_effort": "none"}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())["choices"][0]["message"]["content"]

    def together(self, *chats):
        """(messages, seconds before it is sent), each in a thread of its own; the replies."""
        out = {}
        threads = [threading.Thread(target=lambda i=i, m=m: out.setdefault(i, self.say(m))) for i, (m, _) in enumerate(chats)]
        for th, (_, wait) in zip(threads, chats):
            time.sleep(wait)
            th.start()
        return threads, out

    def reads(self):
        return [x.split() for x in self.log.read_text().splitlines()]

    def test_a_long_chat_with_a_short_message_goes_before_a_new_prompt(self):
        self.start(4, slot_cache=True, continuous=True)
        chat = self.turns("x" * 3000)
        before = len(self.reads())
        with self.engine.ctl:
            threads, out = self.together(([{"role": "user", "content": "y" * 1000}], 0),
                                         (chat + [{"role": "user", "content": "go on"}], 0.2))
            end = time.time() + 10
            while len(self.engine.wait_lens) < 2 and time.time() < end:
                time.sleep(0.01)
        for th in threads:
            th.join(30)
        self.assertEqual(sorted(out.values()), ["ok, done."] * 2)
        sizes = [int(x[2]) for x in self.reads()[before:] if x[0] == "BGEN"]
        self.assertGreater(sizes[0], 3000, sizes)       # the chat: about 40 tokens to read, the new prompt 1,000

    def test_a_pass_that_goes_on_with_its_reply_counts_as_read(self):
        """The consumer stops the first pass (a thinking limit does), and the next one waits: it has next to nothing to read."""
        from serve.prompt import PromptText
        for solo in (False, True):
            with self.subTest(solo=solo):
                self.start(4, slot_cache=True, continuous=not solo, slot0_solo=solo, solo_any=solo)
                asked, take = [], self.engine._take_control
                self.engine._take_control = lambda cancel, to_read, **kw: asked.append(to_read) or take(cancel, to_read, **kw)
                stamps, prompt = {}, PromptText(self.svc.tok, "LONGREPLY " + "x" * 2000)
                gen, got = self.engine.generate(prompt, 60, {}, threading.Event(), stamps=stamps), []
                for t in gen:
                    if t is not None:
                        got.append(int(t))
                    if len(got) == 12:
                        break
                gen.close()
                self.assertEqual(asked, [2010])
                more = prompt.ids() + got + [10]
                list(self.engine.generate(more, 8, {}, threading.Event(), stamps=stamps))
                self.assertLess(asked[1], 64, asked)
                self.tearDown()

    def test_a_long_read_gives_way_to_a_long_chat_with_a_short_message(self):
        self.start(4, slot_cache=True, continuous=True, ready=16384)
        chat = self.turns("x" * 6000)
        threads, out = self.together(([{"role": "user", "content": "y" * 5000}], 0),
                                     (chat + [{"role": "user", "content": "go on"}], 0.3))
        for th in threads:
            th.join(30)
        self.assertEqual(sorted(out.values()), ["ok, done."] * 2)
        self.assertTrue(any(x[0] == "YIELD" for x in self.reads()), self.reads())


if __name__ == "__main__":
    unittest.main()
