"""Everything at once that takes the server's locks while pictures are read: new and cached pictures, pictures the engine has
lost, videos, texts, raw completions, clients that leave, unload, sleep, resize, and an engine that is killed. No reply may
hold another request's words or pictures, and it all has to end in time: a deadlock ends the run with every thread's stack."""
import collections
import faulthandler
import itertools
import os
import random
import sys
import threading
import time
import unittest
from unittest import mock

from serve.engine import encode_groups
from serve.engine.errors import EngineDied
from serve.tests.test_encode_turns import Served, clip, picture

SECONDS = float(os.environ.get("BASALT_STRESS_S", 8))
HARD_END_S = SECONDS + 40


class Stress(Served):
    PICTURES, CLIPS = [picture(n) for n in range(14)], [clip(n) for n in range(4)]

    def client(self, seed):
        rng = random.Random(seed)
        while not self.over.is_set():
            self.quiet.wait(5)
            n = next(self.numbers)
            kind = rng.choice(("text", "raw", "pictures", "pictures", "many", "video", "leaves"))
            pictures = rng.sample(self.PICTURES, {"pictures": rng.randint(1, 3), "many": 7}.get(kind, 0))
            clips = [rng.choice(self.CLIPS)] if kind == "video" else []
            body, path = self.body(n, pictures, clips, stream=rng.random() < 0.6, words=rng.choice((0, 0, 1200))), "/v1/chat/completions"
            if kind == "raw":
                body, path = {"model": "basalt", "prompt": f"<<{n}>>", "max_tokens": 99, "stream": body["stream"]}, "/v1/completions"
            with self.lock:
                self.running += 1
            began = time.monotonic()
            try:
                if kind == "leaves":
                    s = self.open(self.body(n, rng.sample(self.PICTURES, 3), stream=True))
                    time.sleep(rng.random() * 0.06)
                    s.close()
                    self.count["left"] += 1
                    continue
                status, text = self.text_of(self.finish(self.open(body, path)))
                if (status, text) == (200, self.expected(n, pictures, clips)):
                    self.count[kind] += 1
                elif any(began <= at for at in list(self.kills)) and "engine" in text:
                    self.count["503"] += 1
                else:
                    self.wrong.append((n, kind, status, text, self.expected(n, pictures, clips)))
            except Exception as e:      # noqa: BLE001 - reported at the end
                self.wrong.append((n, kind, repr(e)))
            finally:
                with self.lock:
                    self.running -= 1

    def operator(self, seed):
        """Ends, sleeps and resizes the engine at any moment, and now and then when no request runs, so that some of it happens."""
        rng, turns = random.Random(seed), itertools.cycle(("unload", "sleep", "vram"))
        while not self.over.is_set():
            time.sleep(rng.random() * 0.02)
            alone = rng.random() < 0.12
            if alone:
                self.quiet.clear()
                end = time.monotonic() + 5
                while self.running and time.monotonic() < end:
                    time.sleep(0.002)
            what = next(turns) if alone else rng.choice(("unload", "sleep") * 9 + ("vram",))
            try:
                got = self.svc.vram(rng.choice((512, 1024))) if what == "vram" else getattr(self.svc, what)()
                got = got.get("status") if isinstance(got, dict) else str(got)
                self.count[f"{what}: {got}"] += 1
            except (ValueError, EngineDied):
                self.count[f"{what}: refused"] += 1
            self.quiet.set()

    def killer(self, seed):
        rng = random.Random(seed)
        while not self.over.wait(0.4 + rng.random()):
            self.kills.append(time.monotonic())         # before it happens: a request that hears of it began earlier
            self.world.children[-1].kill()
            self.kills.append(time.monotonic() + 0.2)

    def run_all(self, slots):
        faulthandler.dump_traceback_later(HARD_END_S, exit=True, file=sys.__stderr__)
        self.addCleanup(faulthandler.cancel_dump_traceback_later)
        self.start(slots=slots, picture_s=0.004, forgets=0.1, seed=slots)
        for patch in (mock.patch.object(encode_groups, "encode_seconds", lambda rows, least: 1.0), mock.patch.object(encode_groups, "GROUP_S", 2.0),
                      mock.patch.object(encode_groups, "TURN_GAP_S", 0.002), mock.patch("serve.util.vram.process_by_gpu", lambda *a: {})):
            self.enterContext(patch)
        self.vision.cache_limit = 1500                  # three or four pictures: the others are encoded again and again
        self.svc.vram_reserve = 2048
        self.over, self.quiet, self.lock = threading.Event(), threading.Event(), threading.Lock()
        self.quiet.set()
        self.numbers, self.running, self.count, self.wrong, self.kills = iter(range(1, 1 << 30)), 0, collections.Counter(), [], []
        threads = [threading.Thread(target=self.client, args=(100 * slots + k,), daemon=True) for k in range(7)]
        threads += [threading.Thread(target=f, args=(slots,), daemon=True) for f in (self.operator, self.killer)]
        for t in threads:
            t.start()
        time.sleep(SECONDS)
        self.over.set()
        self.quiet.set()
        for t in threads:
            t.join(35)
        self.assertEqual([t for t in threads if t.is_alive()], [])
        self.assertEqual(self.wrong, [])
        again = self.said.getvalue().count("(their conversation is gone)")
        print(f"{slots} places: {dict(self.count)}, {len(self.kills) // 2} kills, {len(self.world.children)} engines, "
              f"{self.encodes()} encodes, {again} times rows were asked for again", file=sys.__stderr__, flush=True)
        for kind in ("text", "raw", "pictures", "many", "video", "left", "unload: unloaded", "sleep: asleep", "vram: ok"):
            self.assertGreater(self.count[kind], 0, (kind, self.count))
        self.assertGreater(again, 0)
        self.assertGreater(len(self.world.children), 3)
        self.assertLess(self.count["503"], sum(self.count[k] for k in ("text", "raw", "pictures", "many", "video")))
        self.svc.vram_queued = None
        self.assertClean()

    def test_with_four_places(self):
        self.run_all(4)

    def test_with_one_place(self):
        self.run_all(0)


if __name__ == "__main__":
    unittest.main()
