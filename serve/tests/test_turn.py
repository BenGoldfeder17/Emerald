"""serve.util.turn.Turn: the lock of the service's turn, in the order of arrival."""
import threading
import time
import unittest

from serve.util.turn import Turn


class Order(unittest.TestCase):
    def setUp(self):
        self.turn, self.went = Turn(), []

    def waits(self, name, step=None):
        """A thread that takes the turn once, in one wait or in steps, and says so in `went`."""
        stands = threading.Event()

        def run():
            with self.turn.place() as place:
                stands.set()
                while not self.turn.acquire(timeout=-1 if step is None else step, place=place):
                    pass
            self.went.append(name)
            self.turn.release()
        t = threading.Thread(target=run, daemon=True)
        t.start()
        self.addCleanup(t.join, 5)
        self.assertTrue(stands.wait(5))
        return t

    def test_who_waits_in_steps_keeps_the_place(self):
        with self.turn:
            threads = [self.waits("first"), self.waits("looks", 0.005), self.waits("third"), self.waits("fourth")]
            time.sleep(0.1)                             # twenty looks
        for t in threads:
            t.join(5)
        self.assertEqual(self.went, ["first", "looks", "third", "fourth"])
        self.assertEqual((self.turn.locked(), self.turn._line), (False, []))

    def test_beside_others_that_come_again_and_again(self):
        # each of four has the turn for 10 ms and asks for it again at once; one looks at its client every 2 ms
        over, turns = threading.Event(), []

        def again():
            while not over.is_set():
                with self.turn:
                    turns.append(1)
                    time.sleep(0.01)
        others = [threading.Thread(target=again, daemon=True) for _ in range(4)]
        for t in others:
            t.start()
        time.sleep(0.05)
        before = len(turns)
        self.waits("looks", 0.002).join(5)
        waited = len(turns) - before
        over.set()
        for t in others:
            t.join(5)
        self.assertEqual(self.went, ["looks"])
        self.assertLessEqual(waited, 8)                 # 4 or 5; one more for each time it was at its client just then

    def test_the_turn_does_not_wait_for_who_is_at_its_client(self):
        with self.turn.place() as mine:
            with self.turn:
                self.assertFalse(self.turn.acquire(timeout=0.001, place=mine))
            self.waits("next").join(5)                  # the place before it is empty at the moment
            self.assertEqual(self.went, ["next"])
            self.assertTrue(self.turn.acquire(timeout=0, place=mine))
            self.turn.release()

    def test_who_does_not_wait_goes_before_nobody(self):
        self.assertTrue(self.turn.acquire(blocking=False))
        self.assertFalse(self.turn.acquire(blocking=False))
        waiter = self.waits("waits")
        while not self.turn._line[0].here:
            time.sleep(0.001)
        self.turn._held = False                         # free, and the waiter has not woken yet
        self.assertFalse(self.turn.acquire(blocking=False))
        self.turn._held = True
        self.turn.release()
        waiter.join(5)
        self.assertTrue(self.turn.acquire(blocking=False))

    def test_as_a_lock(self):
        with self.turn:
            t0 = time.monotonic()
            self.assertFalse(self.turn.acquire(timeout=0.05))
            self.assertGreaterEqual(time.monotonic() - t0, 0.05)
        self.assertEqual((self.turn.locked(), self.turn._line), (False, []))
        with self.assertRaises(RuntimeError):
            self.turn.release()


if __name__ == "__main__":
    unittest.main()
