"""POST /v1/cache/clear and ProcessEngine.clear_cache: the engine's CACHE answer rides its own queue, so the lines of a
request in flight are never disturbed by it."""
import json
import queue
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.engine.errors import EngineDied
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.engine.process_run import EngineRun
from serve.engine.read_book import ReadBook
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.prompt import PromptText
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
FIGURES = {"conversations": 3, "ram_mib": 120, "disk_conversations": 2, "disk_mib": 900}


class CacheClearRoute(unittest.TestCase):
    """200 with the engine's figures, 202 while it still reads, 409 an engine that cannot or refuses, 503 a dead engine."""

    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "ok")
        self.httpd = serve(Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")),
                           port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(self.httpd.server_close)

    def post(self, body=b"{}"):
        req = urllib.request.Request(self.base + "/v1/cache/clear", data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_an_engine_without_a_cache_refuses_409(self):
        status, body = self.post()
        self.assertEqual(status, 409)
        self.assertIn("no conversation cache", body["error"]["message"])

    def test_the_figures_answer_200_with_each_models_row(self):
        self.engine.clear_cache = lambda: dict(FIGURES)
        status, body = self.post()
        self.assertEqual(status, 200)
        self.assertEqual({k: body[k] for k in FIGURES}, FIGURES)
        self.assertEqual(body["status"], "ok")
        self.assertEqual([r["status"] for r in body["models"]], ["ok"])
        self.assertEqual({k: body["models"][0][k] for k in FIGURES}, FIGURES)

    def test_an_engine_that_still_reads_answers_202(self):
        self.engine.clear_cache = lambda: {"status": "queued", "message": "queued: runs when the current read or reply has ended"}
        status, body = self.post()
        self.assertEqual((status, body["status"]), (202, "queued"))
        self.assertEqual({k: body[k] for k in FIGURES}, dict.fromkeys(FIGURES, 0))
        self.assertEqual([(r["status"], r["message"]) for r in body["models"]],
                         [("queued", "queued: runs when the current read or reply has ended")])

    def test_a_refusal_is_409_and_a_dead_engine_503(self):
        for exc, code in ((ValueError("the engine refused"), 409),
                          (EngineDied("the engine is not running"), 503)):
            with self.subTest(code=code):
                self.engine.clear_cache = lambda exc=exc: (_ for _ in ()).throw(exc)
                status, body = self.post()
                self.assertEqual((status, body["error"]["message"]), (code, str(exc)))


class ProcessClearCache(unittest.TestCase):
    """ProcessEngine.clear_cache with a fake engine: the reply goes to cache_q, never to the reply queues."""

    def fake(self):
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.ended = False
        e.lines = queue.Queue()
        e.prompt_q = queue.Queue()
        e.slot_q = []
        e.trace_q = queue.Queue()
        e.cache_q = queue.Queue()
        e.cache_lock = threading.Lock()
        e.wlock = threading.Lock()
        self.writes = []
        e.proc = SimpleNamespace(poll=lambda: None, terminated=False,
                                 stdin=SimpleNamespace(write=self.writes.append, flush=lambda: None),
                                 terminate=lambda: setattr(e.proc, "terminated", True))
        return e

    def answer_after_the_send(self, e, line):
        def later():
            while not self.writes:
                time.sleep(0.005)
            e.cache_q.put(line)
        threading.Thread(target=later, daemon=True).start()

    def test_the_figures_end_the_call(self):
        e = self.fake()
        self.answer_after_the_send(e, "CACHE conversations=3 ram_mib=120 disk_conversations=2 disk_mib=900\n")
        self.assertEqual(e.clear_cache(timeout=5), FIGURES)
        self.assertEqual(self.writes, ["CACHE CLEAR\n"])

    def test_an_err_reply_raises_the_engines_why(self):
        e = self.fake()
        self.answer_after_the_send(e, "CACHE ERR the cache is off\n")
        with self.assertRaisesRegex(ValueError, "cache is off"):
            e.clear_cache(timeout=5)

    def test_no_answer_is_queued_and_a_stale_answer_is_dropped(self):
        e = self.fake()
        self.assertEqual(e.clear_cache(timeout=0.2)["status"], "queued")
        self.writes.clear()
        e.cache_q.put("CACHE conversations=9 ram_mib=9 disk_conversations=9 disk_mib=9\n")   # an earlier call's late answer
        self.answer_after_the_send(e, "CACHE conversations=0 ram_mib=0 disk_conversations=0 disk_mib=0\n")
        self.assertEqual(e.clear_cache(timeout=5)["conversations"], 0)

    def test_a_retry_waits_for_the_outstanding_clear_and_reports_its_own_figures(self):
        """The first command still waits for the engine: it clears for the retry too, so no second one is sent. Once it has
        answered, the retry sends its own and gives those figures, not the first one's."""
        e = self.fake()
        for _ in range(2):
            self.assertEqual(e.clear_cache(timeout=0.01)["status"], "queued")
        self.assertEqual(self.writes, ["CACHE CLEAR\n"])
        self.writes.clear()
        waiting, get = threading.Event(), e.cache_q.get

        def blocked(**kwargs):
            waiting.set()
            return get(**kwargs)

        def late():
            if waiting.wait(5):
                e.cache_q.put("CACHE conversations=9\n")

        e.cache_q.get = blocked
        threading.Thread(target=late, daemon=True).start()
        self.answer_after_the_send(e, "CACHE conversations=0\n")
        self.assertEqual(e.clear_cache(timeout=5), {"conversations": 0})
        self.assertEqual(self.writes, ["CACHE CLEAR\n"])

    def test_a_retry_drops_a_late_refusal_and_hears_of_the_engines_end(self):
        for late in ("CACHE ERR earlier refusal\n", None):
            with self.subTest(late=late):
                e = self.fake()
                self.assertEqual(e.clear_cache(timeout=0.01)["status"], "queued")
                self.writes.clear()
                e.cache_q.put(late)
                if late is None:
                    with self.assertRaises(EngineDied):
                        e.clear_cache(timeout=1)
                    self.assertEqual(self.writes, [])
                else:
                    self.answer_after_the_send(e, "CACHE conversations=0\n")
                    self.assertEqual(e.clear_cache(timeout=1), {"conversations": 0})

    def test_a_restarted_engine_owes_no_answer(self):
        e = self.fake()
        self.assertEqual(e.clear_cache(timeout=0.01)["status"], "queued")
        proc, e._run = e.proc, EngineRun(ended=False)
        e.proc = proc
        self.writes.clear()
        self.answer_after_the_send(e, "CACHE conversations=2\n")
        self.assertEqual(e.clear_cache(timeout=5), {"conversations": 2})

    def test_a_second_caller_waits_no_longer_than_the_first(self):
        """Its time runs while the first caller's command still waits for the engine, and that command clears for both."""
        e, first = self.fake(), []
        t = threading.Thread(target=lambda: first.append(e.clear_cache(timeout=20)), daemon=True)
        t.start()
        while not self.writes:
            time.sleep(0.005)
        second = []
        u = threading.Thread(target=lambda: second.append(e.clear_cache(timeout=0.2)), daemon=True)
        u.start()
        u.join(5)
        self.assertEqual([x["status"] for x in second], ["queued"])
        e.cache_q.put("CACHE conversations=3 ram_mib=120 disk_conversations=2 disk_mib=900\n")
        t.join(5)
        self.assertEqual(first, [FIGURES])
        self.assertEqual(self.writes, ["CACHE CLEAR\n"])
        self.assertFalse(e.cache_lock.locked())

    def test_the_eof_sentinel_raises_engine_died(self):
        e = self.fake()
        self.answer_after_the_send(e, None)
        with self.assertRaises(EngineDied):
            e.clear_cache(timeout=5)

    def test_a_cache_line_while_a_request_flows_leaves_its_lines_untouched(self):
        e = self.fake()

        class Out:
            def __iter__(self):
                yield "T 5\n"
                yield "CACHE conversations=1 ram_mib=2 disk_conversations=0 disk_mib=0\n"
                yield "DONE 1 1 1.0 1.0 stop\n"

        e.proc.stdout = Out()
        threading.Thread(target=e._pump, daemon=True).start()
        self.assertEqual([e.lines.get(timeout=5), e.lines.get(timeout=5)], ["T 5\n", "DONE 1 1 1.0 1.0 stop\n"])
        self.assertEqual(e.cache_q.get(timeout=5), "CACHE conversations=1 ram_mib=2 disk_conversations=0 disk_mib=0\n")

    def test_a_long_read_answers_after_ten_seconds_and_the_book_hears_of_the_end(self):
        """The engine answers after 40 s: the caller is told that it is queued, and the server's book of saved chats is empty
        once the line has come, though nobody waits for it any more."""
        e, clock = self.fake(), [1000.0]
        lines = queue.Queue()
        e.proc.stdout = iter(lines.get, "END")
        threading.Thread(target=e._pump, daemon=True).start()
        book = e.read_book = ReadBook(["--conversation-cache-mib", "2048"])
        chat, other = (PromptText(ByteTokenizer(), x * 9000) for x in "xy")
        for prompt, held in ((chat, 0), (other, 9000)):     # the second prompt takes the first one's slot
            book.start(0, prompt, 9000, held, cache=e.conversation)
            book.done(0)
        left = lambda: book.to_read(chat, 9000, [9000], [False], e.conversation)
        self.assertLess(left(), 1000)                       # it is in the cache

        def wait(block=True, timeout=0.0):
            clock[0] += timeout
            raise queue.Empty

        get, e.cache_q.get = e.cache_q.get, wait
        with mock.patch("time.monotonic", lambda: clock[0]):
            out = e.clear_cache()
        self.assertEqual(out, {"status": "queued", "message": "queued: runs when the current read or reply has ended"})
        self.assertLessEqual(clock[0] - 1000.0, 10.0)      # clients and proxies give up after 15 or 30 s
        self.assertLess(left(), 1000)
        lines.put("CACHE conversations=1 ram_mib=90 disk_conversations=0 disk_mib=0\n")
        self.assertTrue(get(timeout=5).startswith("CACHE "))
        self.assertEqual(left(), 9000)
        lines.put("END")

    def test_a_refusal_leaves_the_book_alone(self):
        e = self.fake()
        e.proc.stdout = iter(["CACHE ERR the cache is off\n"])
        e._pump()
        self.assertEqual(e.conversation, {})

    def test_queued_means_that_a_command_is_with_the_engine(self):
        """The time is up when this call's turn comes: the earlier caller's clear has run, so this one's own has to be sent."""
        # Case 1: the deadline elapses while acquiring cache_lock (another caller just finished)
        e, clock = self.fake(), [100.0]

        class SlowLock:
            def acquire(self, timeout=None):
                clock[0] += timeout
                return True

            def release(self):
                pass

        e.cache_lock = SlowLock()
        with mock.patch("time.monotonic", lambda: clock[0]):
            out = e.clear_cache(timeout=2.0)
        self.assertEqual((out["status"], self.writes, e._run.cache_owed), ("queued", ["CACHE CLEAR\n"], True))

        # Case 2: the deadline elapses while draining an earlier caller's late answer
        e, clock, late = self.fake(), [200.0], ["CACHE conversations=5\n"]
        e._run.cache_owed = True

        def late_get(timeout=0.0):
            clock[0] += timeout + 0.1
            if not late:
                raise queue.Empty
            return late.pop()

        e.cache_q.get = late_get
        with mock.patch("time.monotonic", lambda: clock[0]):
            out = e.clear_cache(timeout=2.0)
        self.assertEqual((out["status"], self.writes, e._run.cache_owed), ("queued", ["CACHE CLEAR\n"], True))

        # Case 3: the earlier caller's command still waits, so nothing more is sent
        e = self.fake()
        e._run.cache_owed = True
        self.assertEqual((e.clear_cache(timeout=0)["status"], self.writes, e._run.cache_owed), ("queued", [], True))


if __name__ == "__main__":
    unittest.main()
