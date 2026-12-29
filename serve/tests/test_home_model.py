"""home-model: with several models, the one the router comes back to. It takes requests naming no model or a name no
model answers to, and loads again when another model ends after its idle-unload; a request for another model that
arrives before that load starts goes first. Without the setting nothing changes."""
from __future__ import annotations

import io
import json
import time
import unittest
from unittest import mock

from serve import config_check, start_checks
from serve.config import build_parser, model_settings
from serve.router import Router
from serve.tests.test_config import conf
from serve.tests.test_router import ROUTES, Base


class Home(Base):
    HOME = "A"

    def make_router(self):
        return Router(list(self.svcs.values()), home=self.HOME)

    def setUp(self):
        self.out = io.StringIO()
        self.printing = mock.patch("builtins.print", lambda *a, **k: self.out.write(" ".join(map(str, a)) + "\n"))
        self.printing.start()
        super().setUp()

    def tearDown(self):
        self.printing.stop()
        super().tearDown()

    def ask(self, **fields):
        body = {**ROUTES["/v1/chat/completions"], **fields}
        return self.post("/v1/chat/completions", body)

    def loaded(self):
        return [s.model for s in self.router.loaded_models()]

    def idle_unload(self, name):
        self.svcs[name].last_request_at = time.time() - 100
        return self.router.unload(self.svcs[name], idle_for=50)

    def settle(self):
        with self.router.cv:
            self.assertTrue(self.router.cv.wait_for(lambda: not self.router.queue and self.router.swap is None
                                                    and self.router.running == 0, timeout=10))


class Routing(Home):
    def test_no_name_and_an_unknown_name_go_home_and_a_known_name_to_its_model(self):
        status, body = self.ask()
        self.assertEqual(status, 200)
        self.assertIn("answer of A", body)
        status, body = self.ask(model="gpt-4o")
        self.assertEqual(status, 200)
        self.assertIn("answer of A", body)
        status, body = self.ask(model="B")
        self.assertEqual(status, 200)
        self.assertIn("answer of B", body)
        self.assertEqual(json.loads(body)["model"], "B")
        status, body = self.ask(model="")
        self.assertEqual((status, json.loads(body)["model"]), (200, "A"))

    def test_the_file_name_names_the_home_model_too(self):
        self.router.home_name = "A.basalt"
        self.assertIs(self.router.home_service(), self.svcs["A"])
        status, body = self.ask()
        self.assertIn("answer of A", body)

    def unknown_lines(self):
        return [ln for ln in self.out.getvalue().splitlines() if "is no model's name" in ln]

    def test_an_unknown_name_served_by_the_home_model_is_logged_once(self):
        for name in ("gpt-4o", "gpt-4o", "muse-1.5"):
            self.assertIn("answer of A", self.ask(model=name)[1])
        self.assertEqual(self.unknown_lines(),
                         ["[server] model 'gpt-4o' is no model's name: served by home A",
                          "[server] model 'muse-1.5' is no model's name: served by home A"])

    def test_a_route_no_model_answers_logs_nothing(self):
        for path in ("/v1/embeddings", "/v1/nonsense", "/nonsense"):
            self.assertGreaterEqual(self.post(path, {"model": "text-embedding-3-small", "input": "x"})[0], 400)
        self.assertEqual(self.unknown_lines(), [])

    def test_a_known_or_missing_name_logs_nothing(self):
        for fields in ({"model": "A"}, {"model": "B"}, {"model": "b"}, {"model": "B.basalt"}, {}, {"model": ""},
                       {"model": "  "}, {"model": None}):
            self.assertEqual(self.ask(**fields)[0], 200)
        self.assertEqual(self.unknown_lines(), [])

    def test_a_name_in_another_case_goes_to_its_model_and_the_reply_names_the_model(self):
        for name in ("b", "b.BASALT"):
            status, body = self.ask(model=name)
            self.assertEqual((status, json.loads(body)["model"]), (200, "B"))
            self.assertIn("answer of B", body)

    def test_the_log_keeps_a_bounded_number_of_names_on_one_line_each(self):
        with mock.patch("serve.router_home.UNKNOWN_NAMES_MAX", 2):
            for name in ("x\ny", "z" * 500, "one too many"):
                self.router.note_unknown_name(name, self.svcs["A"])
        first, second = self.unknown_lines()
        self.assertIn("'x\\ny'", first)
        self.assertIn("'" + "z" * 120 + "...'", second)

    def test_the_other_routes_still_refuse_a_name_no_model_answers_to(self):
        self.assertEqual(self.post("/v1/unload", {"model": "gpt-4o"})[0], 404)


class WithoutHome(Home):
    HOME = ""

    def test_no_name_is_a_404_and_an_idle_unload_loads_nothing(self):
        self.assertEqual(self.ask()[0], 404)
        self.assertEqual(self.ask(model="gpt-4o")[0], 404)
        self.assertNotIn("is no model's name", self.out.getvalue())
        self.assertEqual(self.ask(model="b")[0], 200)     # case is not part of a name, home model or not
        self.assertIsNone(self.router.home_service())
        self.assertEqual(self.ask(model="B")[0], 200)
        self.settle()
        self.assertEqual(self.idle_unload("B"), "unloaded")
        time.sleep(0.2)
        self.assertEqual(self.loaded(), [])
        self.assertEqual(self.order(), [("start", "B"), ("end", "B")])
        self.engines["B"].fail = "no memory for it"
        self.assertEqual(self.ask(model="B")[0], 503)
        self.settle()
        time.sleep(0.2)
        self.assertEqual(self.order(), [("start", "B"), ("end", "B"), ("start", "B")])


class ComingHome(Home):
    def test_another_model_s_idle_unload_loads_the_home_model_again(self):
        self.assertEqual(self.ask(model="B")[0], 200)
        self.settle()
        self.assertEqual(self.idle_unload("B"), "unloaded")
        self.wait_until(lambda: self.loaded() == ["A"])
        self.assertEqual(self.order(), [("start", "B"), ("end", "B"), ("start", "A")])
        self.assertIn("[server] B unloaded idle: loading A (home-model)", self.out.getvalue())
        status, body = self.ask(model="A")                # served by the engine already up: no second start
        self.assertEqual(status, 200)
        self.assertEqual(self.order(), [("start", "B"), ("end", "B"), ("start", "A")])

    def test_the_home_model_s_own_idle_unload_does_not_reload_it(self):
        self.assertEqual(self.ask()[0], 200)
        self.settle()
        self.assertEqual(self.idle_unload("A"), "unloaded")
        time.sleep(0.2)
        self.assertEqual(self.loaded(), [])
        self.assertEqual(self.order(), [("start", "A"), ("end", "A")])

    def test_the_home_model_stays_away_when_its_own_idle_time_is_over_too(self):
        self.svcs["A"].idle_unload_s = 40                 # the pause of 100 s is longer: nobody is there to come home for
        self.assertEqual(self.ask(model="B")[0], 200)
        self.settle()
        self.assertEqual(self.idle_unload("B"), "unloaded")
        time.sleep(0.2)
        self.assertEqual(self.loaded(), [])
        self.assertEqual(self.order(), [("start", "B"), ("end", "B")])
        self.assertEqual(self.ask()[0], 200)              # the next request loads it as any other
        self.assertEqual(self.loaded(), ["A"])

    def test_the_home_model_that_came_back_leaves_after_its_idle_time_and_then_nothing_is_loaded(self):
        self.svcs["A"].idle_unload_s = 160                # longer than the pause of 100 s: back first, for the next question
        self.svcs["A"].last_request_at = time.time() - 5000
        self.assertEqual(self.ask(model="B")[0], 200)
        self.settle()
        self.assertEqual(self.idle_unload("B"), "unloaded")
        self.wait_until(lambda: self.loaded() == ["A"])
        self.settle()
        a = self.svcs["A"]
        self.assertEqual(self.router.unload(a, idle_for=160), "busy")   # its time counts from this load
        a.last_request_at -= 161
        self.assertEqual(self.router.unload(a, idle_for=160), "unloaded")
        time.sleep(0.2)
        self.assertEqual(self.loaded(), [])
        self.assertEqual(self.order(), [("start", "B"), ("end", "B"), ("start", "A"), ("end", "A")])

    def test_the_home_model_stays_away_after_a_night_of_sleep(self):
        """The laptop slept: B's idle unload, due after 50 s, came hours after the last request to any model."""
        self.svcs["A"].idle_unload_s = 1800
        self.svcs["A"].last_request_at = time.time() - 9 * 3600
        self.assertEqual(self.ask(model="B")[0], 200)
        self.settle()
        self.svcs["B"].last_request_at = time.time() - 8 * 3600
        self.assertEqual(self.router.unload(self.svcs["B"], idle_for=50), "unloaded")
        time.sleep(0.2)
        self.assertEqual(self.loaded(), [])
        self.assertEqual(self.order(), [("start", "B"), ("end", "B")])

    def test_a_request_to_another_model_in_between_brings_the_home_model_back(self):
        """The pause counts from the last request to any model, not from the last one to the model that left."""
        self.svcs["A"].idle_unload_s = 1800
        self.assertEqual(self.ask(model="B")[0], 200)
        self.settle()
        self.svcs["B"].last_request_at = time.time() - 8 * 3600
        self.svcs["A"].last_request_at = time.time() - 30
        self.assertEqual(self.router.unload(self.svcs["B"], idle_for=50), "unloaded")
        self.wait_until(lambda: self.loaded() == ["A"])

    def test_an_unload_asked_for_does_not_load_the_home_model(self):
        self.assertEqual(self.ask(model="B")[0], 200)
        self.settle()
        self.assertEqual(self.post("/v1/unload", {"model": "B"})[0], 200)
        time.sleep(0.2)
        self.assertEqual(self.loaded(), [])

    def test_a_model_that_does_not_load_brings_the_home_model_back(self):
        self.assertEqual(self.ask()[0], 200)
        self.engines["B"].fail = "no memory for it"
        status, body = self.ask(model="B")
        self.assertEqual(status, 503)
        self.assertIn("no memory for it", body)
        self.wait_until(lambda: self.loaded() == ["A"])
        self.assertEqual(self.order(), [("start", "A"), ("end", "A"), ("start", "B"), ("start", "A")])
        self.assertIn("[server] B did not load: loading A (home-model)", self.out.getvalue())

    def test_a_home_model_that_does_not_load_is_not_tried_again_by_itself(self):
        self.engines["A"].fail = self.engines["B"].fail = "no memory for it"
        self.assertEqual(self.ask(model="B")[0], 503)
        self.wait_until(lambda: self.order() == [("start", "B"), ("start", "A")])
        self.settle()
        time.sleep(0.2)
        self.assertEqual(self.order(), [("start", "B"), ("start", "A")])
        self.assertEqual(self.loaded(), [])

    def test_a_request_waiting_when_a_model_does_not_load_is_served_before_the_home_model(self):
        self.engines["B"].fail = "no memory for it"
        self.engines["B"].hold_start = True
        out = {}
        failing = self.chat_later("B", out)
        self.wait_until(lambda: ("start", "B") in self.events)
        waiting = self.chat_later("A", out)
        self.wait_until(lambda: self.queued() == ["B", "A"])
        self.engines["B"].gate.set()
        failing.join(10)
        waiting.join(10)
        self.assertEqual((out["B"][0], out["A"][0]), (503, 200))
        self.assertEqual(self.order(), [("start", "B"), ("start", "A")])
        self.assertNotIn("(home-model)", self.out.getvalue())

    def test_a_request_for_another_model_queued_before_the_home_load_starts_goes_first(self):
        with self.router.cv:                            # the worker waits for the lock: both turns are queued first
            self.router._come_home(self.svcs["B"])
            turn = self.router.join(self.svcs["B"])
        self.assertTrue(self.router.wait(turn, 10))
        self.router.leave(turn)
        self.assertEqual(self.order(), [("start", "B")])
        self.assertEqual(self.loaded(), ["B"])

    def test_nothing_is_queued_while_another_model_is_loaded_or_waited_for(self):
        self.assertEqual(self.ask(model="B")[0], 200)
        self.settle()
        self.router._come_home(self.svcs["B"])          # B is still loaded: the home load would end it
        with self.router.cv:
            self.assertEqual(list(self.router.queue), [])


class StartChecks(unittest.TestCase):
    def run_check(self, home, models):
        settings = [(build_parser().parse_args(["--model", m, *(["--alias", al] if al else []),
                                                *(["--home-model", home] if home else [])]),) for m, al in models]
        try:
            start_checks.check_home_model(settings)
        except ValueError as e:
            return str(e)
        return None

    def test_a_home_model_names_one_of_two_or_more_models(self):
        two = [("C:/m/Qwen4.basalt", "qwen4"), ("C:/m/Muse.basalt", "muse")]
        self.assertIsNone(self.run_check("", two))
        self.assertIsNone(self.run_check("qwen4", two))
        self.assertIsNone(self.run_check("Muse.basalt", two))
        self.assertIn("--home-model: 'qwen' is no model's alias or file name (Muse.basalt, Qwen4.basalt, muse, qwen4)",
                      self.run_check("qwen", two))
        self.assertIn("needs two or more models", self.run_check("qwen4", two[:1]))

    def test_the_config_s_server_section_takes_it_and_config_check_names_a_wrong_one(self):
        cfg = {"version": 2, "models": [{"model": "a.basalt", "alias": "qwen4"}, {"model": "b.basalt", "alias": "muse"}],
               "server": {"home-model": "qwen4"}}
        settings = model_settings(build_parser(), ["--config", conf(cfg)])
        self.assertEqual([s[0].home_model for s in settings], ["qwen4", "qwen4"])
        self.assertEqual(build_parser().parse_args([]).home_model, "")
        self.assertEqual(config_check.problems(conf(cfg)), [])
        cfg["server"]["home-model"] = "qwen"
        self.assertEqual(config_check.problems(conf(cfg)),
                         [{"path": "server.home-model",
                           "message": "'qwen' is no model's alias or file name (a.basalt, b.basalt, muse, qwen4)"}])


if __name__ == "__main__":
    unittest.main()
