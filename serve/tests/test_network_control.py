"""Who may do what with a server that has no API key: every route, with its side, and the setting `network-control`, which
opens the controls to other devices and nothing else."""
from __future__ import annotations

import ast
import http.client
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import ROOT, flag_table, handler
from serve.api import openapi
from serve.config import build_parser, model_settings
from serve.config_check import problems
from serve.config_edit import BY_HAND
from serve.handler_pages import CONFIG_ROUTES
from serve.security import CONTROL_ROUTES, OWN_PAGE_READS, PRIVATE_READS, exposed_text
from serve.tests.support import free_port
from serve.tests.test_private_reads import LAN_HOST, PHONE, Server

USE = "use"             # every device: the models, the live figures, the page and the docs
READ = "read"           # this computer or the key, in both positions of the setting: what others wrote
CONTROL = "control"     # this computer or the key; other devices too with `network-control`
SETTINGS = "settings"   # this computer or the key, from the server's own page, in both positions

# Every route the server answers: {(method, path): (side, why)}. A path that ends in "/" stands for all below it.
ROUTES = {
    ("GET", "/"): (USE, "the page, without data"),
    ("GET", "/api-monitor"): (USE, "the same page"),
    ("GET", "/web/"): (USE, "the page's files"),
    ("GET", "/fonts/"): (USE, "the page's files"),
    ("GET", "/docs"): (USE, "the API's own document"),
    ("GET", "/redoc"): (USE, "the API's own document"),
    ("GET", "/openapi.json"): (USE, "the API's own document"),
    ("GET", "/api/docs/search"): (USE, "the docs that every download holds"),
    ("GET", "/api/docs/read"): (USE, "the docs that every download holds"),
    ("GET", "/api/extra/version"): (USE, "a fixed text"),
    ("GET", "/health"): (USE, "figures, names no folder"),
    ("GET", "/api/health"): (USE, "the same"),
    ("GET", "/metrics"): (USE, "figures"),
    ("GET", "/slots"): (USE, "figures"),
    ("GET", "/props"): (USE, "figures; the model's folder only for this computer"),
    ("GET", "/v1/status"): (USE, "figures"),
    ("GET", "/api/state/stream"): (USE, "figures; has no text of a request"),
    ("GET", "/v1/models"): (USE, "the models a client can name"),
    ("GET", "/models"): (USE, "the same"),
    ("GET", "/v1/models/"): (USE, "one of them"),
    ("GET", "/models/"): (USE, "one of them"),
    ("POST", "/v1/chat/completions"): (USE, "the client's own request"),
    ("POST", "/v1/messages"): (USE, "the client's own request"),
    ("POST", "/v1/messages/count_tokens"): (USE, "the client's own request"),
    ("POST", "/v1/responses"): (USE, "the client's own request"),
    ("POST", "/v1/responses/"): (USE, "nothing is stored: always a 404"),
    ("POST", "/v1/completions"): (USE, "the client's own request"),
    ("POST", "/v1/completions/stream"): (USE, "the client's own request"),
    ("POST", "/tokenize"): (USE, "the client's own request"),
    ("POST", "/detokenize"): (USE, "the client's own request"),
    ("POST", "/apply-template"): (USE, "the client's own request"),
    ("POST", "/api/v1/generate"): (USE, "the client's own request"),
    ("POST", "/api/extra/generate/stream"): (USE, "the client's own request"),
    ("POST", "/api/extra/tokencount"): (USE, "the client's own request"),
    ("POST", "/v1/answer_now"): (USE, "ends the thinking of one request, which it has to name by its id or session"),
    ("GET", "/api/monitor"): (READ, "requests and answers in full"),
    ("GET", "/status"): (READ, "the last words of the running answer"),
    ("GET", "/api/logs"): (READ, "log lines, folders"),
    ("GET", "/api/logs/stream"): (READ, "log lines, folders"),
    ("GET", "/api/salty/config"): (READ, "the settings, the command line, folders"),
    ("POST", "/load"): (CONTROL, "takes GPU memory, may end another model"),
    ("POST", "/v1/load"): (CONTROL, "the same"),
    ("POST", "/models/load"): (CONTROL, "the same"),
    ("POST", "/unload"): (CONTROL, "ends the model for everybody"),
    ("POST", "/v1/unload"): (CONTROL, "the same"),
    ("POST", "/models/unload"): (CONTROL, "the same"),
    ("POST", "/sleep"): (CONTROL, "holds every request until /wake"),
    ("POST", "/wake"): (CONTROL, "ends a pause that somebody made on purpose"),
    ("POST", "/pause"): (CONTROL, "refuses every new request"),
    ("POST", "/v1/vram"): (CONTROL, "changes the GPU memory the model may use"),
    ("POST", "/v1/trace"): (CONTROL, "writes a file"),
    ("POST", "/v1/cache/clear"): (CONTROL, "deletes the saved chats"),
    ("POST", "/api/monitor/clear"): (CONTROL, "deletes the request list"),
    ("POST", "/api/pricing"): (CONTROL, "changes the prices everybody sees"),
    ("POST", "/api/totals-reset"): (CONTROL, "starts the totals again"),
    ("POST", "/api/config/read"): (SETTINGS, "the settings file"),
    ("POST", "/api/config/check"): (SETTINGS, "opens the files a setting names"),
    ("POST", "/api/config/merge"): (SETTINGS, "shows the settings file"),
    ("POST", "/api/config/save"): (SETTINGS, "writes the settings file"),
    ("POST", "/api/salty/propose"): (SETTINGS, "shows parts of the settings file"),
    ("POST", "/api/salty/save"): (SETTINGS, "writes the settings file"),
}
SOME = {"/web/": "/web/app.js", "/fonts/": "/fonts/geist-latin-wght.woff2", "/v1/models/": "/v1/models/Alpha", "/models/": "/models/Alpha",
        "/v1/responses/": "/v1/responses/r1/cancel", "/api/docs/search": "/api/docs/search?q=kv", "/api/docs/read": "/api/docs/read?path=api.md"}
BODIES = {"/api/pricing": {"cost_input_per_million": 5}, "/v1/vram": {"reserve_mib": None}}
# another device: by its address, by the name it calls the server, by a proxy's headers
DEVICES = ({"peer": PHONE, "Host": "127.0.0.1"}, {"peer": PHONE}, {"peer": "fd12:3456::7"}, {"Host": LAN_HOST}, {"X_Forwarded_For": "127.0.0.1"}, {"Via": "1.1 proxy"},
           {"Host": None})
OFF, ON = {"network_control": False}, {"network_control": True}


def side(which):
    return {path for (_, path), (s, _) in ROUTES.items() if s == which}


class TheList(unittest.TestCase):
    """The list above is the code's, so a new route has to get a side."""

    def test_every_path_the_handler_names_is_in_it(self):
        named = set()
        for file in sorted((ROOT / "serve").glob("handler*.py")):
            for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.fullmatch(r"/[\w./-]+", node.value):
                    named.add(node.value)
        listed = {path for _, path in ROUTES} - {"/"}
        no_routes = {"/v1/", *handler.V1_V1_ALIASES, *handler.NOT_IMPLEMENTED_FAMILIES,     # a prefix; other spellings; always a 501
                     "/api/config", "/api/config/"}                                         # what is below and no route is a 404
        self.assertEqual(named - no_routes - listed, set(), "a new route: give it a side in ROUTES, a control also in security.CONTROL_ROUTES")
        self.assertEqual(listed - named, set(), "no route any more")

    def test_the_sets_the_rule_reads(self):
        self.assertEqual(side(CONTROL), CONTROL_ROUTES)
        self.assertEqual(side(READ), PRIVATE_READS)
        self.assertLess(PRIVATE_READS, OWN_PAGE_READS)
        self.assertEqual(side(SETTINGS), set(CONFIG_ROUTES) | {"/api/salty/propose", "/api/salty/save"})
        self.assertEqual(side(CONTROL) | side(SETTINGS), set(handler.OWN_PAGE_ROUTES))      # what changes something, only from the own page
        self.assertLess(side(CONTROL) | side(SETTINGS) | side(READ), handler.WEB_PATHS)     # never on the API's port when the page has its own


    def test_the_api_s_document_names_the_refusal(self):
        paths = openapi.spec()["paths"]
        self.assertEqual({p for p in paths if "403" in paths[p].get("post", {}).get("responses", {})}, CONTROL_ROUTES & set(paths))


class Methods(Server):
    def test_no_route_answers_another_method(self):
        self.start()
        methods = {n for n in dir(self.httpd.RequestHandlerClass) if n.startswith("do_")}
        self.assertEqual(methods, {"do_GET", "do_POST", "do_OPTIONS"})
        self.assertEqual(self.call("OPTIONS", "/pause", peer=PHONE), (204, ""))             # a preflight: does nothing
        below = tuple(p for _, p in ROUTES if p.endswith("/") and p != "/")
        for path in sorted({p for _, p in ROUTES} - set(below)):
            for method in ("GET", "POST"):
                if (method, path) not in ROUTES and not (method == "GET" and path.startswith(below)):
                    with self.subTest(method=method, path=path):
                        self.assertIn(self.call(method, path, {"model": "Alpha"} if method == "POST" else None)[0], (404, 405))


class Rule(Server):
    """What each side answers, over the real listener."""

    def ask(self, method, path, **who):
        body = BODIES.get(path, {}) if method == "POST" else None
        return self.call(method, SOME.get(path, path), body, **who)

    def refused(self, code, text):
        self.assertEqual(code, 403, text)
        self.assertEqual(json.loads(text)["error"]["type"], "forbidden")
        return json.loads(text)["error"]["message"]

    def test_a_control_s_refusal_has_a_mark_of_its_own(self):
        """`error.code`: the page explains the setting for this refusal alone. The other 403s say what else is wrong, and their own
        words have to be shown: a page of another site or behind a proxy that changes the Host, a name that is not allowed, a read.
        The settings' refusal has a mark too (`edit-refused`), for the sentence the page has for it."""
        evil = {"Origin": "http://evil.example"}
        for position in (OFF, ON):
            self.start(**position)
            for method, path, who in (("POST", "/pause", evil), ("POST", "/v1/unload", evil), ("POST", "/api/monitor/clear", evil), ("GET", "/api/monitor", {"peer": PHONE}),
                                      ("POST", "/pause", {"Host": "rebind.example"})):
                code, text = self.ask(method, path, **who)
                with self.subTest(path=path, who=who, text=text, **position):
                    self.assertEqual(code, 403)
                    self.assertNotIn("code", json.loads(text)["error"])
            code, text = self.ask("POST", "/api/config/read", peer=PHONE, Origin=f"http://{LAN_HOST}")
            self.assertEqual((code, json.loads(text)["error"]["code"]), (403, "edit-refused"), position)
        self.start(**OFF)
        for path in self.controls():
            self.assertEqual(json.loads(self.ask("POST", path, peer=PHONE)[1])["error"]["code"], "network-control")

    def controls(self):
        """/pause and /wake last: the ones before need a server that takes requests."""
        return sorted(CONTROL_ROUTES - {"/pause", "/wake"}) + ["/pause", "/wake"]

    def test_the_setting_is_off_unless_it_is_set(self):
        self.start()
        self.assertIs(self.shared.network_control, False)
        self.refused(*self.ask("POST", "/pause", peer=PHONE))

    def test_what_every_device_uses_in_both_positions(self):
        for position in (OFF, ON):
            self.start(**position)
            for (method, path), (which, _) in ROUTES.items():
                if which == USE:
                    for who in DEVICES:
                        with self.subTest(method=method, path=path, who=who, **position):
                            self.assertNotIn(self.ask(method, path, **who)[0], (401, 403))

    def test_what_nobody_else_reads_in_both_positions(self):
        for position in (OFF, ON):
            self.start(**position)
            for path in sorted(side(READ)):
                for who in DEVICES:
                    with self.subTest(path=path, who=who, **position):
                        self.assertNotIn("network-control", self.refused(*self.ask("GET", path, **who)))
                self.assertEqual(self.ask("GET", path)[0], 200)

    def test_the_settings_in_both_positions(self):
        for position in (OFF, ON):
            self.start(**position)
            before = self.config.read_bytes()
            for path in sorted(side(SETTINGS)):
                for who in DEVICES:
                    host = who.get("Host", LAN_HOST if "peer" in who else f"127.0.0.1:{self.port}")
                    with self.subTest(path=path, who=who, **position):
                        code, text = self.ask("POST", path, **who, **({"Origin": f"http://{host}"} if host else {}))
                        self.assertEqual(code, 403, text)
                with self.subTest(path=path, who="this computer", **position):
                    self.assertNotIn(self.ask("POST", path, Origin=f"http://127.0.0.1:{self.port}")[0], (401, 403, 404))
            self.assertEqual(self.config.read_bytes(), before)

    def test_a_control_from_another_device_while_it_is_off(self):
        for web_port in (None, 0):
            self.start(web_port=web_port, **OFF)
            self.svc.totals_path = self.config.parent / "totals.json"
            self.svc.totals_path.write_text("{}")
            if web_port is None:
                self.assertEqual(self.chat(messages=[{"role": "user", "content": "my question"}])[0], 200)
            state = lambda: (self.svc.loaded(), self.svc.totals_path.read_text(), self.svc.cost_input_per_million, self.svc.requests_done,
                             len(json.loads(self.call("GET", "/api/monitor")[1])["requests"]), json.loads(self.call("GET", "/health")[1])["status"])
            before = state()
            for path in self.controls():
                for who in DEVICES:
                    with self.subTest(path=path, who=who, web_port=web_port):
                        message = self.refused(*self.ask("POST", path, **who))
                        for word in ('"network-control": true', "localhost", "127.0.0.1", "--api-key"):     # the two ways, and where it works
                            self.assertIn(word, message)
                for spelled in (path + "/", path + "?x=1", "/" + path):              # as the handler takes them
                    self.refused(*self.call("POST", spelled, {}, PHONE))
            self.assertEqual(state(), before)
            if web_port is None:
                self.assertEqual(self.chat()[0], 200)                       # not paused, not asleep, not unloaded

    def test_a_refusal_reaches_nothing_behind_it(self):
        """No control's own code runs, whatever the body: the access is checked before it is read."""
        self.start(**OFF)
        names = ("load", "unload", "pause", "sleep_control", "sleep_model", "vram", "trace", "clear_cache", "await_model", "wait")
        with mock.patch.multiple(self.router, **{n: mock.DEFAULT for n in names}) as called, mock.patch("serve.handler.clear_monitor") as clear:
            for path in self.controls():
                for body in ({}, {"model": "Alpha"}, {"unload": True}, "no object"):
                    self.assertEqual(self.call("POST", path, body, PHONE)[0], 403)
            for name, call in (*called.items(), ("clear_monitor", clear)):
                call.assert_not_called()

    def test_a_control_from_another_device_while_it_is_on(self):
        for web_port in (None, 0):
            self.start(web_port=web_port, **ON)
            for who in DEVICES:
                for path in self.controls():
                    with self.subTest(path=path, who=who, web_port=web_port):
                        code, text = self.ask("POST", path, **who)
                        self.assertNotIn(code, (401, 403, 404), text)
        self.start(**ON)
        self.assertEqual(self.ask("POST", "/pause", peer=PHONE), (200, '{"status": "paused"}'))
        self.assertEqual(self.chat()[0], 503)
        self.assertEqual(self.ask("POST", "/wake", peer=PHONE)[0], 200)
        self.assertEqual(self.chat()[0], 200)

    def test_this_computer_controls_in_both_positions(self):
        for position in (OFF, ON):
            for web_port in (None, 0):
                self.start(web_port=web_port, **position)
                for who in ({}, {"Host": "localhost"}, {"Host": "[::1]:8080"}, {"Origin": f"http://127.0.0.1:{self.port}"}):
                    for path in self.controls():
                        with self.subTest(path=path, who=who, web_port=web_port, **position):
                            code, text = self.ask("POST", path, **who)
                            self.assertNotIn(code, (401, 403, 404), text)

    def test_with_a_key_it_changes_nothing(self):
        for position in (OFF, ON):
            self.start(api_key="k", **position)
            for who in ({}, *DEVICES):
                for path in self.controls():
                    with self.subTest(path=path, who=who, **position):
                        for given in ({}, {"Authorization": "Bearer wrong"}):
                            code, text = self.ask("POST", path, **who, **given)
                            self.assertEqual((code, json.loads(text)["error"]["type"]), (401, "authentication_error"))
                        code, text = self.ask("POST", path, **who, Authorization="Bearer k")
                        self.assertNotIn(code, (401, 403, 404), text)

    def test_a_page_of_another_site_never_controls(self):
        """Its Origin, or a body that needs no preflight: refused on this computer and from elsewhere, in both positions."""
        for position in (OFF, ON):
            self.start(**position)
            for path in self.controls():
                for who in ({}, {"peer": PHONE}):
                    with self.subTest(path=path, who=who, **position):
                        self.assertEqual(self.ask("POST", path, **who, Origin="http://evil.example")[0], 403)
                        self.assertIn(self.ask("POST", path, **who, Content_Type="text/plain")[0], (403, 415))
            self.assertEqual(self.chat()[0], 200)

    def test_the_api_s_own_port_has_no_controls(self):
        self.start(web_port=0, **ON)
        self.port = self.httpd.server_address[1]
        for path in self.controls():
            self.assertEqual(self.ask("POST", path)[0], 404)

    def test_the_page_hears_whether_it_may_control(self):
        """The live state says so, and only to who may not: the page then offers no button that can only be refused."""
        for shared, who, says in ((OFF, {"peer": PHONE}, False), (OFF, {"Host": LAN_HOST}, False), (OFF, {}, None), (ON, {"peer": PHONE}, None), (ON, {}, None),
                                  ({**OFF, "api_key": "k"}, {"peer": PHONE, "Authorization": "Bearer k"}, None)):
            with self.subTest(shared=shared, who=who):
                self.start(**shared)
                r = self.open("GET", "/api/state/stream", **who)[1]
                frame = next(json.loads(line[6:]) for line in iter(r.readline, b"") if line.startswith(b"data: "))
                self.assertIs(frame.get("controls"), says)


class Setting(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "basalt_config.json"

    def write(self, server=None, engine=None, entry=None):
        self.path.write_text(json.dumps({"version": 2, "server": server or {}, "engine": engine or {}, "models": [{"model": "a.basalt", **(entry or {})}]}))

    def value(self, *argv):
        return model_settings(build_parser(), ["--config", str(self.path), *argv])[0][0].network_control

    def test_the_file_and_the_command_line(self):
        self.write()
        self.assertIs(self.value(), False)
        self.assertIs(self.value("--network-control"), True)
        for key in ("network-control", "network_control", "--network-control", "Network-Control"):
            for value in (True, False):
                self.write({key: value})
                self.assertIs(self.value(), value)
                self.assertIs(self.value("--network-control"), True)
                self.assertIs(self.value("--no-network-control"), False)

    def test_a_wrong_value_or_place_stops_the_start(self):
        for value in ("true", "on", 1, 0, None, [True]):
            self.write({"network-control": value})
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "network-control: true or false"):
                self.value()
            self.assertIn("server.network-control", [p["path"] for p in problems(str(self.path))])
        for place in ("engine", "entry"):
            self.write(**{place: {"network-control": True}})
            with self.subTest(place=place), self.assertRaisesRegex(ValueError, 'a server option, set it under "server"'):
                self.value()

    def test_the_settings_screen_may_change_it(self):
        entry = flag_table.load()["server"]["network-control"]
        self.assertIs(flag_table.facts(entry)["by_hand"], False)                    # on purpose, not by its name alone
        self.assertNotIn("network-control", BY_HAND)
        self.assertLessEqual({"host", "web-host", "api-key", "api-key-file", "allowed-host", "cors-origin"}, BY_HAND)

    def test_every_preset_shows_it(self):
        files = [*sorted(ROOT.glob("basalt_config*.json")), ROOT / "installer" / "basalt_config.shipped.json"]
        self.assertGreaterEqual(len(files), 10)
        for path in files:
            with self.subTest(path=path.name):
                server = json.loads(path.read_text(encoding="utf-8"))["server"]
                self.assertIs(server["network-control"], False)
                self.assertEqual(list(server).index("network-control"), list(server).index("port") + 1)


class Screen(Server):
    """The console's config editor and Salty's card change it."""

    def post(self, path, body, **who):
        host = LAN_HOST if "peer" in who else f"127.0.0.1:{self.port}"
        code, text = self.call("POST", path, body, Origin=f"http://{host}", **who)
        return code, json.loads(text)

    def saved(self):
        return json.loads(self.config.read_text())["server"]["network-control"]

    def test_the_editor_and_the_card(self):
        self.start(**OFF)
        self.shared.config_editor.cli = ["--mock-engine", "--config", str(self.config)]
        self.config.write_text('{\n  "version": 2,\n  "models": [{ "model": "a.basalt" }],\n  "server": { "port": 8080, "network-control": false }\n}\n')
        with mock.patch("serve.config_text.model_file_problems", return_value=[]), mock.patch("serve.config_edit.model_file_problems", return_value=[]):
            mine = self.post("/api/config/read", {})[1]
            body = {"text": mine["text"].replace('"network-control": false', '"network-control": true'), "revision": mine["revision"]}
            self.assertEqual(self.post("/api/config/check", body)[1]["problems"], [])
            for path in ("read", "check", "save"):
                self.assertEqual(self.post("/api/config/" + path, body, peer=PHONE)[0], 403)
            self.assertIs(self.saved(), False)
            code, done = self.post("/api/config/save", body)
            self.assertEqual((code, self.saved()), (200, True), done)
            self.assertIs(self.shared.network_control, False)                       # at the next start, like every setting
            self.assertEqual(self.call("POST", "/pause", {}, PHONE)[0], 403)
            change = {"target": "server", "changes": {"network-control": False}}
            code, proposal = self.post("/api/salty/propose", change)
            self.assertEqual(code, 200, proposal)
            code, done = self.post("/api/salty/save", {**change, "revision": proposal["revision"]})
            self.assertEqual((code, self.saved()), (200, False), done)


class RealStart(unittest.TestCase):
    """`python -m serve.server`, from the setting to the answer. 127.0.0.2 is this computer and no name the start calls local, so
    it prints there what it prints on a network; nothing listens on one."""

    def run_server(self, *argv, server=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        port = free_port()
        path = Path(tmp.name) / "basalt_config.json"
        path.write_text(json.dumps({"version": 2, "server": {"mock-engine": True, "port": port, **(server or {})}, "models": [{"model": "a.basalt"}]}))
        proc = subprocess.Popen([sys.executable, "-m", "serve.server", "--config", str(path), *argv], cwd=ROOT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8")
        self.addCleanup(proc.stdout.close)
        self.addCleanup(proc.wait, 20)
        self.addCleanup(proc.kill)
        lines = []
        for line in proc.stdout:
            lines.append(line.rstrip())
            if "weights  loaded" in line:
                break
        return port, "\n".join(lines)

    def pause(self, port, host, **headers):
        c = http.client.HTTPConnection(host, port, timeout=20)
        c.request("POST", "/pause", "{}", {"Content-Type": "application/json", **headers})
        code = c.getresponse().status
        c.close()
        return code

    def test_the_setting_reaches_the_server(self):
        for server, argv, code in (({}, [], 403), ({"network-control": False}, [], 403), ({"network-control": True}, [], 200),
                                   ({}, ["--network-control"], 200), ({"network-control": True}, ["--no-network-control"], 403),
                                   ({"network-control": True}, ["--api-key", "k"], 401)):
            with self.subTest(server=server, argv=argv):
                port, out = self.run_server(*argv, server=server)
                self.assertEqual(self.pause(port, "127.0.0.1", Host=f"192.168.1.5:{port}"), code, out)
                self.assertNotIn("no api key, open to the network", out)                # it listens on this computer only

    def test_the_start_says_what_other_devices_can_do(self):
        for value, says, not_says in ((False, "not control the server", "--no-network-control"), (True, "also control the server", "not control the server")):
            port, out = self.run_server("--host", "127.0.0.2", server={"network-control": value})
            line, = [x for x in out.splitlines() if "no api key" in x]
            with self.subTest(value=value, line=line):
                self.assertIn("no api key, open to the network (--api-key KEY)", line)
                self.assertIn(says, line)
                self.assertNotIn(not_says, line)
                self.assertIn("network-control", line)
        self.assertNotIn("no api key", self.run_server("--host", "127.0.0.2", "--api-key", "k")[1])

    def test_the_start_says_nothing_of_controls_that_no_device_reaches(self):
        """--web-port: the controls are on the page's port, which stays on this computer unless --web-host says otherwise."""
        for value in (False, True):
            out = self.run_server("--host", "127.0.0.2", "--web-port", str(free_port()), server={"network-control": value})[1]
            line, = [x for x in out.splitlines() if "no api key" in x]
            with self.subTest(value=value, line=line):
                self.assertTrue(line.endswith("use the models and see the figures, not control the server"), line)


class StartWarning(unittest.TestCase):
    """The start's line by what listens where. Pure text: nothing here listens."""

    def test_only_what_the_open_ports_answer(self):
        for host, web_host, control, says, not_says in (
                ("0.0.0.0", None, False, ("use the models", "not control the server", "--network-control lets them"), ()),
                ("0.0.0.0", None, True, ("use the models", "also control the server"), ()),
                ("0.0.0.0", "0.0.0.0", True, ("use the models", "also control the server"), ()),
                ("0.0.0.0", "127.0.0.1", True, ("use the models", "not control the server"), ("network-control",)),
                ("0.0.0.0", "127.0.0.1", False, ("use the models", "not control the server"), ("network-control",)),
                ("127.0.0.1", "0.0.0.0", True, ("see the figures", "also control the server"), ("use the models",)),
                ("127.0.0.1", "0.0.0.0", False, ("see the figures", "--network-control lets them"), ("use the models",))):
            line = exposed_text(control, host, web_host)
            with self.subTest(host=host, web_host=web_host, control=control, line=line):
                self.assertTrue(line.startswith("no api key, open to the network (--api-key KEY)"))
                self.assertNotIn("\n", line)
                for word in says:
                    self.assertIn(word, line)
                for word in not_says:
                    self.assertNotIn(word, line)

    def test_a_network_address_as_host_shuts_this_computer_out_too(self):
        """Nothing answers at localhost then, and this computer's own page comes from the network address."""
        for host, web_host, option in (("192.168.1.5", None, "--host"), ("0.0.0.0", "192.168.1.5", "--web-host"), ("laptop", None, "--host"), ("fd12::7", None, "--host")):
            line = exposed_text(False, host, web_host)
            with self.subTest(line=line):
                self.assertIn("this computer cannot either", line)
                self.assertIn(f"{option} 0.0.0.0", line)
                self.assertIn("--network-control", line)
            self.assertNotIn("this computer", exposed_text(True, host, web_host))
        for host in ("0.0.0.0", "::", "", "127.0.0.2"):
            self.assertNotIn("this computer", exposed_text(False, host))


if __name__ == "__main__":
    unittest.main()
