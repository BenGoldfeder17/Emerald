"""Without an API key only this computer reads what others wrote: the log, the last requests, the settings view. Other
devices keep the chat, the figures and the controls; their live streams have places of their own; a page of another site
opens none of the page's data; and no error names a folder."""
from __future__ import annotations

import http.client
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import handler
from serve.config import settings_view
from serve.config_edit import ConfigEditor
from serve.config_text import ConfigText
from serve.engine.errors import EngineDied, EngineStartError, EngineStuck, GpuBusy
from serve.frontend import Event, ToolCall
from serve.handler_pages import CONFIG_ROUTES
from serve.router import Router
from serve.security import CONTROL_ROUTES, PRIVATE_PATHS, PRIVATE_READS
from serve.startup import FAILED, READY, Registry, Shared
from serve.tests.test_startup import MSGS, service
from serve.util.logbuf import LogBuffer
from serve.util.ui_state import MAX_STREAMS

LAN_HOST = "192.168.1.5:8080"               # this server as its network calls it
PHONE = "192.168.1.77"
READS = ("/api/monitor", "/api/monitor?id=x", "/status", "/status/", "/api/logs", "/api/logs?after=0", "/api/logs/stream", "/api/salty/config")
STREAMS = ("/api/logs/stream", "/api/state/stream")
FOLDER = "C:\\Users\\someone\\My Models"


class Server(unittest.TestCase):
    """One loaded model behind a real listener. The socket peer is this computer unless `peer` names a device."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = Path(tmp.name) / "basalt_config.json"
        self.config.write_text(json.dumps({"version": 2, "models": [{"model": "a.basalt", "alias": "Alpha"}]}))
        out = mock.patch("builtins.print")
        out.start()
        self.addCleanup(out.stop)
        peer = mock.patch("serve.security.peer_of", side_effect=self.peer_of)
        peer.start()
        self.addCleanup(peer.stop)
        self.peers: dict[int, str] = {}                 # the local port of a connection -> the device it stands for

    def peer_of(self, address):
        return self.peers.get(address[1], str(address[0]))

    def start(self, registry=None, web_port=None, **shared):
        self.shared = Shared(LogBuffer())
        self.shared.settings_view = settings_view(str(self.config), ["--config", str(self.config)])
        self.shared.config_editor = ConfigEditor(str(self.config), [])
        self.shared.config_text = ConfigText(self.shared.config_editor)
        for k, v in shared.items():
            setattr(self.shared, k, v)
        self.registry = registry or Registry([("Alpha", "a.basalt")])
        self.router = Router([], shared=self.shared, registry=self.registry)
        self.svc = service("Alpha")
        self.router.add_service(self.svc, 0)
        if registry is None:
            self.registry.finish()
        self.httpd = handler.serve(self.router, port=0, web_port=web_port)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.port = (self.httpd.web if web_port is not None else self.httpd).server_address[1]
        self.shared.logs.add("srv", "a log line")

    def open(self, method, path, body=None, peer=None, **headers):
        """The connection and its response, the headers read."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        self.addCleanup(c.close)
        c.connect()
        if peer:
            self.peers[c.sock.getsockname()[1]] = peer
        send = {"Host": LAN_HOST if peer else f"127.0.0.1:{self.port}", **{k.replace("_", "-"): v for k, v in headers.items()}}
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            send = {"Content-Type": "application/json", **send}
        c.request(method, path, data, {k: v for k, v in send.items() if v is not None})
        return c, c.getresponse()

    def call(self, method, path, body=None, peer=None, **headers):
        """(status, text). Of a stream: its first event."""
        c, r = self.open(method, path, body, peer, **headers)
        try:
            if "event-stream" in (r.getheader("Content-Type") or "") and method == "GET":
                return r.status, (r.readline() + r.readline()).decode()
            return r.status, r.read().decode()
        finally:
            c.close()

    def chat(self, model="Alpha", peer=PHONE, **body):
        return self.call("POST", "/v1/chat/completions", {"model": model, "messages": MSGS, **body}, peer)


class OtherDevices(Server):
    def test_the_list_names_the_reading_routes_and_the_controls_stay_open(self):
        """The controls are named too, so that one line closes them; as long as that is not decided they are open."""
        self.assertEqual(PRIVATE_READS, {p.split("?")[0].rstrip("/") for p in READS})
        self.assertEqual(PRIVATE_PATHS, PRIVATE_READS)
        own = set(CONFIG_ROUTES) | {"/api/salty/propose", "/api/salty/save"}         # their own rule: may_save
        self.assertEqual(CONTROL_ROUTES, set(handler.OWN_PAGE_ROUTES) - own)
        self.assertLess(PRIVATE_READS | CONTROL_ROUTES, handler.WEB_PATHS)

    def test_reading_from_another_device_without_a_key(self):
        self.start()
        self.assertEqual(self.chat(messages=[{"role": "user", "content": "my private question"}])[0], 200)
        for path in READS:
            for peer in (PHONE, "10.0.0.7", "fd12:3456::7", "8.8.8.8"):
                with self.subTest(path=path, peer=peer):
                    code, text = self.call("GET", path, peer=peer)
                    self.assertEqual(code, 403, text)
                    error = json.loads(text)["error"]
                    self.assertEqual(error["type"], "forbidden")
                    for word in ("localhost", "127.0.0.1", "--api-key"):
                        self.assertIn(word, error["message"])
                    self.assertNotIn("a log line", text)

    def test_what_looks_like_another_device(self):
        """This computer under its network name, through a proxy that says so, and a request without a Host."""
        self.start()
        for headers in ({"Host": LAN_HOST}, {"X_Forwarded_For": "8.8.8.8"}, {"Via": "1.1 proxy"}):
            for path in READS:
                with self.subTest(path=path, **headers):
                    self.assertEqual(self.call("GET", path, **headers)[0], 403)

    def test_this_computer_reads_as_before(self):
        self.start()
        self.assertEqual(self.chat()[0], 200)
        for headers in ({}, {"Host": "localhost"}, {"Host": "[::1]:8080"}, {"Sec_Fetch_Site": "same-origin"}, {"Sec_Fetch_Site": "none"}):
            for path in READS:
                with self.subTest(path=path, **headers):
                    self.assertEqual(self.call("GET", path, **headers)[0], 404 if "id=x" in path else 200)
        self.assertIn("a log line", self.call("GET", "/api/logs")[1])

    def test_with_the_key_everybody_reads(self):
        self.start(api_key="k")
        for path in READS:
            for headers in ({}, {"Sec_Fetch_Site": "cross-site"}):
                with self.subTest(path=path, **headers):
                    self.assertEqual(self.call("GET", path, peer=PHONE, **headers)[0], 401)
                    self.assertEqual(self.call("GET", path, peer=PHONE, Authorization="Bearer k", **headers)[0], 404 if "id=x" in path else 200)

    def test_on_a_web_port_of_its_own(self):
        self.start(web_port=0)
        self.assertEqual(self.call("GET", "/api/logs", peer=PHONE)[0], 403)
        self.assertEqual(self.call("GET", "/api/logs")[0], 200)

    def test_what_other_devices_keep(self):
        """The chat, the page, the figures and the model list; none of them shows a text of a request or a folder."""
        self.start()
        self.svc.engine.model_path = FOLDER + "\\a.basalt"
        code, text = self.chat(messages=[{"role": "user", "content": "my private question"}])
        self.assertEqual(code, 200)
        self.assertIn("answer", text)
        for path in ("/", "/api-monitor", "/health", "/v1/status", "/v1/models", "/metrics", "/metrics?format=prometheus", "/slots",
                     "/props", "/api/state/stream", "/api/docs/search?q=kv", "/openapi.json"):
            with self.subTest(path=path):
                code, text = self.call("GET", path, peer=PHONE)
                self.assertEqual(code, 200)
                for secret in ("my private question", "a log line", "someone"):
                    self.assertNotIn(secret, text)

    def test_the_name_of_a_call_being_written_stays_here(self):
        """It is text of the reply, whatever the model writes there; only /status, closed to other devices, shows it."""
        self.start()
        self.svc.status.update(busy=True, started=time.time())
        self.svc._note(5, [Event("tool_start", call=ToolCall(name="ask_doctor_miller", arguments={}))])
        for peer in (PHONE, None):
            for path in ("/metrics", "/metrics?format=prometheus", "/api/state/stream", "/slots", "/health", "/v1/status", "/props"):
                with self.subTest(path=path, peer=peer):
                    code, text = self.call("GET", path, peer=peer)
                    self.assertEqual(code, 200)
                    self.assertNotIn("miller", text)
        self.assertEqual(json.loads(self.call("GET", "/metrics", peer=PHONE)[1])["live"]["phase"], "writing a tool call")
        self.assertIn("ask_doctor_miller", self.call("GET", "/status")[1])
        self.assertEqual(self.call("GET", "/status", peer=PHONE)[0], 403)

    def test_the_controls_answer_other_devices_as_before(self):
        self.start()
        bodies = {"/api/pricing": {"cost_input_per_million": 5}, "/v1/vram": {"reserve_mib": None}}
        for path in sorted(CONTROL_ROUTES - {"/pause", "/wake"}) + ["/pause", "/wake"]:
            with self.subTest(path=path):
                code, text = self.call("POST", path, bodies.get(path, {}), PHONE)
                self.assertNotIn(code, (401, 403, 404), text)
        self.assertEqual(self.call("POST", "/pause", {}, PHONE), (200, '{"status": "paused"}'))
        self.assertEqual(self.chat()[0], 503)
        self.assertEqual(self.call("POST", "/wake", {}, PHONE)[0], 200)
        self.assertEqual(self.chat()[0], 200)

    def test_a_folder_stays_out_of_an_answer_to_another_device(self):
        self.start()
        self.svc.engine.model_path = FOLDER + "\\a.basalt"
        self.assertNotIn("model_path", json.loads(self.call("GET", "/props", peer=PHONE)[1]))
        self.assertEqual(json.loads(self.call("GET", "/props")[1])["model_path"], FOLDER + "\\a.basalt")
        self.svc.totals_path = self.config.parent / "totals.json"
        for peer, shown in ((PHONE, "totals.prev.json"), (None, str(self.config.parent / "totals.prev.json"))):
            self.svc.totals_path.write_text("{}")
            self.assertEqual(json.loads(self.call("POST", "/api/totals-reset", {}, peer)[1])["previous"], shown)
            with mock.patch.object(self.router, "trace", return_value={"path": FOLDER + "\\trace.json"}):
                self.assertEqual(json.loads(self.call("POST", "/v1/trace", {}, peer)[1])["path"],
                                 "trace.json" if peer else FOLDER + "\\trace.json")


class Places(Server):
    def test_other_devices_do_not_take_this_computer_s_places(self):
        self.start()
        held = [self.open("GET", "/api/state/stream", peer=PHONE)[1] for _ in range(MAX_STREAMS)]
        self.assertEqual([r.status for r in held], [200] * MAX_STREAMS)
        self.assertEqual(self.call("GET", "/api/state/stream", peer=PHONE)[0], 503)
        self.assertEqual(self.call("GET", "/api/state/stream")[0], 200)
        own = [self.open("GET", "/api/state/stream")[1] for _ in range(MAX_STREAMS)]
        self.assertTrue(all(r.status == 200 for r in own[:MAX_STREAMS - 1]))      # the one above may still be closing

    def test_a_page_of_another_site_takes_none(self):
        """A browser opens any address for any page; the page cannot read the answer, but a stream would hold a place."""
        self.start()
        for path in STREAMS + ("/api/monitor", "/api/logs", "/status", "/api/salty/config", "/api/docs/search?q=kv", "/api/docs/read?path=api.md"):
            for site in ("cross-site", "same-site", "Cross-Site"):
                with self.subTest(path=path, site=site):
                    code, text = self.call("GET", path, Sec_Fetch_Site=site)
                    self.assertEqual(code, 403, text)
                    self.assertIn("another site", json.loads(text)["error"]["message"])
        for path in STREAMS:
            held = [self.open("GET", path, Sec_Fetch_Site="cross-site")[1].status for _ in range(MAX_STREAMS)]
            self.assertEqual(held, [403] * MAX_STREAMS)
            self.assertEqual(self.call("GET", path, Sec_Fetch_Site="same-origin")[0], 200)
        self.assertEqual(self.call("GET", "/api/state/stream", peer=PHONE, Sec_Fetch_Site="cross-site")[0], 403)

    def test_a_link_to_the_console_works(self):
        self.start()
        for path in ("/", "/api-monitor", "/web/app.js", "/health"):
            self.assertEqual(self.call("GET", path, Sec_Fetch_Site="cross-site")[0], 200)


class Errors(Server):
    WHY = f"{FOLDER}\\gone.basalt: [Errno 2] No such file or directory: {FOLDER + chr(92) + 'gone.basalt'!r}"
    ROUTES = ("/health", "/v1/status", "/v1/models", "/metrics", "/api/state/stream")

    def test_a_model_that_failed_its_checks(self):
        self.assertIn("C:\\\\Users", self.WHY)              # Python repeats the path with doubled backslashes
        registry = Registry([("Alpha", "a.basalt"), ("Gone", "gone.basalt")])
        registry.failed(1, self.WHY)
        for key in ("", "k"):
            self.start(registry, api_key=key)
            who = {"Authorization": "Bearer k"} if key else {}
            for path in self.ROUTES:
                with self.subTest(path=path, key=key):
                    code, text = self.call("GET", path, **who)
                    self.assertEqual(code, 200)
                    self.assertNotIn("someone", text)
                    if path in ("/v1/status", "/v1/models", "/api/state/stream"):
                        self.assertIn("gone.basalt: [Errno 2] No such file or directory: 'gone.basalt'", text)
            code, text = self.call("POST", "/v1/chat/completions", {"model": "Gone", "messages": MSGS}, **who)
            self.assertEqual(code, 503)
            self.assertNotIn("someone", text)
            self.assertIn("Gone did not start: gone.basalt: ", text)
        self.assertEqual((registry.slots[0].state, registry.slots[1].state), (READY, FAILED))
        self.assertEqual(registry.slots[1].why, self.WHY)       # what the log's last line names

    def test_health_during_the_start(self):
        registry = Registry([("Alpha", "a.basalt"), ("Gone", "gone.basalt")])
        registry.failed(1, self.WHY)
        self.start(registry, api_key="k")
        self.router.services.clear()
        code, text = self.call("GET", "/health", peer=PHONE)            # it asks for no key
        self.assertEqual(code, 503)
        self.assertIn("gone.basalt", text)
        self.assertNotIn("someone", text)

    def test_a_load_that_failed(self):
        """In every API's error, streamed and not, on /load, and in the model list afterwards; the log keeps the folder."""
        why = f"cannot open {FOLDER}\\a.basalt"
        for failure in (EngineStartError(why, "engine.log"), EngineDied(why), EngineStuck(why), GpuBusy(why)):
            self.start()
            asks = [("/v1/chat/completions", {"messages": MSGS}), ("/v1/messages", {"messages": MSGS, "max_tokens": 9}),
                    ("/v1/responses", {"input": "hi"}), ("/v1/completions", {"prompt": "hi"}), ("/v1/load", {}), ("/load", {})]
            with mock.patch.object(self.router, "wait", side_effect=failure), mock.patch.object(self.svc, "ensure_loaded", side_effect=failure):
                for path, body in asks:
                    for stream in ((False, True) if path.startswith("/v1/") and body else (False,)):
                        with self.subTest(path=path, stream=stream, failure=type(failure).__name__):
                            code, text = self.call("POST", path, {**({"model": "Alpha"} if path != "/load" else {}), **body, **({"stream": True} if stream else {})})
                            self.assertEqual(code, 503, text)
                            self.assertIn("cannot open a.basalt", text)
                            self.assertNotIn("someone", text)

    def test_an_engine_that_dies_in_the_answer(self):
        why = f"the engine stopped, last error in its log: cannot read {FOLDER}\\a.basalt"

        def dies(*a, **kw):
            yield "ping", None
            raise EngineDied(why)
        self.start()
        for path, body in (("/v1/chat/completions", {"messages": MSGS}), ("/v1/messages", {"messages": MSGS, "max_tokens": 9}),
                           ("/v1/responses", {"input": "hi"})):
            for stream in (False, True):
                with self.subTest(path=path, stream=stream), mock.patch.object(self.svc, "run", side_effect=dies):
                    code, text = self.call("POST", path, {"model": "Alpha", **body, "stream": stream})
                    self.assertIn("cannot read a.basalt", text)
                    self.assertNotIn("someone", text)

    def test_a_queued_vram_change_that_failed(self):
        """/v1/status keeps its reason; the log has the folder."""
        self.start()
        self.svc.vram_error = f"cannot read {FOLDER}\\a.basalt"
        for peer in (None, PHONE):
            code, text = self.call("GET", "/v1/status", peer=peer)
            self.assertEqual(code, 200)
            self.assertIn("cannot read a.basalt", text)
            self.assertNotIn("someone", text)

    def test_a_swap_that_failed(self):
        why = f"the engine could not be started: cannot open {FOLDER}\\b.basalt"
        self.start(Registry([("Alpha", "a.basalt"), ("Beta", "b.basalt")]))
        beta = service("Beta")
        self.router.add_service(beta, 1)
        self.registry.finish()
        printed = []
        with mock.patch("builtins.print", side_effect=lambda *a, **k: printed.append(" ".join(map(str, a)))), \
                mock.patch.object(beta, "load", side_effect=EngineStartError(why, None)), \
                mock.patch.object(beta, "loaded", return_value=False):
            code, text = self.chat("Beta")
            self.assertEqual(code, 503)
            self.assertIn("Beta did not load: the engine could not be started: cannot open b.basalt", text)
            self.assertNotIn("someone", text)
            rows = {m["id"]: m["status"] for m in json.loads(self.call("GET", "/v1/models", peer=PHONE)[1])["data"]}
            self.assertEqual(rows["Beta"], {"value": "failed", "error": "the engine could not be started: cannot open b.basalt"})
        self.assertTrue(any(why in line for line in printed), printed)

    def test_the_error_of_a_client_s_own_request_is_untouched(self):
        """A 4xx repeats what the client sent; only the server's own failures are shortened."""
        self.start()
        code, text = self.call("POST", "/v1/chat/completions", {"model": "C:\\x\\y.basalt", "messages": MSGS, "tool_choice": 5, "tools": 7})
        self.assertGreaterEqual(code, 400)
        self.assertLess(code, 500)


if __name__ == "__main__":
    unittest.main()
