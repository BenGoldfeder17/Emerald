"""POST /v1/completions/stream over real HTTP: the NDJSON body streams into the session while the producer
still sends, the answer comes back as SSE events (pieces, chunk boundaries, the session's done, [DONE]),
stream:false answers the whole session as one JSON object, and the refusals are the request's own."""
import json
import socket
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import handler_body, service_stream
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.prompt import CTX_SLACK, PromptText
from serve.service import Service
from serve.util.text import IM_END, ByteTokenizer

ROOT = Path(__file__).resolve().parents[1]
REQUEST = {"max_tokens": 16}


def ndjson(*objs) -> bytes:
    return b"".join(json.dumps(o).encode() + b"\n" for o in objs)


class StreamSession(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, ["one", "two"], max_context=4096)
        self.svc = Service(self.engine, self.tok, ChatTemplate.from_file(ROOT / "chat_template.jinja"))
        self.svc.stop_ids = set(self.tok.encode(IM_END, parse_special=True))
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    @staticmethod
    def events(rest: bytes):
        """An SSE answer's events: the data: lines' JSON, the comment lines, and whether [DONE] ended it."""
        evs, comments, done = [], [], False
        for block in rest.split(b"\n\n"):
            for line in block.split(b"\n"):
                if line.startswith(b"data: "):
                    payload = line[6:].decode()
                    if payload == "[DONE]":
                        done = True
                    else:
                        evs.append(json.loads(payload))
                elif line.startswith(b":"):
                    comments.append(line[1:].strip())
        return evs, comments, done

    def post(self, body: bytes, chunked=True, headers=None, *, parts=(), pauses=(), every_s=0):
        """The request over a raw socket (urllib cannot frame a chunked body): `body`, or `parts` sent in
        steps, each once the answer holds the bytes `pauses` names for it, or `every_s` seconds after the last without
        a look at the answer (the body's end too). Reads the answer until the server closes it,
        and returns (status, headers, the body after the headers)."""
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=15)
        try:
            head = ["POST /v1/completions/stream HTTP/1.1", f"Host: 127.0.0.1:{self.port}",
                    "Content-Type: application/x-ndjson"]
            head.append("Transfer-Encoding: chunked" if chunked else f"Content-Length: {len(body)}")
            head += [f"{name}: {value}" for name, value in (headers or {}).items()]
            # What needs no wait goes out in one send: a refusal closes the connection, and what a client sends after that
            # can cost it the answer (WinError 10053, on a busy PC).
            out, data = ("\r\n".join(head) + "\r\n\r\n").encode(), b""
            pieces = list(parts) if parts else [body]
            for i, piece in enumerate(pieces):
                if i and every_s:
                    sock.sendall(out)
                    out = b""
                    time.sleep(every_s)
                if i and i - 1 < len(pauses):
                    sock.sendall(out)
                    out = b""
                    while pauses[i - 1] not in data:
                        more = sock.recv(65536)
                        self.assertTrue(more, f"the answer ended without {pauses[i - 1]!r}: {data!r}")
                        data += more
                piece = piece if isinstance(piece, bytes) else piece.encode()
                if chunked:
                    if piece:                            # an empty part would be the terminating chunk
                        out += hex(len(piece))[2:].encode() + b"\r\n" + piece + b"\r\n"
                else:
                    out += piece
            if every_s:
                sock.sendall(out)
                out = b""
                time.sleep(every_s)
            sock.sendall(out + (b"0\r\n\r\n" if chunked else b""))
            while True:
                piece = sock.recv(65536)
                if not piece:
                    break
                data += piece
            blob, _, rest = data.partition(b"\r\n\r\n")
            status = int(blob.split(b" ")[1])
            headers = {}
            for line in blob.split(b"\r\n")[1:]:
                name, _, value = line.partition(b": ")
                headers[name.decode().lower()] = value.decode()
            return status, headers, rest
        finally:
            sock.close()

    def test_a_chunked_body_streams_the_session(self):
        body = ndjson(REQUEST, {"prompt": "A"}, {"prompt": "B"})
        status, headers, rest = self.post(body)
        evs, _, done = self.events(rest)
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers["content-type"])
        pieces = [e["text"] for e in evs if "text" in e]
        self.assertEqual("".join(pieces), "onetwo")
        boundaries = [e for e in evs if "chunk" in e and "done" in e]
        self.assertEqual([e["chunk"] for e in boundaries], [0, 1])
        self.assertEqual([e["done"]["finish"] for e in boundaries], ["stop", "stop"])
        sessions = [e["done"] for e in evs if "done" in e and "chunk" not in e]
        self.assertEqual([(s["chunks"], s["completion_tokens"]) for s in sessions], [(2, 6)])
        self.assertTrue(done)
        self.assertEqual([list(r[0]) for r in self.engine.requests],
                         [list(self.tok.encode("A")), list(self.tok.encode("AoneB"))])

    def test_a_content_length_body_answers_the_same(self):
        body = ndjson(REQUEST, {"prompt": "A"}, {"prompt": "B"})
        status, headers, rest = self.post(body, chunked=False)
        evs, _, done = self.events(rest)
        self.assertEqual(status, 200)
        self.assertEqual("".join(e["text"] for e in evs if "text" in e), "onetwo")
        self.assertEqual([e["done"]["chunks"] for e in evs if "done" in e and "chunk" not in e], [2])
        self.assertTrue(done)

    def test_the_session_runs_while_the_producer_still_sends(self):
        beat = service_stream.INPUT_BEAT_S
        service_stream.INPUT_BEAT_S = 0.05
        try:
            self.engine = self.svc.engine = MockEngine(self.tok, ["aa", "bb"], max_context=4096, delay_s=0.02)
            self.svc.stop_ids = set(self.tok.encode(IM_END, parse_special=True))
            status, _, rest = self.post(
                None, parts=[ndjson(REQUEST, {"prompt": "A"}), ndjson({"prompt": "B"})], pauses=[b": keep-alive"])
            evs, comments, done = self.events(rest)
            self.assertEqual(status, 200)
            self.assertTrue(comments, "the wait for the next chunk keeps the stream alive")
            self.assertEqual("".join(e["text"] for e in evs if "text" in e), "aabb")
            self.assertEqual([e["done"]["chunks"] for e in evs if "done" in e and "chunk" not in e], [2])
            self.assertEqual(list(self.engine.requests[1][0]), list(self.tok.encode("AaaB")))
            self.assertTrue(done)
        finally:
            service_stream.INPUT_BEAT_S = beat

    def test_stream_false_answers_the_whole_session(self):
        body = ndjson({**REQUEST, "stream": False}, {"prompt": "A"}, {"prompt": "B"})
        status, headers, rest = self.post(body)
        self.assertEqual(status, 200)
        self.assertNotIn("event-stream", headers.get("content-type", ""))
        out = json.loads(rest)
        self.assertEqual(out["text"], "onetwo")
        self.assertEqual([c["text"] for c in out["chunks"]], ["one", "two"])
        self.assertEqual([c["chunk"] for c in out["chunks"]], [0, 1])
        self.assertEqual(out["usage"], {"prompt_tokens": 5, "completion_tokens": 6, "total_tokens": 11})
        self.assertEqual(self.engine.requests[1][0], self.tok.encode("AoneB"))

    def test_rest_of_context_is_counted_again_for_each_chunk(self):
        caps = []
        generate = self.engine.generate

        def counted(ids, max_new, *args, **kwargs):
            if isinstance(ids, PromptText):
                ids, max_new = ids.resolve(max_new, self.engine.max_context)
            caps.append(max_new)
            yield from generate(ids, max_new, *args, **kwargs)

        self.engine.generate = counted
        room = self.engine.max_context - CTX_SLACK
        for chunk in ({"prompt": "A"}, {"prompt_tokens": [65]}):
            for req, override in (({}, {}), (REQUEST, {"max_tokens": 0}), (REQUEST, {"max_tokens": -1})):
                with self.subTest(chunk=chunk, override=override):
                    caps.clear()
                    status, _, _ = self.post(ndjson(req, chunk, {**chunk, **override}, chunk))
                    self.assertEqual(status, 200)
                    # Each turn adds one input token and three reply tokens.
                    self.assertEqual(caps, [req.get("max_tokens", room - 1), room - 5,
                                            req.get("max_tokens", room - 9)])

    def test_an_explicit_id_cap_is_strict_unless_fitting_is_enabled(self):
        self.engine.max_context = CTX_SLACK + 3
        body = ndjson(REQUEST, {"prompt_tokens": [65]})
        self.assertEqual(self.post(body)[0], 400)
        self.svc.fit_max_tokens = True
        status, _, rest = self.post(body)
        self.assertEqual(status, 200)
        events, _, _ = self.events(rest)
        self.assertEqual("".join(e.get("text", "") for e in events), "on")
        self.assertEqual(self.post(ndjson({}, {"prompt_tokens": [65, 66, 67]}))[0], 400)

    def test_sampling_overrides_are_checked_before_generation(self):
        for own in ({"temperature": -1}, {"top_k": False}, {"top_p": 2}, {"mirostat": 1},
                    {"top_a": 0.5}, {"dynatemp_min": 1}, {"sampler_order": [0]},
                    {"script_filter": "unknown-filter"}):
            with self.subTest(own=own):
                body = ndjson({**REQUEST, "dynatemp_max": 0.5}, {"prompt": "A", "sampling": own})
                status, _, rest = self.post(body)
                self.assertEqual(status, 400)
                message = json.loads(rest)["error"]["message"]
                self.assertIn("sampling", message)
                self.assertNotIn("unknown-filter", message)
                if "top_p" in own:
                    self.assertIn("sampling.top_p", message)
        self.assertEqual(self.engine.requests, [])

    def test_the_servers_own_keys_are_not_taken_from_an_input_line(self):
        """`think_close` gave Qwen4 one thinking phase for all its requests, at this one's temperature; a key with a leading
        underscore is one the server hands to the engine (a grammar without --gbnf-grammar, say)."""
        own = {"temperature": 0.5, "thinking_temperature": 0.9, "think_close": 7, "think_close_seq": "7,8",
               "_grammar": {"kind": "gbnf", "bnf": "root ::= \"a\""}, "_logit_bias": {"1": 5}, "_reply": 3}
        for prompt in ({"prompt": "A"}, {"prompt_tokens": [65]}):
            self.engine.requests.clear()
            status, _, rest = self.post(ndjson(REQUEST, {**prompt, "sampling": own}))
            self.assertEqual(status, 200)
            self.assertEqual([ProcessEngine.sampling_keys(s) for _, s in self.engine.requests], [" temperature=0.5"])
        bad = {"think_close": "x", "think_close_seq": 5}              # ignored whatever they hold
        self.assertEqual(self.post(ndjson(REQUEST, {"prompt": "A", "sampling": bad}))[0], 200)

    def test_sampling_override_lasts_one_chunk(self):
        self.svc.more_samplers = True
        body = ndjson({**REQUEST, "stream": False, "temperature": 0.8},
                      {"prompt": "A", "sampling": {"top_a": 0.5, "temperature": 0}},
                      {"prompt": "B"})
        self.assertEqual(self.post(body)[0], 200)
        self.assertEqual([(s["temperature"], s.get("top_a")) for _, s in self.engine.requests],
                         [(0, 0.5), (0.8, None)])

    def test_bad_sampling_override_ends_the_stream_before_its_chunk(self):
        body = ndjson(REQUEST, {"prompt_tokens": [65]}, {"prompt_tokens": [66], "sampling": {"seed": "bad"}})
        status, _, rest = self.post(body)
        evs, _, done = self.events(rest)
        self.assertEqual(status, 200)
        self.assertEqual(len(self.engine.requests), 1)
        self.assertEqual([e["chunk"] for e in evs if "done" in e and "chunk" in e], [0])
        self.assertEqual(sum("error" in e for e in evs), 1)
        self.assertTrue(done)

    def test_a_bad_request_line_is_a_400(self):
        self.assertEqual(self.post(b"not json\n")[0], 400)
        self.assertEqual(self.post(b"")[0], 400)

    def test_a_refusal_reaches_a_client_that_is_still_sending(self):
        """The connection was closed with the refusal; Windows answers what the client sends then with a reset, and the
        answer that lay in its receive buffer was gone (WinError 10053)."""
        ids = ndjson({**REQUEST, "stop": ["ne"]}, {"prompt_tokens": [65]})
        for first in (b"not json\n", ndjson(REQUEST) + b"{oops}\n", ids):
            for lines in (0, 4):
                with self.subTest(first=first, lines=lines):
                    status, _, rest = self.post(None, parts=[first, *[ndjson({"prompt_tokens": [66]})] * lines], every_s=0.15)
                    self.assertEqual(status, 400)
                    self.assertEqual(json.loads(rest)["error"]["type"], "invalid_request_error")

    def test_a_refused_client_that_neither_sends_nor_leaves_is_let_go(self):
        with mock.patch.object(handler_body, "LINGER_S", 0.3):
            sock = socket.create_connection(("127.0.0.1", self.port), timeout=15)
            self.addCleanup(sock.close)
            sock.sendall(b"POST /v1/completions/stream HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n"
                         b"9\r\nnot json\n\r\n")
            answer = b""
            while piece := sock.recv(65536):                # the answer's end comes at once, without the body's
                answer += piece
            self.assertIn(b" 400 ", answer)
            time.sleep(0.6)
            with self.assertRaises(OSError):                # closed by now: what is sent goes nowhere
                for _ in range(20):
                    sock.sendall(b"1\r\n\n\r\n")
                    time.sleep(0.05)

    def test_an_empty_session_is_a_400(self):
        self.assertEqual(self.post(ndjson(REQUEST))[0], 400)

    def test_a_bad_chunk_line_is_a_400_before_the_stream(self):
        self.assertEqual(self.post(ndjson(REQUEST) + b"{oops}\n")[0], 400)

    def test_a_sampling_cap_is_checked_before_generation(self):
        for cap in (False, 0.5, -2, "1", []):
            with self.subTest(cap=cap):
                body = ndjson(REQUEST, {"prompt": "A", "sampling": {"max_new": cap}})
                status, _, rest = self.post(body)
                self.assertEqual(status, 400)
                self.assertIn("max_new", json.loads(rest)["error"]["message"])
        self.assertEqual(self.engine.requests, [])

    def test_a_chunk_cap_takes_precedence_over_the_sampling_cap(self):
        body = ndjson({"stream": False, "max_tokens": 2},
                      {"prompt": "A", "max_tokens": None, "sampling": {"max_new": 1}},
                      {"prompt": "B", "max_tokens": 3, "sampling": {"max_new": 1}},
                      {"prompt": "C", "sampling": {"max_new": None}})
        status, _, rest = self.post(body)
        self.assertEqual(status, 200)
        self.assertEqual([c["text"] for c in json.loads(rest)["chunks"]], ["o", "two", "tw"])

    def test_a_bad_sampling_cap_ends_the_stream_after_the_previous_chunk(self):
        body = ndjson(REQUEST, {"prompt": "A"},
                      {"prompt": "B", "max_tokens": None, "sampling": {"max_new": "bad-cap"}},
                      {"prompt": "C"})
        status, _, rest = self.post(body)
        events, _, done = self.events(rest)
        self.assertEqual(status, 200)
        self.assertTrue(done)
        self.assertEqual(len(self.engine.requests), 1)
        self.assertEqual([e["chunk"] for e in events if "done" in e], [0])
        self.assertEqual(sum("error" in e for e in events), 1)
        error = events[-1]["error"]
        self.assertEqual(error["type"], "invalid_request_error")
        self.assertIn("max_new", error["message"])
        self.assertNotIn("bad-cap", error["message"])

    def test_an_ids_session_with_a_string_stop_is_a_400(self):
        body = ndjson({**REQUEST, "stop": ["ne"]}, {"prompt_tokens": [65]}, {"prompt_tokens": [66]})
        status, _, rest = self.post(body)
        self.assertEqual(status, 400)
        self.assertIn("string stops", json.loads(rest)["error"]["message"])
        self.assertEqual(self.engine.requests, [])      # refused before the first chunk generates

    def test_a_bad_chunk_mid_session_is_the_streams_error_event(self):
        self.engine = self.svc.engine = MockEngine(self.tok, "aaaaaaaaaa", max_context=4096, delay_s=0.03)
        self.svc.stop_ids = set(self.tok.encode(IM_END, parse_special=True))
        status, _, rest = self.post(None, parts=[ndjson(REQUEST, {"prompt": "A"}), b"{oops}\n"],
                                    pauses=[b'"text"'])
        evs, _, done = self.events(rest)
        self.assertEqual(status, 200)                     # the answer had begun: the error is an event
        self.assertTrue(any("text" in e for e in evs))   # the session had written before the bad line
        errors = [e["error"] for e in evs if "error" in e]
        self.assertEqual(len(errors), 1)
        self.assertIn("not valid JSON", errors[0]["message"])
        self.assertTrue(done)


if __name__ == "__main__":
    unittest.main()