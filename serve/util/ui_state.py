"""One bounded snapshot publisher for all UI clients; no per-client queues or engine work."""
import threading
import time

from serve.util.text import json_bytes

MAX_STREAMS = 8                                         # of each kind: a client that may edit the config, and any other


class UIState:
    def __init__(self, router):
        self.router = router
        self.cv = threading.Condition()
        self.stop = threading.Event()
        self.clients = threading.BoundedSemaphore(MAX_STREAMS)
        self.own_clients = threading.BoundedSemaphore(MAX_STREAMS)      # other devices cannot take these
        self.version = 0
        self.frame = None
        self.edit_frame = None                          # for a client that may edit the config: with config_restart, never `controls`
        self.worker = None

    def start(self):
        with self.cv:
            if not self.stop.is_set() and (self.worker is None or not self.worker.is_alive()):
                self.worker = threading.Thread(target=self._run, daemon=True)
                self.worker.start()

    def _key(self):
        router = self.router
        with router.cv:
            key = [id(router.current), tuple((id(t), t.state) for t in router.queue),
                   None if not router.swap else (id(router.swap["svc"]), router.swap["phase"])]
        if router.registry is not None:                  # the start-up checks' progress is part of the picture
            key.append(tuple(slot.state for slot in router.registry.slots) + (router.registry.done,))
        for svc in list(router.services):
            with svc.status_lock:
                states = [svc.status] + [st for st, _ in svc.live_reqs.values()]
                key.append((svc.loading, svc.requests_done, tuple(svc.waiting),
                            tuple((s.get("started"), s.get("busy"), s.get("first_token"),
                                   s.get("phase"), s.get("queued")) for s in states)))
            key.append((svc.loaded(), getattr(svc.engine, "asleep", False)))
        return key

    def _run(self):
        previous, deadline, last_error = None, 0, None
        while not self.stop.is_set():
            try:
                key = self._key()
                if key != previous or time.monotonic() >= deadline:
                    data = self.router.metrics(self.router.shown(), include_slots=True, combined=True) if self.router.services \
                        else self.router.starting_frame()
                    pack = lambda d: b"event: state\ndata: " + json_bytes(d) + b"\n\n"
                    shared = getattr(self.router, "shared", None)
                    config = getattr(shared, "config_text", None)
                    edit_frame = pack({**data, "config_restart": True} if config is not None and config.pending() else data)
                    # the other clients are devices without a key (`edits` below), so security.may_control is the setting alone
                    frame = pack({**data, "controls": False} if shared is not None and not shared.network_control else data)
                    with self.cv:
                        self.frame, self.edit_frame = frame, edit_frame
                        self.version += 1
                        self.cv.notify_all()
                    previous, deadline = key, time.monotonic() + 1
                last_error = None
            except Exception as e:
                err = (type(e), str(e))
                if err != last_error:
                    print(f"[server] warning: UI state update failed ({str(e) or type(e).__name__})", flush=True)
                    last_error = err
            self.stop.wait(.1)

    def close(self):
        self.stop.set()
        with self.cv:
            self.cv.notify_all()
            worker = self.worker
        if worker is not None:
            worker.join(timeout=5)


def stream_state(handler, state, edits: bool = False):
    """`edits`: this client may change the config file (this computer or the key's holder). It hears that the file waits for a
    restart, and its stream has a place among its own kind. Any other one hears `controls: false` where the controls refuse it,
    so that its page offers none."""
    places = state.own_clients if edits else state.clients
    if not places.acquire(blocking=False):
        handler._json(503, {"error": {"message": f"Too many UI streams (maximum {MAX_STREAMS})"}})
        return
    got_timeout = False
    try:
        timeout = handler.connection.gettimeout()
        got_timeout = True
        state.start()
        handler.connection.settimeout(5)
        handler._sse()
        handler.close_connection = True
        version = 0
        while not state.stop.is_set():
            with state.cv:
                state.cv.wait_for(lambda: state.stop.is_set() or state.version != version, timeout=10)
                if state.stop.is_set():
                    break
                frame = (state.edit_frame if edits else state.frame) if version != state.version else None
                version = state.version
            handler.wfile.write(frame or b": heartbeat\n\n")
            handler.wfile.flush()
    except OSError:
        pass
    finally:
        try:
            if got_timeout:
                handler.connection.settimeout(timeout)
        except OSError:
            pass
        finally:
            places.release()
