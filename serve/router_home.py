"""The home model (home-model): what the router does for the one it comes back to."""
from __future__ import annotations

import time

from serve.router_turns import Turn

UNKNOWN_NAMES_MAX = 64      # the distinct unknown model names the home model's log line is printed for


class RouterHome:
    """Router's part for the home model. Router supplies the services, the queue and its lock, and the swap worker."""

    def note_unknown_name(self, name: str, served) -> None:
        """One console line the first time a request names a model no entry answers to and the home model serves it,
        so a client sending a name that is slightly off learns why another model answered. At most UNKNOWN_NAMES_MAX
        distinct names are remembered (a client cannot grow the set without bound); later new ones are not logged."""
        with self.cv:
            known = self._unknown_names
            if name in known or len(known) >= UNKNOWN_NAMES_MAX:
                return
            known.add(name)
        shown = name if len(name) <= 120 else name[:120] + "..."
        print(f"[server] model {shown!r} is no model's name: served by home {served.model}", flush=True)

    def home_service(self):
        """The home model (home-model) once it is registered, with several models configured; else None."""
        return self.service_for(self.home_name) if self.home_name and self.multi else None

    def _come_home(self, left, why: str = "unloaded idle", idle: bool = False) -> None:
        """`left` ended on its idle-unload (`idle`), or did not load (`why`): load the home model again when nothing is
        loaded, swapping or waiting, so the next request for it finds it in place. A request for another model queued
        before the load starts goes first (`_next_swap` drops the home turn). An idle model leaves nothing behind it when
        no model had a request for as long as the home model's own idle-unload: nobody is there, and it would leave again.
        That time is what really passed: a laptop that slept unloads hours after `left`'s own idle time was over."""
        home = self.home_service()
        if home is None or home is left:
            return
        if idle and 0 < home.idle_unload_s <= time.time() - max(s.last_request_at or 0 for s in self.engines):
            return
        with self.cv:
            if (self.stopping or self.paused or self.slept or self._sleep_control or self._unloading or self.swap
                    or self.active or self.queue):
                return
            self.queue.append(Turn(home, holds=False, home=True))
            self._start_worker()
            self.cv.notify_all()
        print(f"[server] {left.model} {why}: loading {home.model} (home-model)", flush=True)
