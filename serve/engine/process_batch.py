"""A batched run: several requests decoded together in the engine's slots."""
from __future__ import annotations

import queue
import threading
import time
from functools import cached_property

from serve.api.lookup_views import REQUEST_KEY as LOOKUP_KEY, TOKENIZER_KEY as LOOKUP_TOK
from serve.api.logprobs import parse_line as logprob_line, token as logprob_token
from serve.engine.beat import Beat
from serve.engine.errors import EngineDied, NotSent
from serve.engine.process_control import DeadlinePassed, ProgressDeadline, ProgressPump, _NO_LINE
from serve.engine.think_cap import THINK_CAP_KEY
from serve.prompt import PromptText, room_error


SLOT_MARGIN = 8       # tokens the engine keeps free in a slot's context beyond prompt and answer


class EngineBatch:
    """ProcessEngine's batched generation."""

    def lookup_source(self) -> tuple[int, float]:
        """(tokens, ms): the second lookup source this thread's last request run handed the engine, and how long the
        engine took to tokenize it; (0, 0.0) when it had none."""
        return getattr(self._auxtl, "tokens", 0), getattr(self._auxtl, "ms", 0.0)

    @cached_property
    def _auxtl(self) -> threading.local:
        return self.__dict__.setdefault("_auxtl", threading.local())    # as ProcessEngine._tl

    def generate_batched(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None,
                         pin_session=False, stamps=None):
        """--batch: run solo (GEN) while alone, move to a batch slot (BGEN) when others arrive, and return to solo
        when left alone. Prompt reads and admissions take the control lines one at a time; a long read may give way
        to a much shorter waiting one (BYIELD). An early-leaving consumer is STOPped/BSTOPped and drained. The prompt
        goes to the engine once, as a text it tokenizes or as ids, and every run of the request names it by handle."""
        if not self.alive():
            raise NotSent("the engine is unavailable; this request was not sent")
        self._reset_read()
        self._reset_windows()
        self._auxtl.tokens, self._auxtl.ms = 0, 0.0
        stamps = {} if stamps is None else stamps
        beat = Beat.of(stamps)              # one for all the waits of the request
        kept = self.keep_on(stamps)         # a reply's next pass: the place its last prompt had, and its slot waits
        permit, held, aux = kept or object(), None, None
        try:
            if (yield from self._reserve_prompt(cancel, permit=permit, beat=beat)) is None:
                return
            held, n = self._begin_prefix(ids, embeddings, sampling, session, pin_session,
                                         expected_gen=self.prompt_permits[permit])
            held["permit"] = permit
            views = (sampling or {}).get(LOOKUP_KEY)
            tok = ids.tok if isinstance(ids, PromptText) else None if embeddings else (sampling or {}).get(LOOKUP_TOK)
            if views and tok is not None:
                aux = self._hold_lookup_source(tok, views, held["gen"])
                if aux is not None:             # named on the request's lines as aux=<handle>, while its engine lives
                    held.update(aux=aux["handle"], aux_gen=aux["gen"])
            if isinstance(ids, PromptText):     # counted: an over-long prompt is refused here, before the stream starts
                max_new = ids.settle(n, int(max_new), self.max_context)
                beat.heard(time.monotonic())
                yield None
            # one with a slot has its conversation there, and an earlier prompt that begins like it may wait for that slot
            if not (yield from self._wait_prefix(None if kept else held.get("flight"), cancel, beat)):
                return
            yield from self._generate_batched(ids, held, n, max_new, sampling, cancel, embeddings, session, stop_soon,
                                              pin_session=pin_session, stamps=stamps)
        finally:
            try:
                if held is not None:
                    self._prefix_release(held)
                    self._free_prompt(held)
            finally:
                self.keep_end(stamps)
                self._release_prompt(permit)
                if aux is not None:
                    self._free_prompt(aux)
                    self._release_prompt(aux["permit"])

    def _hold_lookup_source(self, tok, views: str, born: int) -> dict | None:
        """Prompt lookup's second source (serve/api/lookup_views.py), held on engine `born` like a prompt: text the engine
        tokenizes and indexes, never reads. It takes one of the engine's bounded places for held prompts (_reserve_prompt);
        None when no place is free, or the engine refused it: the request runs without it."""
        permit = object()
        with self.slot_cv:
            self.kept_slot()                        # (drops those whose time is over)
            if self.prompt_waiters or len(self.prompt_permits) >= 64 + 4 * self.batch:
                return None
            self.prompt_permits[permit] = born
        t0 = time.monotonic()
        try:
            handle, n, gen = self._hold_prompt(PromptText(tok, views, plain=[(0, len(views))]), None, expected_gen=born)
        except Exception:
            self._release_prompt(permit)
            return None
        self._auxtl.tokens, self._auxtl.ms = int(n), (time.monotonic() - t0) * 1000.0
        return {"handle": handle, "gen": gen, "permit": permit}

    def _generate_batched(self, ids, held, n, max_new, sampling, cancel, embeddings, session, stop_soon,
                          pin_session=False, stamps=None):
        beat = Beat.of(stamps)
        keys = self.sampling_keys(sampling or {})
        if isinstance(ids, PromptText) and ids.clip:
            keys += " clip=1"
        out: list[int] = []
        tcap = (sampling or {}).get(THINK_CAP_KEY)       # the thinking tokens the reply may still write, over all its runs
        pending: list[int] = []
        cap_limit = left = int(max_new)
        eff_prompt: int | None = None
        eff_cap_seen = False
        resume_synced = False
        extra: list[int] = []         # the tokens an earlier run of this request generated: the held prompt, then these
        meet, epoch = [], []          # per slot: the tokens of the prompt it covers, and the slot's epoch when it said so
        turns = set()                 # a match of the latest turn belongs to this prompt and epoch only
        tight = set()                 # the slots whose covered start the card cannot hold twice, as the engine said then
        handle = held["handle"]

        def attach(match: bool = True) -> None:       # the control lines are held: the prompt on this engine, and what its slots cover of it
            nonlocal handle, meet, epoch, turns, tight, run
            with self.slot_cv:
                if held["gen"] != self.gen or getattr(self, "starting", False):
                    raise EngineDied("the engine restarted before this request reached its slot")
                run = self._run
            if handle != held["handle"]:
                handle, meet, epoch, turns, tight = held["handle"], [], [], set(), set()
            if match and (not meet or epoch != self.slot_epoch):
                snap = list(self.slot_epoch)
                self.meet_tight = set()
                meet, turns = self._meet(handle, self.gen)
                tight = set(self.meet_tight)
                epoch = snap

        def gen_keys() -> str:      # a run that continues after tokens were generated tells the grammar where the prompt ends
            k = keys
            aux_h = held.get("aux") if held.get("aux_gen") == self.gen else None    # (none once held afresh on a restarted engine)
            if tcap is not None:      # what this run may still think, before the grammar's keys
                k += tcap.key()
            if aux_h is not None:     # prompt lookup's second source, only while bound to this engine generation
                k += f" aux={int(aux_h)}"
            return k + (f" gprompt={n}" if out and " grammar=" in k and " gprompt=" not in k else "")

        def took(t) -> None:        # a token of the reply
            out.append(t)
            if tcap is not None:
                tcap.note(t)

        def thought_out() -> bool:  # the thinking has written all it may: the engine ended the run there
            return tcap is not None and tcap.reached

        def can_yield() -> bool:
            return not embeddings or self.info.get("prefill_yield_media") == 1

        def size() -> int:
            return n + len(extra)

        def ref() -> str:           # where a GEN line has its ids
            return f"#{handle}" + ("+" + ",".join(str(int(t)) for t in extra) if extra else "")

        def meets() -> list[int]:   # what each slot still covers of the prompt: nothing once the slot changed
            now = self.slot_epoch                   # (an engine that did not come back can leave fewer slots)
            return [m if b < len(now) and e == now[b] else 0 for b, (m, e) in enumerate(zip(meet, epoch))]

        def tights() -> set[int]:   # as meets(): a slot that changed since is no longer named
            now = self.slot_epoch
            return {b for b in tight if b < min(len(epoch), len(now)) and epoch[b] == now[b]}

        def note(slot: int) -> None:     # the slot now holds a start of the prompt: its own run's tokens
            meet[slot], epoch[slot] = self.slot_held[slot], self.slot_epoch[slot]

        def to_read() -> int:       # what is still to be read of this request: its place among the waiting ones
            if held["gen"] != self.gen:             # restarted: the slots hold nothing of it
                return size()
            left = self.read_book.to_read(ids, size(), self.slot_held, self.slot_busy, self.conversation)
            hint = self.slot_hint(stamps)       # where this request's last pass ended
            covered = max(meets() + [0 if hint is None else self.slot_held[hint]], default=0)
            return max(1, min(left, size() - covered))

        def reading_left() -> int:  # ... of the read under way (RESUME says where it began, PP how far it is)
            pp = self.prompt_progress()
            at = pp.get("read", pp.get("cache"))
            return todo if at is None else max(1, int(pp.get("total") or size()) - int(at))

        def token(t):
            self._prefix_ready(held)
            pending.append(t)
        def sync_resume(base_out: int) -> None:
            nonlocal cap_limit, eff_prompt, eff_cap_seen, resume_synced
            if resume_synced:
                return
            pp = self.prompt_progress()
            if not pp.get("cap") and not pp.get("prompt"):
                return
            resume_synced = True
            if pp.get("prompt"):
                eff_prompt = max(1, int(pp["prompt"]) - base_out)
            if pp.get("cap"):
                cap_limit = min(cap_limit, base_out + int(pp["cap"]))
                eff_cap_seen = True
            self._set_resume_effective(eff_prompt, cap_limit if eff_cap_seen else None)
            stamp_eff()

        def stamp_eff() -> None:
            if isinstance(self.last, dict) and self.last is not last0:
                if eff_cap_seen:
                    self.last["effective_cap"] = cap_limit
                if eff_prompt is not None:
                    self.last["effective_prompt"] = eff_prompt

        holding, born = False, self.gen
        # A failed start can replace the queues without advancing gen. Pin the child when we take the control lines and
        # when we claim the slot, including a solo reservation that can turn into a batch slot.
        run = None
        slot, slot_gen, reserved, reserved_gen = None, None, None, None
        solo_slot, run0, admit0, run_size, ctl_epoch = None, 0, 0, 0, 0
        phase = "none"            # solo -> admit -> slot; "none" once the engine is done with it
        ticket, place = None, None

        def owns(index, generation):    # caller holds slot_cv through the slot update
            return (index is not None and self._run is run and self.gen == generation
                    and not getattr(self, "starting", False))

        def still_coming():     # at a waiting request's beat: a slot of an engine that is gone is never freed again
            if self.gone() and not getattr(self, "starting", False):
                raise NotSent("the engine stopped while this request waited; it was not sent")

        def restarted():
            nonlocal slot, slot_gen, reserved, reserved_gen, ticket, meet, epoch, turns, tight, phase
            with self.slot_cv:
                for owned, generation in ((slot, slot_gen), (reserved, reserved_gen)):
                    if owns(owned, generation):
                        self.slot_busy[owned] = False
                slot, slot_gen, reserved, reserved_gen = None, None, None, None
                if ticket is not None:
                    self.admission.leave(ticket)
                    ticket = None
                if place is not None:
                    self.admission.room_leave(place)
                meet, epoch, turns, tight, phase = [], [], set(), set(), "none"
                self._yielded = None
                self.slot_cv.notify_all()

        def take_control(after_epoch=None):
            return (yield from self._take_prefix_control(cancel, to_read(), held, ids, embeddings, sampling,
                                                         session, pin_session, after_epoch=after_epoch,
                                                         on_restart=restarted, beat=beat,
                                                         goes_on=bool(out) or "last_slot" in (stamps or {})))

        todo = to_read()
        ok = yield from take_control()
        if not ok:
            return
        holding, born = True, self.gen                  # born: engine generation holding the control lines
        stop_sent = False
        place = self.admission.arrive()   # this request's place in the line for KV room
        yields, solo_again = 0, 0
        carry = [0, 0, 0]         # draft counts (accepted, offered) and windows of the runs before the current one
        first, last0 = [], self.last   # reused prefix of the first run; `last` before this request's first DONE
        self.read_ms = 0.0             # the prompt-read time of every run this request makes
        self.net_read = None           # ... and the time and tokens of the runs that report a net read
        try:
            attach()
            while True:   # loops when a request alone in a slot returns to solo
                if not holding:
                    ok = yield from take_control()
                    if not ok:
                        return
                    holding, born = True, self.gen
                    attach()
                solo_slot = None
                with self.slot_cv:
                    # With slot 0 as the solo session, a solo run on another slot's state is only possible when the
                    # engine runs it there (solo_any_slot); else every conversation stays in its own slot (a solo run
                    # would copy its conversation into slot 0 over the one that slot holds) and a lone request is a
                    # batch of one.
                    any_slot = bool(self.info.get("solo_any_slot"))
                    # a continuous engine runs every request in a slot (a lone one's window is the solo window)
                    alone = not any(self.slot_busy) and self.waiting == 0 and getattr(self, "prefix_waiting", 0) == 0 \
                        and getattr(self, "prompt_waiting", 0) == 0 \
                        and (any_slot or not self.info.get("slot0_solo")) \
                        and not self.info.get("continuous")
                    if alone and left > 1 and any_slot:
                        solo_meets = meets()
                        self.take_kept(stamps)
                        solo_slot = self.pick_slot(solo_meets, size(), session, pin_session, turns, tights(),
                                                   prefer=self.slot_hint(stamps))
                        if solo_slot is None:
                            alone = False
                        else:
                            self.note_slot_choice(solo_slot, solo_meets, size(), session, turns)
                            self.slot_busy[solo_slot] = True
                            self.claim_slot(solo_slot, session)
                            reserved, reserved_gen, run = solo_slot, self.gen, self._run
                if alone and left > 1:
                    if solo_slot is not None:
                        head = f"SGENI {solo_slot} {left}{gen_keys()} {embeddings}" if embeddings else \
                            f"SGEN {solo_slot} {left}{gen_keys()}"
                    else:
                        head = f"GENI {left}{gen_keys()} {embeddings}" if embeddings else f"GEN {left}{gen_keys()}"
                    self._start_read()
                    resume_synced = False
                    todo = to_read()
                    self._send(f"{head} {ref()}")
                    if stamps is not None:                  # a solo run reads the prompt at once
                        stamps.setdefault("admitted", time.time())
                    run0, run_size, yield_sent = len(out), size(), False
                    if solo_slot is not None:
                        self.read_book.start(solo_slot, ids, n, self.slot_held[solo_slot], meets()[solo_slot],
                                             self.conversation, out)
                        self._hold(solo_slot, 0)                # the run overwrites what the slot held
                    phase = "solo"
                    self._ctl_mode, self._ctl_result, self._yielded = "solo", None, None
                    self._ctl_erred = False
                    def others():       # a request waiting moves this one into a slot, if one can ever hold it
                        with self.slot_cv:
                            return (self.waiting > 0 or getattr(self, "prefix_waiting", 0) > 0
                                    or getattr(self, "prompt_waiting", 0) > 0)
                    for x in self._control(cancel, token, stop_when=others, stop_soon=stop_soon,
                                           prompt_len=size(), beat=beat):
                        if pending:
                            sync_resume(run0)
                        while pending:
                            t = pending.pop(0)
                            took(t)
                            yield t
                        if x is None:                       # heartbeat (a replaced engine is asked nothing)
                            if (self._run is run and not yield_sent and not out and can_yield() and
                                    self._shorter_waiting(reading_left(), 2 if solo_slot is None else 1, yields)):
                                if solo_slot is None:
                                    with self.slot_cv:      # slot the partial read will wait in
                                        yield_meets = meets()
                                        reserved = self.pick_slot(yield_meets, size(), session, pin_session, turns,
                                                                  tights())
                                        if reserved is not None:
                                            self.note_slot_choice(reserved, yield_meets, size(), session, turns)
                                            self.slot_busy[reserved] = True
                                            self.claim_slot(reserved, session)
                                            reserved_gen, run = self.gen, self._run
                                if reserved is not None:    # (a solo run in a slot parks its read in that slot)
                                    self._send(f"BYIELD {reserved}")
                                    yield_sent = True
                            yield None
                    phase = "none"                          # DONE was read
                    if self._yielded is None:
                        sync_resume(run0)
                    self._note_first_reused(first, last0)
                    while pending:
                        t = pending.pop(0)
                        took(t)
                        yield t
                    if self._yielded is not None and reserved is not None and self._yielded[0] == reserved:
                        slot, slot_gen, reserved, reserved_gen = reserved, reserved_gen, None, None
                    elif reserved is not None:              # did not give way: release the slot
                        with self.slot_cv:
                            if owns(reserved, reserved_gen):
                                self._solo_kept(solo_slot, run_size, out[run0:], cancelled=cancel.is_set())
                                if solo_slot is not None:
                                    note(solo_slot)
                                    if self.slot_held[solo_slot]:
                                        self.read_book.done(solo_slot)
                                    self.stamp_slot(stamps, solo_slot)
                                self.slot_busy[reserved] = False
                                self.slot_cv.notify_all()
                        reserved, reserved_gen = None, None
                    if slot is None:
                        finish = (self.last or {}).get("finish") if isinstance(self.last, dict) else None
                        left = cap_limit - len(out)
                        soft = stop_soon is not None and stop_soon.is_set()
                        if cancel.is_set() or soft or left <= 0 or thought_out() or finish in ("stop", "length", "error") or (out and out[-1] in self.eos_ids()):
                            self._carry_run(carry, first, last0, True)
                            stamp_eff()
                            return
                        self._carry_run(carry, first, last0, False)
                        extra = list(out)                   # continues in a batch slot
                ticket = None
                try:
                    while True:
                        if slot is None:
                            # prefer the slot holding this prompt's start, else the longest unused
                            refresh = quiet = False
                            with self.slot_cv:
                                while True:
                                    if held["gen"] != self.gen or getattr(self, "starting", False):
                                        if ticket is not None:
                                            self.admission.leave(ticket)
                                            ticket = None
                                        self.admission.room_leave(place)
                                        refresh = True
                                        self.slot_cv.notify_all()
                                        break
                                    if any(not self.slot_busy[b] and self.slot_held[b] > 0
                                           and (b >= len(epoch) or epoch[b] != self.slot_epoch[b])
                                           for b in self.slot_order):
                                        refresh = True
                                        break
                                    cur_meets = meets()
                                    own = self.take_kept(stamps)    # the next pass of a reply: its slot waits for it
                                    # a request not yet entitled to ask for room holds no place in the slot line
                                    if own:
                                        pass
                                    elif self.admission.room_may_ask(place, self.slot_ends, not any(self.slot_busy)):
                                        if ticket is None:
                                            ticket = self.admission.join(session if pin_session else None)
                                    elif ticket is not None:
                                        self.admission.leave(ticket)
                                        ticket = None
                                    slot = self.pick_slot(cur_meets, size(), session, pin_session, turns, tights(),
                                                          prefer=self.slot_hint(stamps))
                                    if (own or ticket is not None) and slot is not None:
                                        busy_sessions = {self.slot_owner[b] for b in self.slot_order
                                                         if self.slot_busy[b] and b in self.slot_owner}
                                        if own or self.admission.may_go(ticket, busy_sessions):
                                            self.note_slot_choice(slot, cur_meets, size(), session, turns)
                                            self.slot_busy[slot] = True
                                            self.claim_slot(slot, session)
                                            slot_gen, run = self.gen, self._run
                                            if ticket is not None:
                                                self.admission.leave(ticket)
                                                ticket = None
                                            self.slot_cv.notify_all()
                                            break
                                    slot = None
                                    if holding:
                                        # never wait for a slot holding the control lines: a read that gave way
                                        # waits in its slot for them, and only its end frees that slot
                                        self.admitting = max(0, getattr(self, "admitting", 0) - 1)
                                        self.ctl.release()
                                        holding = False
                                        self.slot_cv.notify_all()
                                    self.slot_cv.wait(timeout=min(beat.left(time.monotonic()), self.kept_left()))
                                    if cancel.is_set():
                                        return
                                    if beat.due(time.monotonic()):
                                        quiet = True
                                        break
                            if quiet:       # every slot can stay busy for minutes: tell the client, without the lock
                                yield None  # first: the beat has counted it as sent
                                still_coming()
                                continue
                            if refresh:
                                if holding and (held["gen"] != self.gen or getattr(self, "starting", False)):
                                    self._release_control()
                                    holding = False
                                if not holding:
                                    ok = yield from take_control()
                                    if not ok:
                                        return
                                    holding, born = True, self.gen
                                attach()
                                continue
                        if not holding:                         # waited for the slot: take the control lines again
                            ok = yield from take_control()
                            if not ok:
                                return
                            holding, born = True, self.gen
                            attach(match=slot_gen != born)
                            if slot_gen != born:                # engine restarted while waiting: re-pick on new gen
                                slot, slot_gen = None, None
                                self._yielded = None
                                continue
                        if self._yielded is not None:           # gave way: waiting requests go first
                            with self.slot_cv:
                                yielded, self._yielded = self._yielded, None
                                if not owns(slot, slot_gen):
                                    raise EngineDied("the engine restarted during the request")
                                self._hold(slot, yielded[1])
                                note(slot)
                            yields += 1
                            self._release_control()
                            holding = False
                            with self.slot_cv:
                                ctl_epoch = self.ctl_epoch
                            ok = yield from take_control(after_epoch=ctl_epoch)
                            if not ok:
                                return
                            holding, born = True, self.gen
                            attach(match=slot_gen != born)
                            if slot_gen != born:                # engine restarted while waiting: re-pick on new gen
                                slot, slot_gen = None, None
                                continue
                        slot_ctx = int((self.info or {}).get("slot_context") or 0) or self.max_context
                        room = slot_ctx - size() - SLOT_MARGIN
                        left = cap_limit - len(out)
                        if left < 1 or room < 1:
                            if out or left < 1:
                                self._carry_run(carry, first, last0, True)
                                stamp_eff()
                                return
                            raise room_error(size(), slot_ctx)
                        left = min(left, room)                  # the slot's room
                        with self.slot_cv:              # another request waits to be admitted: the engine waits for it
                            if not owns(slot, slot_gen):
                                raise EngineDied("the engine restarted before this request reached its slot")
                            while not run.slot_q[slot].empty():
                                run.slot_q[slot].get_nowait()
                            # A peer handing its prompt to the engine has not joined _take_control yet.
                            # Include it in the first admission without delaying a lone request.
                            incoming = (not out and self.info.get("continuous") and self.batch > 1
                                        and self.prompt_lock.locked() and sum(self.slot_busy) == 1)
                            more = " more=1" if self.waiting or incoming else ""
                        head = (f"BGENI {slot} {left}{gen_keys()}{more} {embeddings}" if embeddings
                                else f"BGEN {slot} {left}{gen_keys()}{more}")
                        self._start_read()
                        resume_synced = False
                        admit0 = len(out)
                        todo = to_read()
                        self._send(f"{head} {ref()}")
                        # admitted from here, unless the KV pool sends it back to wait (below)
                        stamped = stamps is not None and "admitted" not in stamps
                        if stamped:
                            stamps["admitted"] = time.time()
                        self.read_book.start(slot, ids, n, self.slot_held[slot], meets()[slot], self.conversation, out)
                        self._hold(slot, 0)                     # admission overwrites the slot
                        phase = "admit"
                        self._ctl_mode, self._ctl_result, self._yielded = "batch", None, None
                        self._ctl_erred = False
                        asked = False

                        def ask_yield():    # a shorter request waits: the read gives way at its next chunk boundary
                            nonlocal asked
                            if (self._run is run and not asked and can_yield() and
                                    self._shorter_waiting(reading_left(), 1, yields)):
                                self._send(f"BYIELD {slot}")
                                asked = True
                        for x in self._control(cancel, token, idle=ask_yield, prompt_len=size(), beat=beat):
                            if pending:
                                sync_resume(admit0)
                            while pending:
                                t = pending.pop(0)
                                took(t)
                                yield t
                            if x is None:
                                ask_yield()
                                yield None
                        if self._ctl_result and self._ctl_result[0] == "wait":
                            self._prefix_release(held)
                            # no KV room for it now: the slot goes back and the request asks again once a slot ends
                            self._reset_read()
                            phase = "none"
                            if stamped:                         # it waits again: not admitted yet
                                stamps.pop("admitted", None)
                            with self.slot_cv:
                                if not owns(slot, slot_gen):
                                    raise EngineDied("the engine restarted during the request")
                                ends = self.slot_ends
                                self.admission.room_refused(place, ends)
                                self.slot_busy[slot] = False
                                self.slot_cv.notify_all()
                            slot, slot_gen = None, None
                            self._release_control()
                            holding = False
                            while not cancel.is_set():
                                with self.slot_cv:
                                    if self.admission.room_may_ask(place, self.slot_ends, not any(self.slot_busy)):
                                        break
                                    self.slot_cv.wait(timeout=1.0)
                                if beat.due(time.monotonic()):
                                    yield None
                                    still_coming()
                            if cancel.is_set():
                                return
                            if held["gen"] == self.gen:
                                # the engine holds a bounded number of prompts and newer requests' may have pushed this
                                # one out while it waited: it is held again before the request asks again, and before
                                # the old handle goes, so a read of it that gave way waits for the new one
                                old_held = dict(held)
                                handle, _, generation = self._hold_prompt(ids, embeddings, expected_gen=held["gen"])
                                held.update(handle=handle, gen=generation)
                                self._free_prompt(old_held)
                            continue
                        cont = bool(self._ctl_result and self._ctl_result[1])
                        yielded_here = (not cont and self._yielded is not None and self._yielded[0] == slot
                                        and not cancel.is_set())
                        if not yielded_here:
                            sync_resume(admit0)
                        self._note_first_reused(first, last0)
                        phase = "slot" if cont else "none"
                        if cont:
                            self.read_book.done(slot)
                        # Count this admission's T before another request takes the control channel.
                        received = len(out) - admit0 + len(pending)
                        while pending:
                            t = pending.pop(0)
                            took(t)
                            yield t
                        if yielded_here:
                            continue                            # gave way: retry after the shorter request
                        if not cont and self._yielded is not None and self._yielded[0] == slot:
                            self._yielded = None                # gave way, then cancelled: not the next admission's
                        break
                finally:
                    with self.slot_cv:
                        if ticket is not None:
                            self.admission.leave(ticket)
                        self.admission.room_leave(place)
                        self.slot_cv.notify_all()
                self._release_control()
                holding = False
                if not cont:
                    self._carry_run(carry, first, last0, True)
                    stamp_eff()
                    return
                going_solo = False
                slot_lp: list = []                       # BP lines waiting for their BT line
                # Slot numbers are reused after a restart. Keep the queue and every BSTOP on the same child.
                if not owns(slot, slot_gen):
                    raise EngineDied("the engine restarted during the request")
                target = run.proc, run.wlock
                clock = ProgressDeadline(self.silence_s)
                pump = ProgressPump(run.slot_q[slot], clock, lambda: run.batch_progress)
                while True:
                    if not stop_sent and not going_solo and stop_soon is not None and stop_soon.is_set():
                        self._send(f"BSTOP {slot}", target=target)             # the windows under way still come, then BDONE
                        stop_sent = True
                    try:
                        line = pump.next()
                    except DeadlinePassed:
                        phase = "none"
                        raise self._batch_timeout(target[0], f"the engine stopped answering batch slot {slot}")
                    if self._run is not run:
                        raise EngineDied("the engine restarted during the request")
                    if line is _NO_LINE:               # no line within the wait: heartbeat/cancel only
                        if cancel.is_set() and not stop_sent:
                            self._send(f"BSTOP {slot}", target=target)
                            stop_sent = True
                        if beat.due(time.monotonic()):
                            yield None
                        continue
                    pump.note_line()
                    if line is None:
                        phase = "none"
                        raise self._died()
                    if line.startswith("BP "):                  # a kept pick's logprobs, ahead of its BT line
                        slot_lp.append(logprob_line(line.split()[2:]))
                        continue
                    if line.startswith("BT "):
                        self._prefix_ready(held)
                        f = line.split()
                        tokens = f[2:]
                        received += len(tokens)   # the consumer can close partway through this window
                        clock.window(len(tokens))           # a window with tokens: genuine progress
                        self._count_window(len(tokens))
                        lps, slot_lp[:] = list(slot_lp), []
                        for k, t in enumerate(int(x) for x in tokens):   # a window's tokens for this slot, in order
                            t = logprob_token(t, lps[k] if k < len(lps) else None)
                            took(t)
                            if cancel.is_set():
                                if not stop_sent:
                                    self._send(f"BSTOP {slot}", target=target)
                                    stop_sent = True
                                continue
                            beat.heard(time.monotonic())
                            yield t
                            if self._run is not run:      # a client may pause partway through a window
                                raise EngineDied("the engine restarted during the request")
                        if not tokens and beat.due(time.monotonic()):
                            yield None
                        if not going_solo and not stop_sent and not cancel.is_set() and not thought_out() and \
                                self._may_go_solo(cap_limit - len(out), solo_again, embeddings):
                            self._send(f"BSTOP {slot}", target=target)         # alone now: continue solo
                            going_solo = True
                    elif line.startswith("BDONE "):
                        phase = "none"
                        f = line.split()
                        with self.slot_cv:
                            if not owns(slot, slot_gen):
                                raise EngineDied("the engine restarted during the request")
                            self._note_bdone(slot, f)
                            self._bdone_last(f)
                            self._check_bdone(slot, f, received, cancel.is_set(), stop_sent or going_solo)
                            # the slot holds the prompt and every token fed (all but the last)
                            self._hold(slot, size() + received - 1 if received else 0, cancelled=cancel.is_set())
                            note(slot)
                            self.stamp_slot(stamps, slot)       # this request's next pass looks for its conversation here
                        again = (going_solo and f[3] == "cancel" and not cancel.is_set() and len(out) < cap_limit
                                 and not thought_out()
                                 and not (out and out[-1] in self.eos_ids())
                                 and not (stop_soon is not None and stop_soon.is_set()))
                        self._carry_run(carry, first, last0, not again)
                        if not again:
                            stamp_eff()
                        if again:
                            # continue on the solo path
                            with self.slot_cv:
                                if owns(slot, slot_gen):
                                    self.slot_used[slot] = time.time()
                                    self.slot_busy[slot] = False
                                    self.slot_cv.notify_all()
                            slot, slot_gen = None, None
                            extra, left = list(out), cap_limit - len(out)
                            solo_again += 1
                            break
                        return
        finally:
            # A closed stream can leave _control suspended. Clear before giving up control,
            # never from a decoding slot while another request could be reading.
            if phase in ("solo", "admit"):
                self._end_read()
            # consumer left early or errored: keep engine and server in step
            try:
                if phase in ("solo", "admit") and (self.gen != born or not self.alive()):
                    phase = "none"                      # engine gone: nothing to drain
                if phase in ("solo", "admit") and self._ctl_erred:
                    phase = "none"                      # it ended on the engine's ERR: no DONE to wait for
                drained = phase in ("solo", "admit")    # this run's DONE is read below
                admit_line = None
                if phase == "solo":
                    self._send("STOP")
                    self._drain_control("DONE", born=born)
                elif phase == "admit":
                    self._send("STOP")
                    admit_line = self._drain_control(("BADM", "BWAIT"), born=born)
                    if admit_line and admit_line.startswith("BADM ") and admit_line.split()[2:3] in (["1"], ["2"]):
                        sync_resume(admit0)
                        # The control drain can consume the admission token before BADM.
                        received = int(admit_line.split()[2] == "1")
                        phase = "slot"
                if drained and phase != "slot":
                    waited = bool(admit_line and admit_line.startswith("BWAIT")) or bool(
                        self._ctl_result and self._ctl_result[0] == "wait"
                    )
                    if not waited and self._yielded is None:
                        sync_resume(run0 if phase == "solo" else admit0)
                    self._carry_run(carry, first, last0, True)     # a request that ran in earlier runs too
                    stamp_eff()
            except EngineDied:
                pass
            if holding:
                self._yielded = None        # a read that gave way as its engine ended: not the next request's
                self._release_control()
            with self.slot_cv:
                if owns(reserved, reserved_gen):
                    if reserved == solo_slot:
                        self._solo_kept(solo_slot, run_size, out[run0:], cancelled=cancel.is_set())
                        if self.slot_held[solo_slot]:
                            self.read_book.done(solo_slot)
                        self.stamp_slot(stamps, solo_slot)      # as below
                    self.slot_busy[reserved] = False
                    self.slot_cv.notify_all()
                drain_slot = False
                if owns(slot, slot_gen):
                    self.slot_used[slot] = time.time()
                    if phase == "slot":
                        self._hold(slot, 0)
                        drain_slot = True
                    else:
                        self.slot_busy[slot] = False
                        if (stamps is not None and out and len(out) < cap_limit and not cancel.is_set() and
                                (thought_out() or stop_soon is not None and stop_soon.is_set())):
                            # the server closes the thinking and goes on at once
                            self.keep_slot(stamps, slot, held.get("permit"))
                        self.slot_cv.notify_all()
            if drain_slot:                         # wait outside slot_cv, the reader needs it too
                f = self._release_slot_when_done(slot, size(), wait_s=self.BDONE_WAIT_S, cancel=cancel,
                                                 born=slot_gen, received=received, owner=run)
                if f is not None:
                    with self.slot_cv:
                        if owns(slot, slot_gen):
                            self.stamp_slot(stamps, slot)   # it may go on with another pass (its thinking is at its limit)
                    self._bdone_last(f)
                    self._carry_run(carry, first, last0, True)
                    stamp_eff()
                elif isinstance(self.last, dict):
                    # the BDONE is still to come: the counts of the DONE before it are not this request's
                    for k in ("drafts_accepted", "drafts_offered", "windows"):
                        self.last.pop(k, None)
                    carry[:] = [0, 0, 0]
