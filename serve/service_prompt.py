"""A request's prompt: rendering, thinking switches, encoding, images and video, fitting, and its progress lines."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from serve.api.grammar import tool_grammar_enabled
from serve.earlier_turns import NOT_READ, NOUN, OMITTED, asked_from, by_policy, flat_arguments, left_out
from serve.engine.errors import EngineStarting, ModelBusy
from serve.frontend import (EFFORT_TIERS, ToolsWithDeferred, effort_kwargs, forced_call, images_of, joined_text_parts,
                            mark_format, mark_think_literals, media_of, text_or_items, unmark_think_literals, with_schema)
from serve.models import OFF_LEAD
from serve.prompt import CTX_SLACK, ContextOverflow, PromptText, log_shortening, overflow_error, room_error
from serve.engine.encode_groups import count_rows, encoded_ahead
from serve.engine.image_source import VIDEO as VIDEO_KIND, ImageRefused, remembered
from serve.engine.vision import IMAGE_WAITING_BYTES, VIDEO_REQUEST_BYTES, _unlink_quietly
from serve.service_core import EFFORT_TEXT, LIVE_EVERY_S, LIVE_MIN_S, READ_PRINT_EVERY, _refuse_images, slot_tag
from serve.util.text import whole_text


# what an earlier picture that cannot be read becomes in the prompt
OMITTED_IMAGE = OMITTED["image"]


def continued_reply(messages, thinking: bool) -> tuple[list, str]:
    """(the messages to render, the begun reply): a conversation that ends with the assistant's own text, no calls in it,
    with thinking off, asks the model to go on writing that reply (llama.cpp's prefill), so the last message is no turn of
    its own but the start of the reply after its header.  Anything else renders as it is, with no begun reply.  Thinking
    on is left alone: the reply's header opens the thinking, and a begun answer has no place before it."""
    if not messages or thinking:
        return messages, ""
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "assistant" or last.get("tool_calls"):
        return messages, ""
    content = last.get("content")
    if isinstance(content, list):
        if not all(isinstance(p, dict) and p.get("type") in ("text", "output_text", None) for p in content):
            return messages, ""
        content = "".join(str(p.get("text") or "") for p in content)
    if not isinstance(content, str):
        return messages, ""
    return list(messages[:-1]), str(content)


def video_off_text(state: str | None) -> str:
    """The encoder's "off <reason>" for people: with no FFmpeg on the machine, also where to get it."""
    why = (state or "off its encoder has not said whether it reads video")[4:].strip()
    return why + (". To add them, run this in the Emerald folder: powershell -ExecutionPolicy Bypass -File installer\\install.ps1 -WithVideo" if why.startswith("no FFmpeg libraries found") else "")


@dataclass(frozen=True)
class _DisabledTools:
    """Declarations kept in the prompt prefix on a turn that cannot call them."""
    declarations: list[dict]


class ServicePrompt:
    """Service's prompt work: render and encode a request, place its media, fit it, note it and report progress."""

    def chat_tools(self, choice, tools, raw_tools=None):
        """Resolve tool choice once for prompt rendering, reply parsing and the forced opening."""
        def opening(name):
            if name and not (self.grammar_engine and tool_grammar_enabled(self.grammar, raw_tools)):
                return self.dialect.unguarded_opening(name, tools)
            return self.dialect.forced_opening(name)

        offered, force = forced_call(choice, tools, opening)
        prompt_tools = _DisabledTools(tools) if tools and offered is None else tools
        return prompt_tools, offered, force and whole_text(force)       # the prompt names the tool that way too

    def template_args(self, kwargs) -> dict:
        """The request's template kwargs as the model's template takes them."""
        kwargs = self.minimal_off(kwargs)
        if kwargs.get("reasoning_effort") not in (None, ""):
            kwargs = dict(kwargs, reasoning_effort=self.dialect.effort_level(kwargs["reasoning_effort"]))
        if self.terse and self.dialect.terse_block and "terse" not in kwargs:
            kwargs = dict(kwargs, terse=True)              # the server's terse default; a request's own value wins
        return self.dialect.template_kwargs(kwargs)

    def effort_tiers(self) -> tuple[list[str], str | None]:
        """(supported efforts, default effort) of this model, read from what its template does with each. Every client
        tier (`EFFORT_TIERS`, highest first) and `none` takes the request's path (`effort_kwargs`, `thinking_kwargs`,
        `render_text`) on a probe conversation; tiers that render the same prompt are one level, named by the dialect's
        resolved tier name where it is a client tier (else the highest client tier that reaches it). `minimal` is
        thinking off, so not a level, where the template has no such level; a tier the template refuses is not listed,
        and `none` comes last. The default is the level a request naming no effort renders as (the server's
        `--reasoning-effort` when set): `none` when it is thinking off, `None` for a model with no effort levels."""
        if not self.dialect.caps["supports_reasoning_effort"]:
            return ["none"], None
        key = (self.template, self.dialect, self.reasoning_effort)
        if self._effort_probe is not None and self._effort_probe[0] == key:
            return self._effort_probe[1]
        probe = [{"role": "user", "content": "hi"}]

        def request(spelling) -> tuple[dict, str | None]:
            """The kwargs a request naming `spelling` renders with, and that prompt (None: the template refuses it)."""
            kwargs = self.thinking_kwargs(effort_kwargs(spelling) if spelling else {})
            try:
                return kwargs, self.render_text(probe, None, kwargs)[0]
            except ValueError:
                return kwargs, None
        levels: dict[str, str] = {}                  # rendered prompt -> the dialect's own tier name (highest first)
        for tier in EFFORT_TIERS:
            kwargs, rendered = request(tier)
            if rendered is not None and kwargs.get("enable_thinking") is not False:
                eff = kwargs.get("reasoning_effort")
                native = self.dialect.effort_level(eff) if eff not in (None, "") else tier
                label = native if isinstance(native, str) and native in EFFORT_TIERS else tier
                levels.setdefault(rendered, label)
        kwargs, rendered = request(None)
        default = "none" if kwargs.get("enable_thinking") is False else levels.get(rendered)
        # a template whose `none` still thinks (`none_effort`) and renders what a listed tier renders, as Mistral 5's does (it has no
        # switch: `none` asks for `low`), has no thinking-off level to list
        none_same = self.dialect.none_effort and request("none")[1] in levels
        if none_same and default == "none":
            default = levels[request("none")[1]]
        result = ([*levels.values(), *([] if none_same else ["none"])], default)
        self._effort_probe = (key, result)
        return result

    def supported_efforts(self) -> list[str]:
        return self.effort_tiers()[0]

    def default_effort(self) -> str | None:
        return self.effort_tiers()[1]

    def reasoning_entry(self) -> dict:
        """The `reasoning` object of this model's row in /v1/models."""
        supported, default = self.effort_tiers()
        return {"supported_efforts": supported, "default_effort": default}

    def render_prompt(self, messages, tools, kwargs) -> str:
        """Render the template. With `effort_end`, a non-default effort is rendered as the default up to the answer
        (same prefix, cache kept) and follows as a short system turn right before it."""
        kwargs = self.template_args(kwargs)
        effort = kwargs.get("reasoning_effort")
        off = kwargs.get("enable_thinking") is False
        if not self.effort_end or not self.dialect.effort_turn or (not off and effort in (None, "", "xhigh", "high")):
            return self.template.render(messages, tools=tools, **kwargs)
        base = {k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking")}
        history = self.template.render(messages, tools=tools, add_generation_prompt=False, **base)
        full = self.template.render(messages, tools=tools, add_generation_prompt=True, **kwargs)
        mine = self.template.render(messages, tools=tools, add_generation_prompt=False, **kwargs)
        if not full.startswith(mine):                  # a template that cannot be split: render as asked
            return full
        tail = "" if off else self.dialect.effort_turn.format(EFFORT_TEXT.get(effort, EFFORT_TEXT["medium"]))
        return history + tail + full[len(mine):]

    def render_text(self, messages, tools, kwargs) -> tuple[str, list, list]:
        """_rendered, for whatever a chat holds: half of an emoji becomes U+FFFD, for no such text can go to the engine, and
        call arguments nested too deeply for the template are rendered as text."""
        try:
            prompt, plain, cuts = self._rendered(messages, tools, kwargs)
        except RecursionError:
            prompt, plain, cuts = self._rendered(flat_arguments(messages), tools, kwargs)
        return whole_text(prompt), plain, cuts

    def _rendered(self, messages, tools, kwargs) -> tuple[str, list, list]:
        """(prompt, plain, cuts): the rendered prompt, the character spans in it where special-token text stays plain
        text, and the offsets where tokenizing starts afresh. A template of segments (a model's own encoder) says both:
        its data segments are text, and each segment is tokenized on its own as the model's tokenizer does. Otherwise
        think tags and control-token text inside messages are text, only the template's own are special, and the
        prompt is tokenized whole.
        A reply the request has begun (continued_reply) follows the reply's header as plain text, tokenized afresh from
        its start as the model's own reply would be: the model goes on writing it."""
        messages, lead = continued_reply(messages, self.thinking_on(kwargs))
        opening = kwargs.get(OFF_LEAD, ("",))[0]
        kwargs = {k: v for k, v in kwargs.items() if k != OFF_LEAD}
        disabled = isinstance(tools, _DisabledTools)
        if disabled:
            tools = tools.declarations
        if isinstance(tools, ToolsWithDeferred):
            tools = tools.eager
        if disabled and tools:
            # State the restriction after the shared history, before any assistant prefill.
            role = "system" if self.dialect.late_system else "user"
            messages = [*messages, {"role": role, "content": "Do not call tools on this turn. Answer directly."}]
        if self.dialect.states_schema:
            messages = with_schema(messages, kwargs.get("response_format"))
        if self.dialect.joins_text_parts:
            messages = joined_text_parts(messages)
        segmented = getattr(self.template, "render_spans", None)
        if segmented is not None:
            prompt, plain, cuts = segmented(messages, tools=tools, **self.template_args(kwargs))
        else:
            marked, marked_tools, changed = mark_think_literals(messages, tools, self.literals)
            if kwargs.get("response_format"):
                marked_format, hit = mark_format(kwargs["response_format"], self.literals)
                kwargs, changed = {**kwargs, "response_format": marked_format}, changed or hit
            prompt = self.render_prompt(marked, marked_tools, kwargs)
            prompt, plain = unmark_think_literals(prompt, self.literals) if changed else (prompt, [])
            cuts = []
        prompt += opening
        if not lead:
            return prompt, plain, cuts
        start = len(prompt)
        return prompt + lead, list(plain) + [(start, start + len(lead))], list(cuts) + ([start] if start else [])

    def thinking_on(self, kwargs: dict, force=None) -> bool:
        """Whether the reply may open a thinking block. A request's thinking off bans it, except on a template with
        its own `none` level (Inkling 2): there the level turns thinking down and the model still opens a short block,
        so banning the block as well changes the reply (a call turn opens as text and ends, #980). When a forced tool
        call is already prefilled onto the prompt with thinking off, the reply starts inside that call, not thinking.
        Where the prompt's end keeps the model from thinking (`Dialect.off_lead`), the dialect says whether it still may."""
        if not force and OFF_LEAD in kwargs:
            return kwargs[OFF_LEAD][1]
        if kwargs.get("enable_thinking", True) is not False:
            return True
        if force:
            return False
        return self.dialect.none_effort or self.dialect.off_still_thinks

    def minimal_off(self, kwargs: dict) -> dict:
        """`minimal` as thinking off, for a template without that level."""
        if kwargs.get("reasoning_effort") != "minimal" or self.dialect.minimal_effort:
            return kwargs
        return {**{k: v for k, v in kwargs.items() if k != "reasoning_effort"}, "enable_thinking": False}

    def thinking_kwargs(self, kwargs: dict) -> dict:
        """The request's template kwargs, with the server's default effort when it names no effort and no thinking
        switch (a request's budget already named a level); `minimal` is thinking off for a template without that level."""
        kwargs = self.minimal_off(kwargs)
        if self.reasoning_effort is None or "reasoning_effort" in kwargs or "enable_thinking" in kwargs:
            return kwargs
        return {**kwargs, **effort_kwargs(self.reasoning_effort)}

    def request_kwargs(self, messages, tools, kwargs: dict, force=None, max_new=None) -> dict:
        """The template kwargs one request renders with: `thinking_kwargs`, and thinking kept on for a request that offers
        tools to a model that makes their results up without it (`tools_need_thinking`, Cascade-3), whatever turned it off:
        the request's switch, its effort or the server's default. Two requests keep it off: a forced call (`force`), whose
        opening is written for the model, and one that ends with a begun reply, which only a prompt without thinking can
        go on with (`continued_reply`). A model that would think all the same gets what ends its prompt instead
        (`Dialect.off_lead`), which may depend on the request's token limit `max_new`."""
        if OFF_LEAD in kwargs:                          # settled when the request was prepared
            return kwargs
        if isinstance(tools, _DisabledTools):           # in the prompt, but none is offered
            tools = None
        kwargs = self.thinking_kwargs(kwargs)
        if force or kwargs.get("enable_thinking", True) is not False:
            return kwargs
        begun = bool(continued_reply(messages, False)[1])
        kept = bool(tools and not begun and self.dialect.tools_need_thinking)
        lead = self.dialect.off_lead(tools, begun, max_new)
        if lead is not None:
            kwargs = {**kwargs, OFF_LEAD: lead}
        if not kept:
            return kwargs
        if lead is not None:                            # it follows the prompt that opens the thinking
            return {k: v for k, v in kwargs.items() if k != "enable_thinking"}
        if not self._tools_thinking_noted:
            self._tools_thinking_noted = True
            print(f"[server] {self.model}: a request with tools asked for no thinking; thinking stays on for such requests "
                  "(without it this model makes tool results up)", flush=True)
        return {k: v for k, v in kwargs.items() if k != "enable_thinking"}

    def encode_prompt(self, messages, tools, kwargs, videos=None, force=None) -> list[int]:
        """The rendered, tokenized prompt (see render_text). `videos`: the text standing for each video in prompt order,
        put in place of the template's marker before the prompt is tokenized, so its timestamps are tokenized with the
        text around them as the reference processor's are. `force` (frontend.forced_call): with thinking off, the
        forced call's opening ends the prompt, as a generation reads it."""
        kwargs = self.request_kwargs(messages, tools, kwargs, force)
        prompt, plain, cuts = self.render_text(messages, tools, kwargs)
        if videos is not None:
            prompt, plain, cuts = self._splice_videos(prompt, plain, cuts, videos)
        if not plain and not cuts:
            ids = self.tok.encode(prompt, parse_special=True)
        else:
            ids = self.tok.encode(prompt, parse_special=True, plain=plain, cuts=cuts)
        if force and kwargs.get("enable_thinking", True) is False:
            ids = ids + self.tok.encode(self.dialect.nothink_lead + force, parse_special=True)
        return ids

    def _splice_videos(self, prompt: str, plain: list, cuts: list, videos: list[str]) -> tuple[str, list, list]:
        """Each of the template's video markers replaced by its video's text, in order; the plain spans and cuts after
        each move with it. A marker inside message text is plain text, not a video's (render_text marked it)."""
        marker = self.dialect.video_marker
        found, at = [], 0
        while (j := prompt.find(marker, at)) >= 0:
            if not any(a < j + len(marker) and j < b for a, b in plain):
                found.append(j)
            at = j + 1
        if len(found) != len(videos):
            _refuse_images("the prompt and its videos do not match")
        out, at = [], 0
        for j, text in zip(found, videos):
            out += [prompt[at:j], text]
            at = j + len(marker)
        out.append(prompt[at:])
        growth = [(j, len(text) - len(marker)) for j, text in zip(found, videos)]

        def moved(a):
            return a + sum(d for j, d in growth if j < a)
        return "".join(out), [(moved(a), b + moved(a) - a) for a, b in plain], [moved(c) for c in cuts]

    def video_on(self) -> bool:
        """Video input works: image input is on, the model reads video and its encoder found FFmpeg."""
        if self.vision is None or not self.dialect.video_pad:
            return False
        state = getattr(self.vision, "video_state", lambda: None)()
        return bool(state) and state.startswith("on")

    def _check_videos(self, items) -> None:
        """Refuse, before anything is read, a request whose videos cannot reach the prompt."""
        why = self._no_video() or next(filter(None, (self._video_refusal(item, item["role"]) for item in items)), None)
        if why:
            _refuse_images(why)

    def _no_video(self) -> str | None:
        """Why this server reads no video for the loaded model; None when it does. The encoder process says itself whether it
        found FFmpeg."""
        if self.vision is None:
            return "this server was started without image input (--vision), so it cannot read videos"
        if not self.dialect.video_pad:
            return "this model reads no video"
        if getattr(self.vision, "in_engine", False):   # the engine's encoder says whether it reads video
            with self.fifo:
                self.ensure_loaded()
        state = getattr(self.vision, "video_state", lambda: None)()
        return None if (state or "").startswith("on") else "this server cannot read video: " + video_off_text(state)

    @staticmethod
    def _video_refusal(item, role) -> str | None:
        """What is wrong with a video part before it is read: its place, its source, the sampling it asks for."""
        if role == "system":
            return "a system prompt cannot hold a video"
        if not item.get("source"):
            return VIDEO_KIND.usage
        fps, frames = item.get("fps"), item.get("max_frames")
        if fps is not None and (isinstance(fps, bool) or not isinstance(fps, (int, float)) or not 0 < fps <= 60):
            return f"a video's fps must be a number above 0 and at most 60, not {fps!r}"
        if frames is not None and (isinstance(frames, bool) or not isinstance(frames, int) or not 4 <= frames <= 768):
            return f"a video's max_frames must be a whole number from 4 to 768, not {frames!r}"
        return None

    def prepare(self, messages, tools, kwargs, max_new=None, force=None, image_access=None):
        """Return (ids, thinking, max_new); an unset or non-positive max_new means the rest of the context.
        `force` (frontend.forced_call): the opening of the call the reply must make.  Without thinking it ends the
        prompt; with thinking, run() writes it once the thinking is over.  `image_access`: what this request's
        connection may name as an image; without one, the remote policy."""
        self.embeddings.path = None
        off = self.thinking_kwargs(kwargs).get("enable_thinking", True) is False
        kwargs = self.request_kwargs(messages, tools, kwargs, force, max_new)
        # a reply that may think although the request turned it off: answer_reserve reads it, and budget_request, except for
        # a model whose `none` is a level that thinks
        self.request_ctx.off_thinks = off and self.thinking_on(kwargs, force)
        self.request_ctx.thinking_kept = self.request_ctx.off_thinks and not self.dialect.none_effort
        try:
            return self._prepare(messages, tools, kwargs, max_new, force, image_access or self.image_sources)
        except BaseException:
            self.drop_embeddings()
            raise

    def drop_embeddings(self) -> None:
        """Remove the file of rows this thread's request was given for its images, if it is still there. A run removes it
        at its end; a request whose client left before the run began (a stream's first event) ends here."""
        path, self.embeddings.path = getattr(self.embeddings, "path", None), None
        if path:
            _unlink_quietly(Path(path))

    def _prepare_text(self, messages, tools, kwargs, max_new, force):
        """The text path: the engine tokenizes, so the server sends the rendered prompt as it is and settles the
        answer cap with the engine (clip: cut to the room the context leaves)."""
        text, plain, cuts = self.render_text(messages, tools, kwargs)
        tail = self.dialect.nothink_lead + force if force and kwargs.get("enable_thinking", True) is False else ""
        ctx = self.engine.max_context
        if ctx <= 0:
            if getattr(self.engine, "starting", False):
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
            ctx = getattr(self.engine, "known_ctx", 0)
            if ctx <= 0:
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
        unset = max_new is None or max_new <= 0
        if unset:
            max_new = ctx - CTX_SLACK
        prompt = PromptText(self.tok, text + tail, plain, tail, clip=unset or self.fit_max_tokens, cuts=cuts)
        prompt.max_new = max_new
        if self.fit_max_tokens and not unset:
            prompt.asked_max_new = max_new
        return prompt, self.thinking_on(kwargs, force), max_new

    def _check_images(self, messages, images) -> None:
        """Refuse, before rendering, a request whose images cannot reach the prompt."""
        if self.vision is None:
            _refuse_images("this server was started without image input (--vision), so it cannot read images")
        if images_of(m for m in messages if m.get("role") == "system"):
            _refuse_images("a system prompt cannot hold an image")

    def count_media_tokens(self, messages, tools, kwargs, force, image_access, media):
        """Count even an over-context prompt. No generation will consume the embeddings."""
        self.embeddings.path = None
        try:
            messages = self._without_unplaced(messages, media)
            kwargs = self.request_kwargs(messages, tools, kwargs, force)
            return len(self._prompt_ids(messages, tools, kwargs, force, image_access, media_of(messages), stop=False))
        finally:
            self.drop_embeddings()

    def _prepare(self, messages, tools, kwargs, max_new, force, image_access):
        messages = self._without_unplaced(messages, media_of(messages))
        media = media_of(messages)
        if not media and getattr(self.engine, "takes_text", False):
            return self._prepare_text(messages, tools, kwargs, max_new, force)
        ids = self._prompt_ids(messages, tools, kwargs, force, image_access, media)
        return self._fit(ids, kwargs, max_new, force=force)

    def _prompt_ids(self, messages, tools, kwargs, force, image_access, media, retry=True, stop=True):
        """`stop`: raise ContextOverflow as soon as the pictures alone cannot fit, without encoding the rest."""
        if media and retry:                             # a dead link is waited for once, not at every message
            kept = self._without_unreadable(messages, image_access, read=False)
            if kept is not None:
                messages, media = kept, media_of(kept)
        images = [item["source"] for item in media if item["type"] == "image"]
        videos = [item for item in media if item["type"] == "video"]
        if images:
            self._check_images(messages, images)
        if videos:
            self._check_videos(videos)
        results, spliced = [], None
        if media:
            try:
                results, ms = self._encode_media(media, images, videos, image_access, stop)
            except ContextOverflow:                     # no picture is at fault: none is tried again alone
                raise
            except ValueError as e:                     # a refused image or video: the client gets the 400
                kept = self._without_unreadable(messages, image_access, failed=getattr(e, "source", None)) if retry else None
                if kept is None:
                    print(f"[server] error: {e.log_line if isinstance(e, ImageRefused) else e}", flush=True)
                    raise
                return self._prompt_ids(kept, tools, kwargs, force, image_access, media_of(kept), retry=False, stop=stop)
            tokens = sum(r for r in results if isinstance(r, int))
            print(f"[server] images={len(images)} videos={len(videos)} image_tokens={tokens} "
                  f"vision_mode={self.vision.mode} media_ms={ms:.1f}", flush=True)
            # each video's marker becomes its groups' text before the prompt is tokenized
            spliced = [self.dialect.video_text(r.times, r.rows) for r in results if not isinstance(r, int)] if videos else None
        ids = self.encode_prompt(messages, tools, kwargs, spliced, force)
        if images:
            ids = self._expand_images(ids, [r for r in results if isinstance(r, int)])
        return ids

    def _expand_images(self, ids: list[int], counts: list[int]) -> list[int]:
        """Each image's pad expanded to one per image token; a pad not after <|vision_start|> is message text."""
        pad = self.tok.encode(self.dialect.image_pad, parse_special=True)[0]
        start = self.tok.encode(self.dialect.image_start, parse_special=True)[0] if self.dialect.image_start else None
        literal = self.tok.encode(self.dialect.image_pad, parse_special=False)
        out, k = [], 0
        for j, t in enumerate(ids):
            if t == pad and (start is None or (j > 0 and ids[j - 1] == start)):
                if k == len(counts):                    # more markers than images
                    _refuse_images("the prompt and its images do not match")
                out += self.dialect.image_ids(self.tok, pad, counts[k])
                k += 1
            elif t == pad:
                out += literal
            else:
                out.append(t)
        if k != len(counts):
            _refuse_images("the prompt and its images do not match")
        return out

    def _fit(self, ids, kwargs, max_new, force=None):
        """(ids, thinking, max_new) with the answer cap settled against the context."""
        ctx = self.engine.max_context
        if ctx <= 0:
            if getattr(self.engine, "starting", False):   # starting, not an oversized prompt
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
            # a failed restart leaves max_context 0: use the last known context so run() can restart the engine
            ctx = getattr(self.engine, "known_ctx", 0)
            if ctx <= 0:
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
        room = ctx - CTX_SLACK - len(ids)
        if max_new is None or max_new <= 0 or (self.fit_max_tokens and room < 1):
            if room < 1:
                raise room_error(len(ids), ctx)
            max_new = room
        elif max_new > room:
            if not self.fit_max_tokens:
                raise overflow_error(len(ids), max_new, ctx)
            log_shortening(max_new, room, len(ids), ctx)
            max_new = max(1, room)          # fit_max_tokens: shorten rather than 400
        return ids, self.thinking_on(kwargs, force), max_new

    def _note(self, n, evs, st=None, rate=None):
        with self.status_lock:
            s = self.status if st is None else st
            s["generated"] = n
            run_windows = getattr(self.engine, "window_stats", None)
            if run_windows is not None:                  # the run in progress: its windows are known at its end
                s["run_windows"], s["run_tokens"] = run_windows()
            if s.get("first_token") is None:
                s["first_token"] = time.time()
                # the read time as the engine's last progress line has it; its DONE line gives the exact one later
                progress = getattr(self.engine, "prompt_progress", None)
                pp = (progress() or {}) if callable(progress) else {}
                ms = pp.get("ms")
                s["prompt_ms"] = round(ms, 1) if isinstance(ms, (int, float)) else s.get("prompt_ms")
                # the reused prefix as the engine's RESUME line said it, until its DONE line gives it
                if s.get("reused") is None and isinstance(pp.get("cache"), int):
                    s["reused"] = min(pp["cache"], int(s.get("prompt_tokens") or pp["cache"]))
            (self.rate if rate is None else rate).append((time.time(), n))   # live rate window
            for ev in evs:
                if ev.kind == "reasoning":
                    s["phase"] = "thinking"
                elif ev.kind == "content":
                    s["phase"] = "answering"
                elif ev.kind == "tool_start":
                    # the phase is among the figures every device reads; the name is the model's text, for /status alone
                    s["phase"], s["tool"] = "writing a tool call", ev.call.name
                elif ev.kind == "tool_call":
                    s["phase"] = "tool call complete"
                s["tail"] = ((s.get("tail") or "") + (ev.text or ""))[-600:]

    def _slot_of(self, st) -> int | None:
        """The slot a running request holds, as the slot table shows it (the lowest free one, kept to its end).
        Call with status_lock held."""
        total = max(1, int(getattr(self.engine, "batch", 0) or 0))
        if st.get("slot") is None or st["slot"] >= total:
            taken = {o["slot"] for o, _ in self.live_reqs.values()
                     if o is not st and o.get("slot") is not None and o["slot"] < total}
            st["slot"] = next((i for i in range(total) if i not in taken), None)
        return st["slot"]

    def live_line(self, now: float) -> str | None:
        """One line for every request that is generating; None when none is."""
        with self.status_lock:
            reqs = list(self.live_reqs.values()) or ([(self.status, list(self.rate))] if self.status.get("busy") else [])
            rows = []
            for st, rate in sorted(reqs, key=lambda x: x[0].get("started") or 0):
                if not st.get("busy") or st.get("first_token") is None:
                    continue
                slot = self._slot_of(st)
                rows.append((-1 if slot is None else slot, dict(st), list(rate)))
        if not rows:
            return None
        parts = []
        total: float | None = 0.0
        for slot, st, rate in sorted(rows, key=lambda r: r[0]):
            seen = now - st["first_token"]
            # the same last-RATE_WINDOW_S definition as the header's live.tok_s, not the mean since the
            # first token: too soon after the first token for a rate, until LIVE_MIN_S has passed
            rate = self._rate_of(st, rate, now) if seen >= LIVE_MIN_S else None
            # A partial sum would understate throughput while another slot warms up.
            total = total + rate if total is not None and rate is not None else None
            parts.append(f"{slot_tag(None if slot < 0 else slot)} tg={st['generated']}/{st.get('max_tokens')}"
                         + (f" {rate:.1f}t/s" if rate is not None else ""))
        speed = f"{total:.0f}t/s" if total is not None else "--"
        return "[server] live | " + " | ".join(parts) + f" | total {speed}"

    def _progress(self, last_print, every=1.0, st=None):
        """Print progress while a request runs: its prompt read, then the shared live line. The common case, nothing
        due, takes no lock and copies nothing: the two fields that decide it are plain scalar reads."""
        now = time.time()
        s = self.status if st is None else st
        if now - last_print < (READ_PRINT_EVERY if s.get("first_token") is None else every):
            return last_print
        if s.get("first_token") is None:
            with self.status_lock:
                cur = st if st is not None else self.status
                slot = self._slot_of(cur)
                prompt_tokens, started = cur.get("prompt_tokens", 0), cur.get("started", now)
            pr = getattr(self.engine, "progress", None)   # (position, prompt tokens); a reused prefix counts as read
            if pr and not getattr(self.engine, "owns_progress", True):
                pr = None   # a waiting slot also sends heartbeats while another slot reads
            done = f"{pr[0]}/{pr[1]}" if pr and pr[1] else f"{prompt_tokens}"   # as read
            # the engine's average over the tokens it read for this request (a reused prefix is not in it)
            pp = getattr(self.engine, "prefill_tok_s_mean", None) if pr and pr[1] else None
            speed = f" {pp:.0f}t/s" if pp and pp > 0 else ""
            print(f"[server] {slot_tag(slot)} read  pp={done}{speed} {now - started:.0f}s", flush=True)
        else:
            with self.live_lock:
                due = now - self.live_at >= LIVE_EVERY_S
                if due:
                    self.live_at = now
            line = self.live_line(now) if due else None
            if line:
                print(line, flush=True)
        return now

    def _without_unplaced(self, messages, media) -> list:
        """The conversation with a note for each earlier picture and video that cannot reach the prompt whatever its bytes
        are: a chat that goes on with a model or a server without image input, or without video. The turn being asked keeps
        its refusal, and so does a system prompt. A message left without media is its text, as if it had never held any."""
        if not media:
            return messages
        first_asked = asked_from(messages)
        off: dict[str, str | None] = {}
        out = list(messages)
        for i, m in enumerate(messages[:first_asked]):
            content = m.get("content")
            if m.get("role") == "system" or not isinstance(content, list):
                continue
            parts = list(content)
            for n, item in enumerate(parts):
                kind = item.get("type")
                if kind not in NOT_READ:
                    continue
                if kind not in off:
                    off[kind] = self._no_video() if kind == "video" else (
                        None if self.vision is not None else "this server was started without image input (--vision)")
                why = off[kind] or (self._video_refusal(item, m.get("role")) if kind == "video" else None)
                if why:
                    left_out(m.get("role"), NOUN[kind], why)
                    parts[n] = {"type": "text", "text": (NOT_READ if off[kind] else OMITTED)[kind]}
            if parts != content:
                out[i] = {**m, "content": text_or_items(parts)}
        return out

    def _without_unreadable(self, messages, image_access, read=True, failed=None) -> list | None:
        """The conversation with each earlier picture and video that cannot be read on its own replaced by a note; None when
        there is none. Clients resend the whole conversation every turn, so one picture that no longer reads (a file
        gone, a link expired, a format another server took) would fail every later request. What the turn being asked
        holds (earlier_turns.asked_from) keeps the refusal, as does a source the server's policy refuses in any turn. The
        note is the same every turn, so a reused prompt prefix stays valid. Without `read` only the links that are known to
        be dead (image_source.remembered); one that was just waited for in vain is known, so it is not asked a second time.
        `failed`: the link that just failed; where an earlier turn's reads now, the conversation is worth another try as it is."""
        refusal_of: dict[str, ValueError | None] = {}
        out, any_out = list(messages), False
        for i, m in enumerate(messages[:asked_from(messages)]):
            content = m.get("content")
            if m.get("role") == "system" or not isinstance(content, list):      # one in a system prompt is refused
                continue
            parts = list(content)
            for n, item in enumerate(parts):
                if not isinstance(item, dict) or item.get("type") not in OMITTED:
                    continue
                kind = item["type"]
                e = remembered(item.get("source"), image_access, kind)
                if e is None and read:
                    # a client may send any JSON as a source; a video is read with the sampling its part asks for
                    key = repr(sorted(item.items(), key=lambda kv: kv[0]))
                    if key not in refusal_of:
                        refusal_of[key] = self._unreadable(item, image_access)
                    e = refusal_of[key]
                if e is None:
                    any_out = any_out or failed is not None and item.get("source") == failed
                    continue
                if by_policy(e):
                    return None
                left_out(m.get("role"), NOUN[kind], e)
                parts[n] = {"type": "text", "text": OMITTED[kind]}
                out[i] = {**m, "content": parts}
                any_out = True
        return out if any_out else None

    def _unreadable(self, item, image_access) -> ValueError | None:
        """The refusal one picture or video gets when read and encoded alone; None when it reads (its rows are then cached)."""
        video = item["type"] == "video"
        try:
            self._encode_media([item], [] if video else [item["source"]], [item] if video else [], image_access)
        except ValueError as e:
            return e
        finally:
            self.drop_embeddings()
        return None

    def _encode_media(self, media, images, videos, image_access, stop=True) -> tuple[list, float]:
        """The request's images and videos read and encoded into one embeddings file in prompt order
        (self.embeddings.path); per item its result (an image's token count, a video's VideoRows), and the ms the
        encode took. A refusal is raised for the caller to log."""
        from serve import service
        if service.DEBUG and images:
            from serve.engine.vision_debug import reporting
            with reporting(len(images)):
                return self._encode_items(media, images, videos, image_access, stop)
        return self._encode_items(media, images, videos, image_access, stop)

    def _encode_items(self, media, images, videos, image_access, stop=True):
        # before the fifo: a slow source must not hold the turn
        read = iter(self.vision.read(images, image_access)) if images else iter(())
        datas, video_bytes = [], 0
        for item in media:
            if item["type"] == "image":
                datas.append(next(read))
            else:
                data = self.vision.read_video(item["source"], image_access)
                video_bytes += len(data)
                if video_bytes > VIDEO_REQUEST_BYTES:
                    raise ValueError(f"the request's videos are larger than {VIDEO_REQUEST_BYTES >> 20} MiB")
                datas.append(data)
        held = sum(len(d) for d in {id(d): d for d in datas}.values())
        with self.images_lock:
            if self.images_waiting + held > IMAGE_WAITING_BYTES:
                raise ModelBusy("too many images are waiting to be encoded; try again shortly")
            self.images_waiting += held
        try:
            # encode under the fifo: the encoder and a running engine must not use the GPU together. Many pictures go
            # ahead in groups, each in a turn of its own
            pictures = [data for item, data in zip(media, datas) if item["type"] == "image"]
            counted = None if stop else count_rows(self, pictures)      # a token count: of many pictures only the numbers
            if counted is not None:
                if not videos:
                    return counted
                places = [item["type"] for item in media]
                media, datas = videos, [data for kind, data in zip(places, datas) if kind == "video"]
            with encoded_ahead(self, pictures if stop else []) as ahead_ms, self.fifo:
                if getattr(self.vision, "in_engine", False) or self._vision_down():
                    self.ensure_loaded()
                started = time.monotonic()
                if not videos:
                    self.embeddings.path, results = self.vision.encode(datas)
                else:
                    jobs = [(item["type"], data, None if item["type"] == "image" else
                             {"max_tokens": self.video_max_tokens, **{k: item[k] for k in ("fps", "max_frames") if k in item}})
                            for item, data in zip(media, datas)]
                    self.embeddings.path, results = self.vision.encode_media(jobs)
                ms = ahead_ms + (time.monotonic() - started) * 1000
        finally:
            with self.images_lock:
                self.images_waiting -= held
        if counted is not None:
            rows, clips = iter(counted[0]), iter(results)
            return [next(rows if kind == "image" else clips) for kind in places], ms + counted[1]
        return results, ms
