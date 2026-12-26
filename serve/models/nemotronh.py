"""The Nemotron-H (Cascade-3) dialect: ChatML Jinja template (`enable_thinking`, `truncate_history_thinking`),
`<think>...</think>` reasoning channel, and Qwen3-Coder XML `<tool_call><function=...><parameter=...>` calls."""
from __future__ import annotations

from serve import frontend
from serve.models.qwen import Qwen, Renderer
from serve.util.text import IM_END


# What stands in the thinking of a request with tools whose limit is too short for a thinking of the model's own. Measured on 67
# raw prompts (47 need a call, temperature 0), the right tools called or none where none is needed: the model's own thinking 64
# (2 calls missing, 1 too many; 103 tokens a reply), this text 61 (2 and 4; 37 tokens), `<think></think>` 40 (27 and 0).
OFF_THOUGHT = ("The user is asking for something. I check my tools first: if one of them does it, I need to call it now, before I say "
               "anything. If the question needs no tool, I can simply answer it.")
OWN_THOUGHT_ROOM = 128      # a call takes 15 to 50 tokens and the thinking before it about 60


class NemotronHParser(frontend.OutputParser):
    """Calls written inside the thinking wait for what follows them (_dropped), as Qwen4's do: the model may write one out
    and then decide against it. In 368 replies of the model all 37 such calls ended the reply, so none was lost by it."""
    hold_thought_calls = True


class NemotronH(Qwen):
    """NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (`nemotronh`): text-only ChatML template with `enable_thinking` toggle,
    `truncate_history_thinking` history policy (inverted from `preserve_reasoning`), and Qwen3-Coder XML tool calls."""
    name = "nemotronh"
    stop_texts = (IM_END, "</s>")
    reasoning_close = "</think>"
    reasoning_wrap_up = "\n\nI have thought about this long enough; time to give my answer.</think>"
    effort_turn = ""
    image_pad = ""
    image_start = ""
    video_pad = ""
    video_marker = ""
    grammar_bans_thinking = True
    # After the empty `<think></think>` that turns its thinking off, this model mostly answers for the tool instead of calling
    # it. The two prompts differ only in that `</think>`, which is the template's own. Measured on 24 raw prompts, 12 that need
    # a tool and 12 that do not: `<think>` right on all 24; `<think></think>` calls on 3 of 12; with a newline after it (as the
    # template writes past calls) it calls on every prompt that needs a tool and on 11 of the 12 that do not.
    tools_need_thinking = True
    kept_thinking_closes_bare = True    # cut after 16 tokens: 2 of 29 calls missing with the bare close, 9 with the sentence
    states_schema = True
    late_system = True                  # the template writes a system turn wherever the conversation holds one
    caps = {
        "supports_tool_calls": True,
        "supports_parallel_tool_calls": True,
        "supports_reasoning_effort": False,
        "supports_system_role": True,
        "supports_preserve_reasoning": True,
    }

    def template(self, source):
        return Renderer(source)

    def parser(self, thinking, tools, stream_tools=True):
        return NemotronHParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def off_lead(self, tools, begun, room):
        """Tools offered and a limit below OWN_THOUGHT_ROOM: a stock thought, already closed, so the whole limit is the call's or
        the answer's. Without tools the template's own `<think></think>` does it; with more room the model thinks."""
        if tools and not begun and room and 0 < room < OWN_THOUGHT_ROOM:
            return OFF_THOUGHT + self.reasoning_close, False
        return None

    def template_kwargs(self, kwargs: dict) -> dict:
        out = dict(kwargs)
        if "preserve_reasoning" in out:
            out["truncate_history_thinking"] = not out.pop("preserve_reasoning")
        return out
