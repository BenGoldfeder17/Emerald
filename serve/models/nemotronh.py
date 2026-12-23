"""The Nemotron-H (Cascade-3) dialect: ChatML Jinja template (`enable_thinking`, `truncate_history_thinking`),
`<think>...</think>` reasoning channel, and Qwen3-Coder XML `<tool_call><function=...><parameter=...>` calls."""
from __future__ import annotations

from serve.models.qwen import Qwen
from serve.util.text import IM_END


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
    states_schema = True
    late_system = True                  # the template writes a system turn wherever the conversation holds one
    caps = {
        "supports_tool_calls": True,
        "supports_parallel_tool_calls": True,
        "supports_reasoning_effort": False,
        "supports_system_role": True,
        "supports_preserve_reasoning": True,
    }

    def template_kwargs(self, kwargs: dict) -> dict:
        out = dict(kwargs)
        if "preserve_reasoning" in out:
            out["truncate_history_thinking"] = not out.pop("preserve_reasoning")
        return out
