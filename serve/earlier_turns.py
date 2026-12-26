"""What an earlier turn holds that can no longer be read becomes a note. Chat programs send the whole conversation with every
request, so one picture, video or document that is gone (a file deleted, a link expired, a model without image input) would
fail every later message. What the turn being asked holds keeps its refusal."""
from __future__ import annotations

import json

from serve.engine.image_source import POLICY, ImageRefused
from serve.util.text import nests_past

LATE = "_late_system"       # in a message that was the system's (frontend.place_late_system)

# what an earlier picture or video that cannot be read becomes in the prompt, and one this server or model reads none of
OMITTED = {"image": "[image omitted: it could not be read]", "video": "[video omitted: it could not be read]"}
NOT_READ = {"image": "[image omitted: images cannot be read here]", "video": "[video omitted: videos cannot be read here]"}
NOUN = {"image": "picture", "video": "video"}
REFUSED = "_refused"        # in a document's text item: the refusal it gets in the turn being asked


def asked_from(messages) -> int:
    """The index the turn being asked starts at: the last user message, or what follows the model's last reply when only
    tool results do. A message of the system's changes nothing."""
    replied = max((i for i, m in enumerate(messages[:-1]) if m.get("role") == "assistant"), default=-1)
    asked = max((i for i, m in enumerate(messages) if m.get("role") == "user" and not m.get(LATE)), default=-1)
    return max(asked, replied + 1)


def by_policy(e: ValueError) -> bool:
    """A source the server's policy refuses, in any turn; one the policy takes that only stopped reading is none."""
    return str(e).startswith(POLICY) and not getattr(e, "gone", False)


def left_out(role, noun: str, why) -> None:
    print(f"[server] warning: an earlier {role} {noun} was left out of the prompt: "
          f"{why.log_line if isinstance(why, ImageRefused) else why}", flush=True)


def refused_document(name: str, e: ValueError) -> dict:
    """The item in place of a document that could not be read; settle_documents decides what becomes of it."""
    what = f"document {name}" if name else "document"
    return {"type": "text", "text": f"[{what} omitted: it could not be read]", REFUSED: e}


def refusal_of(item) -> ValueError | None:
    """The refusal a document's item holds (a client's own JSON can name the key, never hold the error)."""
    e = item.get(REFUSED) if isinstance(item, dict) else None
    return e if isinstance(e, ValueError) else None


DEEP = 250          # nesting every template can walk (Muse Glimmer's and Cascade-3's give up at about 330 levels)


def flat_arguments(messages: list[dict]) -> list[dict]:
    """The conversation with the arguments of a call that nest too deeply for a template as text, in the form every other
    argument that is no object has (frontend._checked_tool_call)."""
    def flat(call):
        fn = call.get("function") or {}
        if not nests_past(fn.get("arguments"), DEEP):
            return call
        return {**call, "function": {**fn, "arguments": {"arguments": json.dumps(fn["arguments"], ensure_ascii=False)}}}
    return [{**m, "tool_calls": [flat(c) for c in m["tool_calls"]]} if m.get("tool_calls") else m for m in messages]


def settle_documents(messages: list[dict], text_of) -> list[dict]:
    """The conversation with the notes of earlier documents kept; a refused document of the system's or of the turn being
    asked, and one the server's policy refuses, raises its refusal. `text_of` joins the items of a message without media."""
    refused = [(i, item) for i, m in enumerate(messages) if isinstance(m.get("content"), list)
               for item in m["content"] if refusal_of(item)]
    if not refused:
        return messages
    first_asked = asked_from(messages)
    for i, item in refused:
        e = item[REFUSED]
        if i >= first_asked or messages[i].get("role") == "system" or by_policy(e.__cause__ or e):
            if isinstance(e, ImageRefused):
                print(f"[server] error: {e.log_line}", flush=True)
            raise e
    out = list(messages)
    for i, item in refused:
        left_out(messages[i].get("role"), "document", item[REFUSED])
        out[i] = {**messages[i], "content": text_of([{k: v for k, v in part.items() if k != REFUSED}
                                                     for part in messages[i]["content"]])}
    return out
