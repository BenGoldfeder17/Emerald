"""Which tool a result came from, for a template that writes the name (Muse Glimmer's).

The APIs tie a result to its call by an id, the templates get no ids, and a renderer that needs the name takes the n-th result
for the n-th call's. That holds while every call has its result. Here every other result gets the name of its call."""
from __future__ import annotations


def name_results(messages: list[dict]) -> None:
    """Sets `name` on each tool message whose call is not the one its place says; the other messages stay as they are, so the
    prompt of a whole set of results does. Reads the private `_call_id` of calls and results and `_name`, a client's own word."""
    calls: list[tuple] = []             # (id, name) of the last turn with calls: one assistant message, or several in a row
    earlier: dict[str, str] = {}        # id -> name of the calls before that turn, the newest for an id used again
    turn = 0                            # the number of the first message of the row of assistant messages `calls` came from
    i = 0
    while i < len(messages):
        m = messages[i]
        if m["role"] == "assistant" and m.get("tool_calls"):
            first = i
            while first and messages[first - 1]["role"] == "assistant":
                first -= 1
            if first != turn:
                earlier.update(c for c in calls if isinstance(c[0], str) and c[0])
            calls = (calls if first == turn else []) + [(c.get("_call_id"), c["function"]["name"]) for c in m["tool_calls"]]
            turn = first
        if m["role"] != "tool":
            i += 1
            continue
        end = i + 1
        while end < len(messages) and messages[end]["role"] == "tool":
            end += 1
        before = messages[i - 1] if i else {}
        placed = [c["function"]["name"] for c in before.get("tool_calls") or []]
        names = _names(messages[i:end], calls, earlier, before.get("role") == "assistant")
        for n, name in enumerate(names):
            if name != (placed[n] if n < len(placed) else None):
                messages[i + n]["name"] = name or "tool"        # of no call: not the name its place would give it
        i = end


def _names(results: list[dict], calls: list[tuple], earlier: dict[str, str], follows: bool) -> list[str | None]:
    """The tool of each result of one run, None for one that belongs to no call. `follows`: the run comes right after its calls,
    so that a call without a result of its own can be told from what is left over."""
    left, whole = list(calls), len(results) == len(calls)
    names: list[str | None] = []
    for m in results:                   # by its id; two calls with one id are answered in their order
        cid = m.get("_call_id")
        cid = cid if isinstance(cid, str) and cid else None
        same = [c for c in left if c[0] == cid] or [c for c in calls if c[0] == cid] if cid else []
        names.append(same[0][1] if same else earlier.get(cid))      # a result can come a round late
        if same and same[0] in left:
            left.remove(same[0])
    for n, m in enumerate(results):     # by the name the client sent, which may be one of the calls left
        sent = m.get("_name")
        if names[n] is None and isinstance(sent, str) and sent:
            call = next((c for c in left if c[1] == sent), None)
            if call:
                left.remove(call)
            if call or not (whole and follows):
                names[n] = sent
    for n, name in enumerate(names):    # by its place among the calls left
        if name is None and follows and left:
            names[n] = left.pop(0)[1]
    return names
