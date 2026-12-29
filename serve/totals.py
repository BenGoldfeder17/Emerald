"""Persistent token counts and pricing for the basalt server.

The counts the /metrics endpoint returns (requests, prompt tokens, output tokens, etc.) live only in
the process, so a restart loses them. This module keeps them in a small JSON file next to the config,
read when the server starts and written when a request ends. Pricing turns those counts into a dollar
figure: what an API would have charged for the same work.

    python -m unittest serve.totals -v
"""
from __future__ import annotations
import json
import math
import os
import tempfile
import time
from pathlib import Path

TOTALS_KEYS = ("requests", "prompt", "reused", "written", "prompt_ms", "decode_ms")


def totals_path_of(given: str, config: str | None) -> str | None:
    """Where the lifetime counters live: --totals-file, else '<config>.totals.json' next to the config.
    'none' or 'off' disables persistence. No config and no --totals-file: nowhere to keep them."""
    if given and given.lower() in ("none", "off"):
        return None
    if given:
        return given
    if not config:
        return None
    return str(Path(config).with_suffix("")) + ".totals.json"


def totals_path_for_model(path: str, model: str) -> str:
    """With several models each keeps its own file: the model's name lowercased, with only ASCII letters, digits and dots kept
    ('Qwen 3.8 FN' -> '<config>.totals.qwen3.8fn.json'). A name with no ASCII letter or digit keeps the letters and digits
    it has. ValueError for a name with none."""
    slug = "".join(c for c in model.lower() if c.isascii() and (c.isalnum() or c == "."))
    if not slug.strip("."):
        slug = "".join(c for c in model.lower() if c.isalnum())
    if not slug:
        raise ValueError(f"model name {model!r} has no letters or digits to name its totals file")
    return str(Path(path).with_suffix("")) + f".{slug}.json"


def totals_load_file(path: str | Path) -> dict:
    """Read a saved totals file. A missing or broken file is a first start: returns {}.
    A file whose top-level value is not a dict (a list, string, number, etc.) is treated the same way. One that another
    program holds is asked for again for a second: a start at zero would write over it."""
    for left in range(39, -1, -1):
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
            break
        except PermissionError:
            if not left:
                return {}
            time.sleep(0.025)
        except (OSError, ValueError):
            return {}
    if not isinstance(data, dict):
        return {}
    return data


def _counted_for(path: str, key: str = "model") -> str | None:
    """The model a totals file counts: its name, "" when the file does not say (1.3.2 and before), None for no file. An
    OSError for one that cannot be read just now. With the `key` "pack" the name of its model file."""
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except FileNotFoundError:
        return None
    except ValueError:
        return ""
    name = data.get(key) if isinstance(data, dict) else None
    return name if isinstance(name, str) else ""


def _own_file(one: str, name: str) -> str | None:
    try:
        return totals_path_for_model(one, name)
    except ValueError:                                  # a name that names no file: counted in the single file alone
        return None


def _is_of(holder: str | None, one: str, model: str) -> bool:
    """Whether a file that names `holder` counts `model`: the letters and digits decide, as for the files' names."""
    mine = _own_file(one, model)
    return bool(holder) and (holder == model or mine is not None and _own_file(one, holder) == mine)


def _next_move(one: str, model: str, several: bool, pack: str | None = None) -> tuple[str, str, str, str] | None:
    """The next file to move so that `model` goes on with its counts and with nobody else's: (from, to, the model it counts,
    the name it would have had if that were free), or None when all is in its place."""
    mine = _own_file(one, model)
    here, other = (mine, one) if several else (one, mine)
    holder = _counted_for(here)
    if holder and not several and pack and (_counted_for(here, "pack") or "").lower() == pack.lower() \
            and not _is_of(holder, one, model) and (mine is None or _counted_for(mine) is None):
        return None                                     # the only model, with another name: it goes on
    if holder and not _is_of(holder, one, model):       # another model's: that one keeps it, under its own name
        theirs = _own_file(one, holder)
        # beside several, that name can be the one another of them is about to write
        if theirs and not several and not os.path.exists(theirs):
            return here, theirs, holder, theirs
        free = theirs or str(Path(one).with_suffix("")) + ".other.json"
        n = 2
        while os.path.exists(to := f"{free[:-5]}-{n}.json"):      # no model's file has a "-" in its name
            n += 1
        return here, to, holder, free
    if holder is None and other:
        there = _counted_for(other)
        if _is_of(there, one, model) or there == "" and not several:      # the single file without a name can be anybody's
            return other, here, model, here
    return None


def _place_for_now(one: str, model: str, several: bool) -> str | None:
    """Where `model` counts when a file could not be moved: where its counts are, else in a file that is not there yet. None when
    there is neither. Never a file that names another model, nor one that cannot be read: that would be written over."""
    mine, absent = _own_file(one, model), None
    for path in filter(None, (mine, one) if several else (one, mine)):
        try:
            holder = _counted_for(path)
        except OSError:
            continue
        if _is_of(holder, one, model) or holder == "" and not (several and path == one):
            return path
        if holder is None and not absent and not (several and path == one):       # that one is for all of them
            absent = path
    return absent


def totals_take_over(one: str, model: str, several: bool, pack: str | None = None) -> tuple[str | None, list[tuple[str, str]]]:
    """The file `model` counts in from this start on (None: in memory only), and what to say about it, as (kind, text).

    What a file counts belongs to the model it names, and no start reads or writes a file that names another, but for one model
    that got another name: it goes on when the file also names its model file, `pack`, and it has no file of its own. One model keeps
    its counts in the file `one` (totals_path_of), each of several in its own (totals_path_for_model). When one model has
    become several, or several one, the file that holds `model`'s counts is moved to where it is looked for now. Another
    model's file in that place gets that model's name, or a free one like it. A file is only ever moved, to a name no file
    has, so no count is lost or counts twice, and of two servers that start together one moves it and the other finds it
    moved. A file that does not name its model (1.3.2 and before) is gone on with where it is. When another program holds a
    file for the whole second, the model counts for now where its counts are, or in its own file, and the next start
    moves them."""
    said, base, failed = [], os.path.basename, None
    for _ in range(40):                                 # a second at the most
        try:
            # the same answer twice: the first look can fall between two moves of the other server
            step = _next_move(one, model, several, pack)
            if step == _next_move(one, model, several, pack):
                if step is None:
                    return (_own_file(one, model) if several else one), said
                old, new, whose, wanted = step
                os.rename(old, new)                     # on Windows never over a file that is there
                if whose == model:
                    said.append(("totals", f"{model}: the counts and prices go on from {base(old)}"))
                else:
                    taken = f" ({base(wanted)} was there already)" if new != wanted and os.path.exists(wanted) else ""
                    said.append(("totals", f"{base(old)} held the counts and prices of {whose}: they are kept in {base(new)}{taken}"))
                continue
        except OSError as e:                            # the other server was faster, or a virus scanner holds it: look again
            failed = e
        time.sleep(0.025)
    here = _own_file(one, model) if several else one
    held, why = (failed and failed.filename) or one, (failed and failed.strerror) or "it changes all the time"
    path = _place_for_now(one, model, several)
    try:
        whose = _counted_for(held)
    except OSError:
        whose = None
    if path == held:
        return path, [*said, ("warning", f"{held} could not be renamed: {why}. {model} goes on with its counts and prices in that file, "
                                         "and the next start tries again")]
    text = f"{held}{f', with the counts and prices of {whose},' if whose else ''} could not be {'renamed' if whose else 'opened'}: {why}. "
    text += "It stays as it is. " + (f"{model} counts in {base(path)}" if path else f"{model} counts only until the server stops")
    if whose:
        text += ", and the next start goes on with that" if path else ""
    elif held == here:
        text += f". If {base(held)} counts {model}, the next start that can open it goes on with it"
    else:
        text += f". To go on with {base(held)}, stop the server, move {base(here)} away and start again"
    return path, [*said, ("warning", text)]


def _finite_number(v) -> bool:
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def totals_add_saved(totals: dict, saved: dict) -> dict:
    """Add a saved file's counts into the live totals dict. Only finite numbers are added; a file another
    version wrote or a hand-edit cannot spoil a start. The 'since' timestamp moves back to the
    saved one so the printed window covers every start the file remembers."""
    for key in TOTALS_KEYS:
        v = saved.get(key)
        if _finite_number(v):
            totals[key] = totals.get(key, 0) + v
    since = saved.get("since")
    if _finite_number(since) and since < totals.get("since", float("inf")):
        totals["since"] = since
    return totals


def totals_write_file(path: str | Path, totals: dict) -> None:
    """Write the totals to a file atomically (via a temp file in the same directory)."""
    data = {"since": totals.get("since", time.time())}
    if totals.get("model"):                             # whose counts they are, for totals_take_over
        data["model"] = totals["model"]
    if totals.get("pack"):                              # its model file, which stays when the model gets another name
        data["pack"] = totals["pack"]
    for key in TOTALS_KEYS:
        data[key] = totals.get(key, 0)
    # pricing fields (informational, not reloaded as config)
    for key in ("cost_input_per_million", "cost_output_per_million",
                "cost_cache_write_per_million", "cost_cache_hit_per_million", "cost_usd"):
        if key in totals:
            data[key] = totals[key]
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def totals_reset_file(path: str | Path) -> Path | None:
    """Close a costing window: move the current file to .prev.json and return its path, or None
    if there is nothing to reset."""
    path = Path(path)
    if not path.is_file():
        return None
    prev = path.with_suffix(".prev.json")
    path.replace(prev)
    return prev


def totals_cost(totals: dict, in_per_million=0, out_per_million=0,
                cache_write_per_million=None, cache_hit_per_million=None) -> float:
    """The prices applied to the counts, in US dollars. A prompt splits into cache-write (new tokens)
    and cache-hit (reused tokens), each at its own rate. A cache rate left as None takes the plain
    input price — an API priced without prompt caching."""
    given = totals.get("prompt", 0) or 0
    held = min(totals.get("reused", 0) or 0, given)
    plain = float(in_per_million or 0)
    write = plain if cache_write_per_million is None else float(cache_write_per_million or 0)
    read = plain if cache_hit_per_million is None else float(cache_hit_per_million or 0)
    return ((given - held) * write + held * read
            + (totals.get("written", 0) or 0) * float(out_per_million or 0)) / 1e6


def totals_with_cost(totals: dict, in_per_million=0, out_per_million=0,
                     cache_write_per_million=None, cache_hit_per_million=None) -> dict:
    """Add the prices and computed cost to a copy of totals for the /metrics response."""
    plain = in_per_million or 0
    totals["cost_input_per_million"] = plain
    totals["cost_output_per_million"] = out_per_million or 0
    totals["cost_cache_write_per_million"] = plain if cache_write_per_million is None else cache_write_per_million
    totals["cost_cache_hit_per_million"] = plain if cache_hit_per_million is None else cache_hit_per_million
    totals["cost_usd"] = round(totals_cost(totals, in_per_million, out_per_million,
                                           cache_write_per_million, cache_hit_per_million), 4)
    return totals
