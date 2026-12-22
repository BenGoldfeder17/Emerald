"""Reading engine flags from a list of command-line words."""
from __future__ import annotations


def flag_index(words: list[str], flag: str) -> int | None:
    """The index of the last `flag` in `words` (the engine's parser lets a later one win), or None."""
    return next((i for i in range(len(words) - 1, -1, -1) if words[i] == flag), None)


def flag_value(words: list[str], flag: str) -> str | None:
    """The word after the last `flag`; None when absent or when no word follows."""
    i = flag_index(words, flag)
    return words[i + 1] if i is not None and i + 1 < len(words) else None


def flag_int(words: list[str], flag: str) -> int | None:
    """The whole number after the last `flag`; None when absent or when the word is not one (`8k`): the engine
    refuses that value by name, so the server must not stop on it first."""
    value = flag_value(words, flag)
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def conversation_folder(words: list[str]) -> str | None:
    """The folder an engine started with `words` keeps conversations in; None when it is given no budget on disk (the default)."""
    where = flag_value(words, "--conversation-cache-dir")
    return where if where and (flag_value(words, "--conversation-cache-disk-mib") or "0") != "0" else None
