"""The JSON reader for server configuration files."""
import json
import os
from pathlib import Path


def load_config_json(path: str):
    with open(path, encoding="utf-8-sig") as f:
        return json.loads(without_comments(f.read()))


def missing_config(path: str) -> str:
    """What to do about a config file that is not there. A download has none under the usual name, so that an update by unzipping
    cannot replace somebody's own: the Qwen4 preset, which had that name up to 1.3.1, is beside it to copy."""
    named = Path(os.path.abspath(path))
    if named.name.lower() == "basalt_config.json" and named.with_name("basalt_config.qwen4.json").is_file():
        return ("the installer writes it (installer\\Install Emerald.cmd). To set it up by hand, copy a preset to that name: "
                "basalt_config.qwen4.json is the one for Qwen4-35B-A3B")
    return "give the path of your basalt_config.json"


def without_comments(text: str) -> str:
    """`text` with each `//` comment blanked, so every position in it is still the original file's."""
    if "//" not in text:
        return text
    parts = []
    start = i = 0
    quoted = False
    while i < len(text):
        if quoted and text[i] == "\\":
            i += 2
            continue
        if text[i] == '"':
            quoted = not quoted
        elif not quoted and text.startswith("//", i):
            end = text.find("\n", i)
            if end < 0:
                end = len(text)
            parts.extend((text[start:i], " " * (end - i)))
            start = i = end
            continue
        i += 1
    parts.append(text[start:])
    return "".join(parts)
