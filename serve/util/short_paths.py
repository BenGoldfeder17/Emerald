"""Paths in the server's own errors, cut to the file's name.

A failed start or load says which file it was about, and the engine and Python name it with its whole path. These texts reach
everybody who asks for the health, the model list or an answer, so the folders, and with them the name of the computer's
user, are left out for all alike; the log has the full text."""
from __future__ import annotations

import os
import re
import tempfile

HOME = os.path.expanduser("~")
_TEMP_ROOTS = ("/tmp", "/var/tmp", "/private/tmp")
_folders: list[str] = []                    # the folders of the configuration's files, as written there
_path = _home = None

# One folder of a path and what separates it from the next: `\` (doubled in Python's own texts) or `/`. A name may hold
# spaces, but before a `/` only without: "m.basalt cannot be read/written" is no path.
_NAME = r'[^\\/:*?"<>|\r\n\s](?:[^\\/:*?"<>|\r\n]*[^\\/:*?"<>|\r\n\s])?'
_STEPS = rf'(?:{_NAME}\\+|[^\\/:*?"<>|\s]+/+)*'
_DRIVE, _NETWORK = r'(?<!\w)[A-Za-z]:[\\/]+', r'\\{2,4}[^\\/:*?"<>|\s]+\\+'
_ROOTED = re.compile(r"[\\/]|[A-Za-z]:")


def _pattern(folder: str) -> str:
    """`folder` however it is written: either separator, doubled or not."""
    root = r"[\\/]+" if folder[:1] in "\\/" else ""
    return root + r"[\\/]+".join(re.escape(x) for x in re.split(r"[\\/]+", folder) if x)


def know(*words) -> None:
    """Leave out every folder among `words` (a model's settings, the engine's flags) too, and the folder of every file. A
    drive's path needs no such help unless a folder's name has a space and is written with `/`."""
    global _path, _home
    for w in words:
        if isinstance(w, str) and _ROOTED.match(w):
            _folders.extend(f for f in (w.rstrip("\\/"), re.sub(r"[\\/]+[^\\/]*$", "", w)) if f and f not in _folders)
    try:
        temp = tempfile.gettempdir()
    except OSError:                             # no temp folder can be written (a full disk): the start goes on without it
        temp = None
    roots = dict.fromkeys((HOME, *_TEMP_ROOTS, *([temp] if temp and _ROOTED.match(temp) else ()), *_folders))
    known = [rf"(?:{_pattern(f)})[\\/]+" for f in sorted(roots, key=len, reverse=True) if f.strip("\\/")]
    _home = re.compile(rf"(?<![\w\\/]){_pattern(HOME)}(?![\w\\/]|\.\w)" if HOME.strip("\\/~") else r"(?!)", re.IGNORECASE)
    # last, for short() looks at this one: another thread may ask for a text meanwhile
    _path = re.compile(rf"(?:(?<![\w\\/])(?:{'|'.join([*known, _NETWORK])})|{_DRIVE}){_STEPS}", re.IGNORECASE)


def short(text) -> str:
    """`text` (or an exception's) with every path in it cut to its last name; the bare home folder is `~`."""
    if _path is None:
        know()
    return _path.sub("", _home.sub("~", str(text)))
