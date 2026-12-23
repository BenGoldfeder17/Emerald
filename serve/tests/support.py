"""Test helpers shared by several test files: a stream that reports a terminal, a free TCP port, the built programs, merged
dialect events."""
import io
import os
import socket
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class Tty(io.StringIO):
    def isatty(self):
        return True


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def built_program(name, variable=""):
    """Where the build puts the program `name` (bin/basalt, on Windows bin/basalt.exe), or the path in the environment
    `variable`, which may leave out the .exe too. The file is there only after a build."""
    path = Path(os.environ.get(variable) or ROOT / "bin" / name)
    if os.name == "nt" and path.suffix.lower() != ".exe":
        path = path.with_name(path.name + ".exe")
    return path


def merged(events):
    """Adjacent reasoning and content events joined, tool calls as (name, arguments), streamed argument text joined."""
    out = []
    for e in events:
        if e.kind in ("reasoning", "content"):
            if out and out[-1][0] == e.kind:
                out[-1] = (e.kind, out[-1][1] + e.text)
            else:
                out.append((e.kind, e.text))
        elif e.kind == "tool_call":
            out.append(("call", e.call.name, e.call.arguments))
        elif e.kind == "tool_args":
            if out and out[-1][0] == "args":
                out[-1] = ("args", out[-1][1] + e.text)
            else:
                out.append(("args", e.text))
    return out

