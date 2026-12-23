"""Whether the server can listen where its settings say, and, when it cannot, a line the user can act on: the program that
holds the port and the setting to change where it was set. `basalt serve` and `basalt doctor` both ask here.

The imports are the standard library's alone: serve/doctor.py loads this before it knows the packages are there."""
from __future__ import annotations

import errno
import http.client
import json
import os
import socket
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler

WSAEACCES, WSAEADDRINUSE = 10013, 10048
ANY_ADDRESS = ("0.0.0.0", "::")
TRY_PORTS = 20                              # how far above a taken port a free one to offer is looked for
TAKEN_LOOKS, TAKEN_PAUSE = 3, 0.2           # how often a port that nobody seems to have is asked for again, seconds between


class PortRefused(ValueError):
    """The server cannot listen there; `ours` when the program that does is a server like this one."""

    def __init__(self, text: str, ours: bool = False):
        super().__init__(text)
        self.ours = ours


def serves_basalt(host: str, port: int) -> bool:
    """Whether what listens on host:port is a Basalt server: its /health says `"service": "basalt"` (also while it starts, 503)."""
    target = {"": "127.0.0.1", "0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    url = f"http://[{target}]:{port}/health" if ":" in target else f"http://{target}:{port}/health"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        try:
            with opener.open(url, timeout=2) as r:
                body = r.read(1 << 16)
        except urllib.error.HTTPError as e:
            body = e.read(1 << 16)
        return json.loads(body).get("service") == "basalt"
    # HTTPException: what holds the port need not speak HTTP
    except (OSError, ValueError, AttributeError, http.client.HTTPException):
        return False


def check_listener(host: str, port: int, flag: str) -> None:
    """Probe the same socket the server uses, including its address family and bind options."""
    from serve.handler import Server
    if not 0 <= port <= 65535:
        raise ValueError(f"{flag} {port} must be between 0 and 65535")
    Server((host, port), BaseHTTPRequestHandler).server_close()


def holder(host: str, port: int) -> str | None:
    """"name (pid N)" of the program whose listener is in the way of host:port; None when the system does not say."""
    try:
        import psutil
        addresses = {a[4][0] for a in socket.getaddrinfo(host or "0.0.0.0", port, type=socket.SOCK_STREAM)}
        found = []
        for c in psutil.net_connections("tcp"):
            # A socket with no peer, not one in the LISTEN state: Windows build 28000 reports a listener's state as LISTEN,
            # NONE or CLOSE from one look to the next
            if c.raddr or not c.pid or c.laddr.port != port:
                continue
            exact = c.laddr.ip in addresses
            if exact or c.laddr.ip in ANY_ADDRESS or not addresses.isdisjoint(ANY_ADDRESS):
                found.append((not exact, c.pid))
        if not found:
            return None
        pid = min(found)[1]
    except Exception:  # noqa: BLE001 - the name is a help, never a reason to fail
        return None
    try:
        return f"{psutil.Process(pid).name()} (pid {pid})"
    except Exception:  # noqa: BLE001 - gone, or not ours to look at
        return f"pid {pid}"


def free_above(host: str, port: int, taken: set[int]) -> int | None:
    """A port above `port` that can be listened on now and that the settings do not use already."""
    for other in range(port + 1, min(port + TRY_PORTS, 65535) + 1):
        if other not in taken:
            try:
                check_listener(host, other, "--port")
            except OSError:
                continue
            return other
    return None


def from_command_line(cli: list[str], key: str) -> bool:
    return any(w == f"--{key}" or w.startswith(f"--{key}=") for w in cli)


def port_fix(a, cli: list[str], key: str, host: str, port: int) -> str:
    """How to move the listener: the config file's key when the server was started with one and the command line did not
    set the port, else the option."""
    other = free_above(host, port, {a.port, a.web_port})
    if a.config and not from_command_line(cli, key):
        example = f", for example {other}" if other else ""
        return f'set "{key}" under "server" in {os.path.abspath(a.config)} to another number{example}'
    example = f" (for example --{key} {other})" if other else ""
    return f"give another with --{key} N{example}"


def refusal(a, cli: list[str], key: str, host: str, port: int, e: OSError) -> PortRefused:
    """What to say about the OSError that listening on host:port raised; `key` is "port" or "web-port"."""
    why = e.strerror or str(e)
    code = getattr(e, "winerror", None) or e.errno
    in_use = code in (errno.EADDRINUSE, WSAEADDRINUSE)
    # Windows answers "access denied" both for a port another program holds exclusively and for a reserved one
    denied = code in (errno.EACCES, WSAEACCES)
    if not in_use and not denied:                                   # the address, not the port
        key_of_host = key.replace("port", "host")
        where = (f'"{key_of_host}" under "server" in {os.path.abspath(a.config)}'
                 if a.config and not from_command_line(cli, key_of_host) else f"--{key_of_host}")
        return PortRefused(f"cannot listen on {host} port {port} ({why}): check {where}")
    who = holder(host, port)
    if serves_basalt(host, port):
        return PortRefused(f"an Emerald server already runs on port {port} of {host}{f', {who}' if who else ''}: use it, "
                           f"or stop it first; for a second one, {port_fix(a, cli, key, host, port)}", ours=True)
    if who or in_use:
        what = f"port {port} on {host} is in use{f' by {who}' if who else ''}"
    else:
        what = f"port {port} on {host} is not allowed here ({why}); it may be reserved by the system"
    return PortRefused(f"{what}: {port_fix(a, cli, key, host, port)}{', or stop that program' if who or in_use else ''}")


def check_port(a, cli: list[str], key: str, host: str, port: int) -> None:
    """Try the listener the settings `a` ask for (`cli`: the command line as typed); PortRefused when it cannot be. A port
    somebody had for a moment only (another check like this one, a program that was just ending) is asked for again."""
    for looks in range(TAKEN_LOOKS, -1, -1):
        try:
            return check_listener(host, port, f"--{key}")
        except OSError as e:
            taken = (getattr(e, "winerror", None) or e.errno) in (errno.EADDRINUSE, WSAEADDRINUSE, errno.EACCES, WSAEACCES)
            if not looks or not taken or holder(host, port):
                raise refusal(a, cli, key, host, port, e) from None
        time.sleep(TAKEN_PAUSE)
