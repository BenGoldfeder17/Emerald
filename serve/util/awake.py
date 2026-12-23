"""Keeps the display on while an engine starts or ends (Windows).

With the display off, the driver moves GPU memory out to RAM and the page file; on an RTX Spark laptop that has ended in
blue screens. The engine therefore asks Windows to keep the display on, but only from the moment its model is loaded, and
its request goes before its GPU memory is freed. `display_hold` covers both ends from the server: a model loaded by a
request after a long pause, and a model unloaded because nobody was there (`idle-unload`), when Windows may turn the
display off as soon as it is allowed to.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import threading

WINDOWS = os.name == "nt"
LINGER_S = 10.0             # past an engine's end: the driver gives an ended process's GPU memory back shortly after it


def windows_display_request(reason: str = "Emerald is loading or unloading a model"):
    """Ask Windows to keep the system and the display on; the call that takes it back, or None when refused."""
    if not WINDOWS:
        return None

    class ReasonContext(ctypes.Structure):              # REASON_CONTEXT with a simple string; its union is 3 words long
        _fields_ = [("version", ctypes.c_ulong), ("flags", ctypes.c_ulong), ("reason", ctypes.c_wchar_p),
                    ("rest", ctypes.c_void_p * 2)]
    try:
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.PowerCreateRequest.restype = ctypes.c_void_p
        k.PowerCreateRequest.argtypes = (ctypes.c_void_p,)
        k.PowerSetRequest.argtypes = (ctypes.c_void_p, ctypes.c_int)
        k.PowerClearRequest.argtypes = (ctypes.c_void_p, ctypes.c_int)
        k.PowerClearRequest.argtypes = (ctypes.c_void_p, ctypes.c_int)
        k.CloseHandle.argtypes = (ctypes.c_void_p,)
        handle = k.PowerCreateRequest(ctypes.byref(ReasonContext(0, 1, reason)))
    except (OSError, AttributeError):
        return None
    if handle is None or handle == ctypes.c_void_p(-1).value:
        return None
    if not (k.PowerSetRequest(handle, 1) and k.PowerSetRequest(handle, 0)):     # SystemRequired, DisplayRequired
        k.CloseHandle(handle)
        return None

    def give_back() -> None:
        k.PowerClearRequest(handle, 0)
        k.PowerClearRequest(handle, 1)
        k.CloseHandle(handle)
    return give_back


class DisplayHold:
    """One request, shared by everything that needs it, given back `linger_s` after the last one is done with it."""

    def __init__(self, acquire=windows_display_request, linger_s: float = LINGER_S):
        self._acquire, self._linger_s = acquire, linger_s
        self._lock = threading.Lock()
        self._holders = 0
        self._turn = 0                  # counts the holds: a linger that a later one overtook releases nothing
        self._release = None

    @contextlib.contextmanager
    def held(self):
        with self._lock:
            self._holders += 1
            self._turn += 1
            if self._release is None:
                self._release = self._acquire()
        try:
            yield
        finally:
            with self._lock:
                self._holders -= 1
                last = self._holders == 0 and self._release is not None
                turn = self._turn
            if last:
                timer = threading.Timer(self._linger_s, self._let_go, (turn,))
                timer.daemon = True
                timer.start()

    def _let_go(self, turn: int) -> None:
        with self._lock:
            if self._holders or turn != self._turn:
                return
            release, self._release = self._release, None
        if release is not None:
            release()


display_hold = DisplayHold()
