"""The display while an engine starts or ends (Windows on Arm: laptops whose GPU shares the memory with the CPU).

With the display off, the driver moves GPU memory out to RAM and the page file; on an RTX Spark laptop that has ended in
blue screens, on the way down and when the display came back. The engine therefore asks Windows to keep the display on, but
only from the moment its model is loaded, and its request goes before its GPU memory is freed. The server covers both ends:
`display_hold` for a model that is loading, or that `idle-unload` ends because nobody was there, when Windows may turn the
display off as soon as it is allowed to; `display_on_first` for a request that arrives while the display is off already.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import platform
import struct
import threading
import time
import uuid

SHARED_MEMORY_WINDOWS = os.name == "nt" and platform.machine().upper() == "ARM64"
LINGER_S = 10.0             # past an engine's end: the driver gives an ended process's GPU memory back shortly after it
WAKE_WAIT_S = 10.0          # how long a load waits for the display to come on
SETTLE_S = 4.0              # and then for the driver
CONSOLE_DISPLAY_STATE = uuid.UUID("6fe69556-704a-47a0-8f24-c28d936fda47")      # GUID_CONSOLE_DISPLAY_STATE


def display_request(reason: str = "Emerald is loading or unloading a model"):
    """Ask Windows to keep the system and the display on; the call that takes it back, or None when there is none."""
    if not SHARED_MEMORY_WINDOWS:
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


def display_is_off(wait_s: float = 1.0) -> bool:
    """Whether the display is off now. Windows answers a registration for its display notices with the present state."""
    if not SHARED_MEMORY_WINDOWS:
        return False
    said, state = threading.Event(), []

    @ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p)
    def told(_context, _kind, setting):                 # POWERBROADCAST_SETTING: a GUID, a length, the value
        if setting:
            state.append(struct.unpack("<I", ctypes.string_at(setting, 24)[20:])[0])
            said.set()
        return 0

    class Subscribe(ctypes.Structure):                  # DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS
        _fields_ = [("callback", type(told)), ("context", ctypes.c_void_p)]
    try:
        p, handle, how = ctypes.WinDLL("powrprof"), ctypes.c_void_p(), Subscribe(told, None)
        p.PowerSettingUnregisterNotification.argtypes = (ctypes.c_void_p,)
        if p.PowerSettingRegisterNotification(CONSOLE_DISPLAY_STATE.bytes_le, 2, ctypes.byref(how), ctypes.byref(handle)):
            return False
        said.wait(wait_s)
        p.PowerSettingUnregisterNotification(handle)
    except (OSError, AttributeError):
        return False
    return bool(state) and state[-1] == 0


def turn_display_on() -> None:
    """What a program does whose user should see the screen: Windows starts its display timer again, from on."""
    ctypes.WinDLL("kernel32").SetThreadExecutionState(ctypes.c_ulong(0x1 | 0x2))    # SYSTEM | DISPLAY, once


def display_on_first(is_off=display_is_off, turn_on=turn_display_on, sleep=time.sleep) -> None:
    """Before a load: a display that is off comes on first, while nothing is in GPU memory yet, instead of with a model
    in it. A display that stays off (a closed lid) does not stop the load."""
    if not is_off():
        return
    print("[server] the screen is off: it is turned on before the model loads", flush=True)
    turn_on()
    for _ in range(int(WAKE_WAIT_S)):
        sleep(1.0)
        if not is_off():
            sleep(SETTLE_S)
            return
    print("[server] warning: the screen stays off. The driver moves GPU memory away then, so the model can stall", flush=True)


class DisplayHold:
    """One request, shared by everything that needs it, given back `linger_s` after the last one is done with it."""

    def __init__(self, acquire=display_request, linger_s: float = LINGER_S):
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
