"""
One running DupeClean per data folder.

Two instances on the same database would overwrite each other's settings and undo log, make each other
wait or fail while the database is cleared, compacted or upgraded, and compete for the GPU. From two
computers on a shared folder it is worse: SQLite's WAL mode does not support that and can corrupt it.

The lock is data/instance.lock kept open for writing without sharing write access. Windows releases it
when the process ends for any reason (a crash included), so a leftover file never blocks a start, and a
file server applies the same rule to other computers. Copies of DupeClean in different folders have
different databases and can run side by side.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

LOCK_FILE_NAME = "instance.lock"
WINDOW_TITLE_PREFIX = "DupeClean"

_ERROR_SHARING_VIOLATION = 32
_held: list = []  # keeps the handle for the life of the process


def app_base_dir() -> Path:
    """Folder that holds data/: next to the exe, or the project root when running from source."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent
    return Path(__file__).resolve().parent.parent.parent


def _host() -> str:
    return os.environ.get("COMPUTERNAME", "")


def _kernel32():
    import ctypes
    from ctypes import wintypes

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    k.CreateFileW.restype = wintypes.HANDLE
    k.WriteFile.argtypes = [
        wintypes.HANDLE, wintypes.LPCVOID, wintypes.DWORD, wintypes.LPVOID, wintypes.LPVOID,
    ]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    return k


def try_acquire(data_dir: Path) -> bool:
    """
    Take the lock and keep it until the process ends. False only when another instance holds it: any
    other failure (e.g. a read-only folder) lets the start go on, where the database reports it.
    """
    if os.name != "nt":
        return True
    import ctypes
    from ctypes import wintypes

    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        k = _kernel32()
        generic_write, share_read, create_always, normal = 0x40000000, 0x1, 2, 0x80
        handle = k.CreateFileW(
            str(data_dir / LOCK_FILE_NAME), generic_write, share_read, None, create_always, normal, None
        )
        if handle == wintypes.HANDLE(-1).value:
            return ctypes.get_last_error() != _ERROR_SHARING_VIOLATION
        _held.append(handle)
        owner = f"{os.getpid()}\n{_host()}".encode("utf-8")
        k.WriteFile(handle, owner, len(owner), ctypes.byref(wintypes.DWORD()), None)
    except Exception:
        pass
    return True


def release() -> None:
    """Drop the lock early (normally Windows does it when the process ends)."""
    while _held:
        _kernel32().CloseHandle(_held.pop())


def read_owner(data_dir: Path) -> Tuple[Optional[int], str]:
    """(process id, computer name) of the instance holding the lock; (None, "") if unreadable."""
    try:
        pid, _, host = (data_dir / LOCK_FILE_NAME).read_text(encoding="utf-8").partition("\n")
        return int(pid), host
    except (OSError, ValueError):
        return None, ""


def activate_window_of(pid: int) -> bool:
    """Bring the DupeClean window of that process to the front (restored if minimized)."""
    import ctypes
    from ctypes import wintypes

    u = ctypes.WinDLL("user32")
    u.GetLastActivePopup.argtypes = [wintypes.HWND]
    u.GetLastActivePopup.restype = wintypes.HWND
    for fn in (u.IsWindowVisible, u.IsIconic, u.SetForegroundWindow):
        fn.argtypes = [wintypes.HWND]
    u.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    u.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    u.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _each(hwnd, _lparam):
        owner = wintypes.DWORD()
        u.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and u.IsWindowVisible(hwnd):
            title = ctypes.create_unicode_buffer(64)
            u.GetWindowTextW(hwnd, title, 64)
            if title.value.startswith(WINDOW_TITLE_PREFIX):
                found.append(hwnd)
        return True

    u.EnumWindows(_each, 0)
    if not found:
        return False
    hwnd = found[0]
    if u.IsIconic(hwnd):
        u.ShowWindow(hwnd, 9)  # SW_RESTORE
    u.SetForegroundWindow(u.GetLastActivePopup(hwnd) or hwnd)  # an open dialog goes first
    return True


def acquire_or_activate(data_dir: Path, wait_seconds: float = 10.0) -> Tuple[str, str]:
    """
    ("acquired", "") when this instance may start; ("activated", "") when the running one was brought to
    the front; ("busy", computer) when it could not be shown. Waits a little when the other instance has
    no window: it is still starting, or closing and about to release the lock.
    """
    deadline = time.monotonic() + wait_seconds
    while True:
        if try_acquire(data_dir):
            return "acquired", ""
        pid, host = read_owner(data_dir)
        if pid is not None and host != _host():
            return "busy", host
        if pid is not None and activate_window_of(pid):
            return "activated", ""
        if time.monotonic() >= deadline:
            return "busy", ""
        time.sleep(0.2)
