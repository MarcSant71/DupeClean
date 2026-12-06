"""
Real read throughput of the scan: bytes actually read by this process AND its child processes
(isolated video decoder workers), from Windows I/O accounting (GetProcessIoCounters).

Measuring at the OS level makes the MB/s figure identical for every scan mode and stage without
touching any pipeline, and it reflects what was really read (an 8 KB partial hash counts 8 KB, not the
file size), the same quantity Task Manager reports per process. Reads served from the Windows file
cache count too: they are bytes the scan consumed.
"""

from __future__ import annotations

import ctypes
import os
import time
from typing import Dict, Optional, Set, Tuple

_REFRESH_CHILDREN_S = 2.0


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", ctypes.c_ulong),
        ("cntUsage", ctypes.c_ulong),
        ("th32ProcessID", ctypes.c_ulong),
        ("th32DefaultHeapID", ctypes.c_void_p),
        ("th32ModuleID", ctypes.c_ulong),
        ("cntThreads", ctypes.c_ulong),
        ("th32ParentProcessID", ctypes.c_ulong),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", ctypes.c_ulong),
        ("szExeFile", ctypes.c_wchar * 260),
    ]


class ProcessReadMeter:
    """
    Monotonic total of bytes read by this process and all of its descendants.
    Children that exit keep their last reading, so the total never goes backwards.
    Returns None where per-process I/O accounting is unavailable (non-Windows).
    """

    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _TH32CS_SNAPPROCESS = 0x00000002

    def __init__(self) -> None:
        self._ok = os.name == "nt"
        self._root_pid = os.getpid()
        self._children: Set[int] = set()
        self._children_at = 0.0
        self._last: Dict[Tuple[int, int], int] = {}  # (pid, creation time) -> last ReadTransferCount
        if self._ok:
            try:
                self._k32 = ctypes.windll.kernel32
                self._k32.OpenProcess.restype = ctypes.c_void_p
                self._k32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
            except Exception:
                self._ok = False

    def _descendants(self) -> Set[int]:
        k32 = self._k32
        snap = k32.CreateToolhelp32Snapshot(self._TH32CS_SNAPPROCESS, 0)
        if not snap or snap == ctypes.c_void_p(-1).value:
            return set()
        parent_of: Dict[int, int] = {}
        try:
            entry = _PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(entry)
            ok = k32.Process32FirstW(ctypes.c_void_p(snap), ctypes.byref(entry))
            while ok:
                parent_of[entry.th32ProcessID] = entry.th32ParentProcessID
                ok = k32.Process32NextW(ctypes.c_void_p(snap), ctypes.byref(entry))
        finally:
            k32.CloseHandle(ctypes.c_void_p(snap))
        found: Set[int] = set()
        frontier = {self._root_pid}
        while frontier:
            nxt = {pid for pid, ppid in parent_of.items() if ppid in frontier and pid not in found and pid != self._root_pid}
            found |= nxt
            frontier = nxt
        return found

    def _read_bytes(self, pid: int) -> Optional[Tuple[Tuple[int, int], int]]:
        k32 = self._k32
        h = k32.OpenProcess(self._PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not h:
            return None
        try:
            io = _IO_COUNTERS()
            if not k32.GetProcessIoCounters(ctypes.c_void_p(h), ctypes.byref(io)):
                return None
            created, ex, ke, us = (ctypes.c_ulonglong() for _ in range(4))
            k32.GetProcessTimes(ctypes.c_void_p(h), ctypes.byref(created), ctypes.byref(ex), ctypes.byref(ke), ctypes.byref(us))
            return (pid, created.value), int(io.ReadTransferCount)
        finally:
            k32.CloseHandle(ctypes.c_void_p(h))

    def total_read_bytes(self, now: Optional[float] = None) -> Optional[int]:
        if not self._ok:
            return None
        try:
            t = time.monotonic() if now is None else now
            if t - self._children_at >= _REFRESH_CHILDREN_S:
                self._children = self._descendants()
                self._children_at = t
            for pid in (self._root_pid, *self._children):
                res = self._read_bytes(pid)
                if res is not None:
                    key, val = res
                    if val >= self._last.get(key, 0):
                        self._last[key] = val
            return sum(self._last.values())
        except Exception:
            return None
