"""
Per-physical-device I/O scheduling (robocopy /MT-style parallelism across devices).

A scan that spans several slow devices (USB disks, NAS / iSCSI LUNs, network shares) used to walk
them one after another: total time = sum of every device's time. Independent devices do not share
bandwidth, so reading them at the same time brings total time down to roughly the slowest device.

- Files are grouped by PHYSICAL device (see scanner.get_device_key), not by drive letter.
- Each device keeps its own path-ordered queue (sequential locality) and its own concurrency cap.
- Workers pull from whichever device has a free slot, so no worker ever blocks on a saturated
  device while another device sits idle (no head-of-line blocking).
- Optional rotation: device i of k starts at i/k of its own list. Backups usually mirror the same
  folder tree, so two devices holding the same files read DIFFERENT parts first; each copy found
  later on the other device then resolves from the 8 KB content probe instead of a full read.
"""

from __future__ import annotations

import os
import threading
from collections import deque
from typing import Callable, Deque, Dict, Generic, Iterable, List, Optional, Sequence, Tuple, TypeVar

from dupeclean.core.scanner import get_device_key, get_storage_kind

T = TypeVar("T")

# Lower value = faster tier (scheduled first on ties / placed at rotation offset 0)
STORAGE_PRIORITY = {"ssd": 0, "unknown": 1, "iscsi": 2, "network": 2, "hdd": 3}

# Simultaneous reads per physical device, by workload. Measured with scripts/validation/bench_concurrency.py
# (Windows cache bypassed):
# - Mechanical / USB HDD: every extra concurrent reader costs head seeks. Whole files read in sequence
#   drop from ~155 MB/s (1 reader) to ~100 (2) and ~85 (4); scattered 2.5 MB reads are also best at 1.
# - iSCSI LUN backed by a HDD RAID: photo-size files and large files gain nothing past 2-4 readers
#   (a NAS plateaued at 4); more readers only lengthen the queue (~180 ms waits at 12-16).
# - SSD / NVMe: no seek penalty, high queue depth pays off.
# iSCSI / network / unknown cannot tell what backs them (HDD RAID or SSD), so they get a middle value.
_READ_CAPS = {
    # <= 8 KB head/tail probes: latency-bound, deeper queues help even on spinning media
    "probe": {"hdd": 4},  # iSCSI / network / unknown: 4-12 by CPU count (see device_read_cap)
    # one bulk read per file (photo decode input); decoding happens outside the device slot
    "bulk": {"hdd": 1, "iscsi": 4, "network": 4, "unknown": 4},
    # whole-file sequential streaming (exact-mode full hash)
    "stream": {"hdd": 1, "iscsi": 4, "network": 4, "unknown": 4},
    # video sampling: a few seeks per file inside a decoder process, decode time overlaps the next read
    "video": {"hdd": 2, "iscsi": 4, "network": 4, "unknown": 4},
}
_SSD_CAPS = {"probe": (4, 16, 1), "bulk": (4, 16, 1), "stream": (4, 8, 2), "video": (64, 64, 1)}


def device_read_cap(kind: str, workload: str, cpu: Optional[int] = None) -> int:
    """How many reads to keep in flight on one physical device of `kind` for `workload`."""
    if kind == "ssd":
        lo, hi, div = _SSD_CAPS[workload]
        return min(hi, max(lo, (cpu or os.cpu_count() or 4) // div))
    if workload == "probe" and kind != "hdd":
        # hide network round trips with more small reads in flight on machines that can drive them
        return min(12, max(4, (cpu or os.cpu_count() or 4) // 2))
    caps = _READ_CAPS[workload]
    return caps[kind] if kind in caps else caps["unknown"]


def _path_str(item) -> str:
    return str(getattr(item, "path", item))


class DeviceGroup(Generic[T]):
    __slots__ = ("key", "kind", "priority", "cap", "items")

    def __init__(self, key: str, kind: str, cap: int, items: List[T]):
        self.key = key
        self.kind = kind
        self.priority = STORAGE_PRIORITY.get(kind, 1)
        self.cap = max(1, int(cap))
        self.items = items


def group_by_device(
    items: Iterable[T],
    cap_for_kind: Callable[[str], int],
    rotate: bool = False,
    path_of: Callable[[T], str] = _path_str,
) -> List[DeviceGroup[T]]:
    """Split items into per-device, path-sorted lists ordered fastest tier first (stable on device key)."""
    by_key: Dict[str, List[Tuple[str, T]]] = {}
    kind_of_key: Dict[str, str] = {}
    drive_key_cache: Dict[str, str] = {}
    for it in items:
        p = path_of(it)
        drv = os.path.splitdrive(p)[0].upper()
        key = drive_key_cache.get(drv)
        if key is None:
            key = get_device_key(p)
            drive_key_cache[drv] = key
            if key not in kind_of_key:
                kind_of_key[key] = get_storage_kind(p)
        by_key.setdefault(key, []).append((p, it))

    groups: List[DeviceGroup[T]] = []
    for key, pairs in by_key.items():
        pairs.sort(key=lambda x: x[0])
        kind = kind_of_key.get(key, "unknown")
        groups.append(DeviceGroup(key, kind, cap_for_kind(kind), [it for _, it in pairs]))
    groups.sort(key=lambda g: (g.priority, g.key))

    if rotate and len(groups) > 1:
        k = len(groups)
        for i, g in enumerate(groups):
            off = (len(g.items) * i) // k
            if off:
                g.items = g.items[off:] + g.items[:off]
    return groups


def interleave_by_device(
    items: Iterable[T],
    rotate: bool = True,
    path_of: Callable[[T], str] = _path_str,
) -> List[T]:
    """
    Static fair interleave for pipelines that dispatch from a single ordered list (video process pool):
    one item from each device in turn, each device keeping its own path order (and rotation offset).
    """
    groups = group_by_device(items, lambda _k: 1, rotate=rotate, path_of=path_of)
    if len(groups) <= 1:
        return list(groups[0].items) if groups else []
    out: List[T] = []
    iters = [iter(g.items) for g in groups]
    active = list(range(len(iters)))
    while active:
        still = []
        for i in active:
            nxt = next(iters[i], _SENTINEL)
            if nxt is not _SENTINEL:
                out.append(nxt)
                still.append(i)
        active = still
    return out


_SENTINEL = object()


class DeviceScheduler(Generic[T]):
    """
    Thread-safe pull scheduler: next() hands out an item from the least-loaded device that still has
    both pending work and a free slot (fastest tier wins ties), blocking while every device with work
    is at its cap. done(device_key) frees the slot. next() returns None once everything was handed out
    or stop_check() turns true.
    """

    def __init__(self, groups: Sequence[DeviceGroup[T]]):
        self._groups = list(groups)
        self._queues: Dict[str, Deque[T]] = {g.key: deque(g.items) for g in self._groups}
        self._inflight: Dict[str, int] = {g.key: 0 for g in self._groups}
        self._cond = threading.Condition()
        self._remaining = sum(len(q) for q in self._queues.values())

    @classmethod
    def build(
        cls,
        items: Iterable[T],
        cap_for_kind: Callable[[str], int],
        rotate: bool = False,
        path_of: Callable[[T], str] = _path_str,
    ) -> "DeviceScheduler[T]":
        return cls(group_by_device(items, cap_for_kind, rotate=rotate, path_of=path_of))

    @property
    def groups(self) -> List[DeviceGroup[T]]:
        return self._groups

    @property
    def total_slots(self) -> int:
        return sum(g.cap for g in self._groups)

    @property
    def max_cap(self) -> int:
        return max((g.cap for g in self._groups), default=1)

    def suggested_workers(self, ceiling: int) -> int:
        """Enough threads to fill every device's slots at once, bounded by `ceiling` and the item count."""
        n_items = sum(len(g.items) for g in self._groups)
        return max(1, min(n_items, max(self.max_cap, min(self.total_slots, ceiling))))

    def _pick(self) -> Optional[DeviceGroup[T]]:
        best = None
        best_load = 2.0
        for g in self._groups:
            if not self._queues[g.key]:
                continue
            used = self._inflight[g.key]
            if used >= g.cap:
                continue
            load = used / g.cap
            if load < best_load:  # groups are pre-sorted fastest tier first -> ties keep the faster device
                best, best_load = g, load
        return best

    def next(self, stop_check: Optional[Callable[[], bool]] = None, poll_s: float = 0.05) -> Optional[Tuple[T, str]]:
        with self._cond:
            while True:
                if stop_check is not None and stop_check():
                    return None
                if self._remaining <= 0:
                    return None
                g = self._pick()
                if g is not None:
                    item = self._queues[g.key].popleft()
                    self._inflight[g.key] += 1
                    self._remaining -= 1
                    return item, g.key
                self._cond.wait(timeout=poll_s)

    def try_next(self) -> Optional[Tuple[T, str]]:
        """Non-blocking next(): None when nothing is left or every device with work is at its cap."""
        with self._cond:
            if self._remaining <= 0:
                return None
            g = self._pick()
            if g is None:
                return None
            item = self._queues[g.key].popleft()
            self._inflight[g.key] += 1
            self._remaining -= 1
            return item, g.key

    def acquire(self, device_key: str) -> None:
        """Count an item handed out outside the queues (e.g. a retry) against its device, past the cap."""
        with self._cond:
            self._inflight[device_key] = self._inflight.get(device_key, 0) + 1

    @property
    def remaining(self) -> int:
        return self._remaining

    def drain(self) -> List[T]:
        """Remove and return every item not handed out yet (device order, fastest tier first)."""
        with self._cond:
            out: List[T] = []
            for g in self._groups:
                out.extend(self._queues[g.key])
                self._queues[g.key].clear()
            self._remaining = 0
            self._cond.notify_all()
            return out

    def done(self, device_key: str) -> None:
        with self._cond:
            if self._inflight.get(device_key, 0) > 0:
                self._inflight[device_key] -= 1
            self._cond.notify()

    def close(self) -> None:
        """Drop all pending work and wake every waiter (cancellation)."""
        with self._cond:
            for q in self._queues.values():
                q.clear()
            self._remaining = 0
            self._cond.notify_all()
