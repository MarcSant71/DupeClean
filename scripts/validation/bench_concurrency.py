"""
Read throughput of one storage device vs. the number of simultaneous reads (read-only).

    python scripts/validation/bench_concurrency.py <folder> [--chunk-mb 2.5] [--files-per-step 40]

Patterns: "chunk" reads 2.5 MB from the middle of each file; "whole" reads entire files in 2 MB blocks
(photo decoding, exact-mode full hash). Order: files sorted by path, like DupeClean's per-device
scheduler ("dir"), or shuffled ("random"). Reads use FILE_FLAG_NO_BUFFERING, so the Windows file cache
is bypassed and files read earlier (even by a scan) still measure the disk itself.
"""

import argparse
import ctypes
from ctypes import wintypes
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

_MB = 1024 * 1024

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.CreateFileW.restype = wintypes.HANDLE
_k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                             wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
_k32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                          ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
_k32.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong, ctypes.c_void_p, wintypes.DWORD]
_k32.VirtualAlloc.restype = ctypes.c_void_p
_k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
_INVALID = wintypes.HANDLE(-1).value
_BLOCK = 2 * _MB
_tls = threading.local()


def _read_unbuffered(path: str, offset: int, length: int) -> int:
    """Read [offset, offset+length) bypassing the Windows cache (sector-aligned, 2 MB requests)."""
    buf = getattr(_tls, "buf", None)
    if buf is None:
        buf = _tls.buf = _k32.VirtualAlloc(None, _BLOCK, 0x3000, 0x04)
    h = _k32.CreateFileW(path, 0x80000000, 0x1, None, 3, 0x20000000, None)  # GENERIC_READ, NO_BUFFERING
    if h == _INVALID:
        raise OSError(ctypes.get_last_error(), path)
    try:
        offset -= offset % 4096
        _k32.SetFilePointerEx(h, offset, None, 0)
        got, n = 0, wintypes.DWORD()
        while got < length:
            if not _k32.ReadFile(h, buf, _BLOCK, ctypes.byref(n), None) or n.value == 0:
                break
            got += n.value
        return got
    finally:
        _k32.CloseHandle(h)


def collect(folder: str, min_size: int, limit: int, time_budget: float):
    out, stack, t0 = [], [folder], time.perf_counter()
    while stack and len(out) < limit and time.perf_counter() - t0 < time_budget:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    if e.is_dir(follow_symlinks=False):
                        stack.append(e.path)
                    elif e.is_file(follow_symlinks=False):
                        sz = e.stat(follow_symlinks=False).st_size
                        if sz >= min_size:
                            out.append((e.path, sz))
        except OSError:
            pass
    return out


def run_step(files, threads, chunk, pattern):
    lat, lock = [], threading.Lock()

    def job(item):
        path, size = item
        t = time.perf_counter()
        if pattern == "chunk":
            n = _read_unbuffered(path, max(0, size // 2 - chunk // 2), chunk)
        else:
            n = _read_unbuffered(path, 0, size)
        with lock:
            lat.append(time.perf_counter() - t)
        return n

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        total = sum(pool.map(job, files))
    wall = time.perf_counter() - t0
    lat.sort()
    return total / _MB / wall, lat[len(lat) // 2] * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--pattern", choices=["chunk", "whole"], default="chunk")
    ap.add_argument("--order", choices=["dir", "random"], default="dir")
    ap.add_argument("--chunk-mb", type=float, default=2.5)
    ap.add_argument("--files-per-step", type=int, default=40)
    ap.add_argument("--min-mb", type=float, default=8)
    ap.add_argument("--max-mb", type=float, default=0, help="skip files larger than this")
    ap.add_argument("--threads", default="1,2,4,6,8,12,16")
    ap.add_argument("--passes", type=int, default=2)
    args = ap.parse_args()

    steps = [int(x) for x in args.threads.split(",")]
    need = len(steps) * args.passes * args.files_per_step
    files = collect(args.folder, int(args.min_mb * _MB), need * 3, 60.0)
    if args.max_mb:
        files = [f for f in files if f[1] <= args.max_mb * _MB]
    files.sort()
    if args.order == "random":
        random.seed(7)
        random.shuffle(files)
    if len(files) < need:
        print(f"only {len(files)} files >= {args.min_mb} MB found, need {need}")
        return 1
    chunk = int(args.chunk_mb * _MB)
    mb = sum(f[1] for f in files[:need]) / len(files[:need]) / _MB
    print(f"{args.folder}: pattern={args.pattern}, order={args.order}, {args.files_per_step} files/step, avg {mb:.1f} MB/file", flush=True)
    pos = 0
    for p in range(args.passes):
        order = steps if p % 2 == 0 else steps[::-1]
        for n in order:
            batch = files[pos:pos + args.files_per_step]
            pos += args.files_per_step
            if args.order == "dir":
                batch.sort()
            mbps, med_ms = run_step(batch, n, chunk, args.pattern)
            print(f"  pass {p + 1}  threads {n:>2}: {mbps:7.1f} MB/s   median {med_ms:7.1f} ms/file", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
