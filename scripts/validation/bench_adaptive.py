"""
Fixed vs adaptive per-device read concurrency on a real folder (read-only, Windows cache bypassed).

    python scripts/validation/bench_adaptive.py <folder> [--seconds 45] [--workload bulk] [--min-mb 0.5 --max-mb 16]

Reads whole files through DeviceScheduler exactly like the scan does (one slot per file), first with the
fixed cap of the device's kind, then with AdaptiveCap, each run on its own never-read-in-this-run files.
Prints aggregates only (MB/s, files/s, cap trajectory), never file names.
"""

import argparse
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_concurrency import _read_unbuffered, collect  # noqa: E402
from dupeclean.core import io_scheduler as ios  # noqa: E402
from dupeclean.core.scanner import get_storage_kind  # noqa: E402

_MB = 1024 * 1024


def run(files, workload, adaptive, seconds, threads=32):
    cap_of = lambda kind: ios.device_read_cap(kind, workload)  # noqa: E731
    sched = ios.DeviceScheduler.build(files, cap_of, path_of=lambda f: f[0],
                                      workload=workload if adaptive else None)
    deadline = time.perf_counter() + seconds
    moved = [0, 0]
    lock = threading.Lock()

    def stop():
        return time.perf_counter() >= deadline

    def worker():
        while True:
            got = sched.next(stop)
            if got is None:
                return
            (path, size), dev = got
            n = None
            try:
                n = _read_unbuffered(path, 0, size)
            except OSError:
                pass
            finally:
                sched.done(dev, n if n else None)
            if n:
                with lock:
                    moved[0] += min(n, size)
                    moved[1] += 1

    t0 = time.perf_counter()
    ts = [threading.Thread(target=worker, daemon=True) for _ in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    wall = time.perf_counter() - t0
    g = sched.groups[0]
    traj = ""
    if g.adapt is not None:
        caps, last = [], None
        for _t, c, _r in g.adapt.history:
            if c != last:
                caps.append(str(c))
                last = c
        traj = "  caps measured: " + " -> ".join(caps) + f"  (now {g.cap})"
    return moved[0] / _MB / wall, moved[1] / wall, traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--seconds", type=float, default=45.0)
    ap.add_argument("--workload", default="bulk", choices=["bulk", "stream"])
    ap.add_argument("--min-mb", type=float, default=0.5)
    ap.add_argument("--max-mb", type=float, default=16.0)
    ap.add_argument("--limit", type=int, default=12000)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--skip", type=int, default=0, help="skip the first N files (already read by earlier runs)")
    args = ap.parse_args()

    files = [f for f in collect(args.folder, int(args.min_mb * _MB), args.limit, 120.0) if f[1] <= args.max_mb * _MB]
    files.sort()
    files = files[args.skip:]
    kind = get_storage_kind(Path(args.folder))
    print(f"{len(files)} files, avg {sum(f[1] for f in files) / max(1, len(files)) / _MB:.1f} MB, kind={kind}, "
          f"fixed cap={ios.device_read_cap(kind, args.workload)}", flush=True)
    # Each round takes its own region of the folder; the two modes get its even / odd files, so both see
    # the same mix of folders and sizes. Which mode runs first alternates between rounds (NAS caches and
    # read-ahead may favour the second run).
    step = len(files) // args.rounds
    for r in range(args.rounds):
        region = files[r * step:(r + 1) * step]
        order = [False, True] if r % 2 == 0 else [True, False]
        for i, adaptive in enumerate(order):
            batch = region[i::2]
            mbps, fps, traj = run(batch, args.workload, adaptive, args.seconds)
            label = "adaptive" if adaptive else "fixed   "
            print(f"  round {r + 1} {label}: {mbps:6.1f} MB/s  {fps:6.1f} files/s{traj}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
