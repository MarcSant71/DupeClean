"""
Measure how many bytes each scan phase reads, headless (no GUI), for one scan mode.

    python scripts/validation/bench_disk_reads.py --mode images --db <scratch.sqlite> <folder> [<folder> ...]

Uses its own cache database (--db), so the app's real cache is never touched. Run it twice with the
same --db to see a first scan (empty cache) and a rescan (warm cache). Bytes come from Windows process
I/O accounting (core.io_stats), which counts reads served from the Windows file cache too: the figure
is what the scan asks of the disk, independent of how much RAM the machine has.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dupeclean.core.cache import CacheManager  # noqa: E402
from dupeclean.core.io_stats import ProcessReadMeter  # noqa: E402
from dupeclean.core.models import ScanMode, ScanPath  # noqa: E402
from dupeclean.core.scanner import crawl_directories  # noqa: E402

_MB = 1024 * 1024


class Phases:
    def __init__(self) -> None:
        self.meter = ProcessReadMeter()
        self.rows = []
        self._t0 = time.perf_counter()

    def run(self, name, fn):
        b0 = self.meter.total_read_bytes(now=float("inf")) or 0
        t0 = time.perf_counter()
        print(f"[{time.perf_counter() - self._t0:7.1f}s] {name}...", flush=True)
        out = fn()
        dt = time.perf_counter() - t0
        b1 = self.meter.total_read_bytes(now=float("inf")) or 0
        self.rows.append((name, dt, b1 - b0))
        print(f"[{time.perf_counter() - self._t0:7.1f}s] {name}: {dt:.1f}s, {(b1 - b0) / _MB:,.1f} MB read", flush=True)
        return out

    def report(self) -> None:
        print("\nphase            seconds   MB read")
        for name, dt, nb in self.rows:
            print(f"{name:<15} {dt:8.1f} {nb / _MB:9.1f}")
        print(f"{'TOTAL':<15} {sum(r[1] for r in self.rows):8.1f} {sum(r[2] for r in self.rows) / _MB:9.1f}")


def _progress(every: float = 5.0):
    last = [0.0]

    def cb(msg, cur, tot, *_):
        now = time.perf_counter()
        if now - last[0] >= every:
            last[0] = now
            print(f"    {msg} ({cur:,}/{tot:,})", flush=True)

    return cb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--mode", choices=["exact", "images", "videos"], default="images")
    ap.add_argument("--db", required=True, help="scratch cache database (created if missing)")
    ap.add_argument("--threshold", type=float, default=0.90)
    args = ap.parse_args()

    mode = {"exact": ScanMode.EXACT, "images": ScanMode.IMAGES, "videos": ScanMode.VIDEOS}[args.mode]
    cache = CacheManager(db_path=Path(args.db))
    ph = Phases()

    records = ph.run("crawl", lambda: crawl_directories(
        scan_paths=[ScanPath(path=Path(f)) for f in args.folders], excluded_paths=[], mode=mode,
    ))
    print(f"    {len(records):,} files, {sum(r.size for r in records) / _MB:,.1f} MB on disk")

    if mode == ScanMode.EXACT:
        from dupeclean.core.hasher_exact import find_exact_duplicates
        groups = ph.run("exact", lambda: find_exact_duplicates(records, progress_callback=_progress(), cache_manager=cache))
    else:
        import torch
        from dupeclean.core.matcher import cluster_by_similarity
        if mode == ScanMode.IMAGES:
            from dupeclean.core.hasher_image import extract_image_embeddings
            valid, emb = ph.run("embed", lambda: extract_image_embeddings(
                records, batch_size=256, progress_callback=_progress(), cache_manager=cache))
        else:
            from dupeclean.core.hasher_video import extract_video_embeddings
            valid, emb = ph.run("embed", lambda: extract_video_embeddings(
                records, progress_callback=_progress(), cache_manager=cache))
        groups = ph.run("cluster", lambda: cluster_by_similarity(
            records=valid, embeddings=emb, similarity_threshold=args.threshold, mode=mode))
        if mode == ScanMode.IMAGES:
            from dupeclean.core.pixel_verify import IDENTICAL_ONLY_THRESHOLD, verify_identical_groups
            n_files = sum(len(g.files) for g in groups)
            n_bytes = sum(f.size for g in groups for f in g.files)
            print(f"    {len(groups):,} groups, {n_files:,} files, {n_bytes / _MB:,.1f} MB in groups")
            groups = ph.run("verify", lambda: verify_identical_groups(
                groups, progress_callback=_progress(),
                identical_only=args.threshold >= IDENTICAL_ONLY_THRESHOLD - 1e-9,
                cache_manager=cache,
            ))
        del emb
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    n100 = sum(1 for g in groups if g.similarity >= 0.9999)
    print(f"    result: {len(groups):,} groups ({n100:,} at 100%), {sum(len(g.files) for g in groups):,} files")
    ph.report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
