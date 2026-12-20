"""
High-Performance Exact (Bit-for-Bit) Deduplicator with xxHash64 and Optimized I/O.
3-stage algorithm optimized for high throughput (NVMe, SSD, mechanical HDDs, and network/iSCSI storage):
1. Size grouping (unique sizes are discarded in memory without touching disk).
2. Composite Head 4KB + Tail 4KB signature for files > 256KB, with a direct fast-path for small/medium files (<= 256KB)
   and directory-locality sorting to prevent head thrashing on mechanical HDDs.
3. Full parallel streaming hash with 4 MB buffers, balanced concurrency, and atomic cancellation.
"""

import os
import queue
import threading
import time
from collections import defaultdict
from typing import List, Callable, Optional, Tuple
import xxhash
from dupeclean.core.models import FileRecord, DuplicateGroup, ScanMode, format_size
from dupeclean.core.cache import CacheManager, normalize_file_id, normalize_volume_id
from dupeclean.core.error_logger import log_file_error
from dupeclean.core.scanner import get_volume_capabilities
from dupeclean.core.io_scheduler import DeviceScheduler, device_read_cap


def _open_sequential_unbuffered(path):
    """Open file unbuffered with Windows O_SEQUENTIAL hint for maximum sequential read-ahead."""
    o_seq = getattr(os, "O_SEQUENTIAL", 0)
    o_bin = getattr(os, "O_BINARY", 0)
    if o_seq:
        try:
            fd = os.open(str(path), os.O_RDONLY | o_bin | o_seq)
            return os.fdopen(fd, "rb", buffering=0)
        except OSError:
            pass
    return open(path, "rb", buffering=0)


def _drive_worker_cap(kind: str, stage: str, cpu: int) -> int:
    """Per-device concurrency: 8 KB head/tail probes ("header") or whole-file streaming ("deep")."""
    return device_read_cap(kind, "probe" if stage == "header" else "stream", cpu)


_MAX_IO_THREADS = 64  # ceiling across all devices together (I/O-bound threads, GIL released in read/hash)


def _capture_fstat_ids(f, rec: FileRecord) -> None:
    """Capture (volume_id, file_id) from the already-open handle via os.fstat on NTFS/ReFS volumes (zero extra CreateFile)."""
    if rec.volume_id > 0 and rec.file_id > 0:
        return
    _, supports_fid = get_volume_capabilities(rec.path)
    if not supports_fid:
        return
    try:
        st = os.fstat(f.fileno())
        rec.volume_id = normalize_volume_id(getattr(st, "st_dev", 0))
        rec.file_id = normalize_file_id(getattr(st, "st_ino", 0))
    except OSError:
        pass

# Size threshold for small/medium files (read in full in a single pass in Stage 2 via fast-path)
PREHASH_CHUNK = 4096  # 4 KB (head 4 KB + tail 4 KB for files > 256 KB)
FAST_PATH_SIZE = 256 * 1024  # 256 KB (avoids opening/reading small photos and documents twice)

# Streaming read buffer (2 MB reduces ReadFile syscalls 4x on multi-GB files at ~16 MB total RAM across 8 workers)
STREAM_BUFFER_SIZE = 2 * 1024 * 1024


def _read_signature(args: Tuple[FileRecord, Optional[Callable[[], bool]]]) -> Optional[Tuple[FileRecord, str, bool]]:
    """
    Compute the initial file hash with atomic cancellation support:
    - Files <= 256 KB: read the entire content at once and compute the full hash (is_full=True).
    - Files > 256 KB: read the first 4 KB and last 4 KB (Head + Tail) (is_full=False),
      discarding 99.9% of false positives before full streaming in Stage 3.
    Returns (rec, hash_value, is_full), or None on an I/O error or cancellation.
    """
    rec, stop_check = args
    if stop_check and stop_check():
        return None
    try:
        with open(rec.path, "rb") as f:
            _capture_fstat_ids(f, rec)
            if rec.size <= FAST_PATH_SIZE:
                data = f.read(FAST_PATH_SIZE)
                if stop_check and stop_check():
                    return None
                h = xxhash.xxh64(data).hexdigest()
                return rec, h, True
            else:
                head = f.read(PREHASH_CHUNK)
                if stop_check and stop_check():
                    return None
                try:
                    f.seek(-PREHASH_CHUNK, os.SEEK_END)
                    tail = f.read(PREHASH_CHUNK)
                except OSError:
                    tail = b""
                if stop_check and stop_check():
                    return None
                hasher = xxhash.xxh64()
                hasher.update(head)
                if tail:
                    hasher.update(tail)
                h = hasher.hexdigest()
                return rec, h, False
    except (OSError, PermissionError) as exc:
        log_file_error("EXACT", "READ", rec.path, f"{type(exc).__name__}: {exc}")
        return None


# Alias kept for internal backward compatibility
_read_header_hash = _read_signature


def _compute_full_hash_worker(
    rec: FileRecord,
    mv: bytearray,
    stop_check: Optional[Callable[[], bool]]
) -> Optional[Tuple[FileRecord, str]]:
    """Compute the full xxHash64 hash with zero buffer allocation overhead."""
    if stop_check and stop_check():
        return None
    try:
        hasher = xxhash.xxh64()
        buf_len = len(mv)
        with _open_sequential_unbuffered(rec.path) as f:
            _capture_fstat_ids(f, rec)
            while True:
                if stop_check and stop_check():
                    return None
                n = f.readinto(mv)
                if not n:
                    break
                if n < buf_len:
                    hasher.update(memoryview(mv)[:n])
                else:
                    hasher.update(mv)
        if stop_check and stop_check():
            return None
        h = hasher.hexdigest()
        rec.hash_value = h
        return rec, h
    except (OSError, PermissionError) as exc:
        log_file_error("EXACT", "READ", rec.path, f"{type(exc).__name__}: {exc}")
        return None


def _emit_progress(cb: Optional[Callable], msg: str, curr: int, tot: int, stage_idx: int):
    """Call the progress callback, supporting both 3- and 4-argument signatures."""
    if not cb:
        return
    try:
        cb(msg, curr, tot, stage_idx)
    except TypeError:
        cb(msg, curr, tot)


def find_exact_duplicates(
    records: List[FileRecord],
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
    cache_manager: Optional[CacheManager] = None,
    reference_mode: bool = False,
) -> List[DuplicateGroup]:
    """
    Identify exact duplicates using multithreaded xxHash64
    with ultra-high-throughput concurrent reading, zero-lock-overhead pipeline,
    asynchronous cache persistence decoupled from I/O, and instant cancellation response.

    reference_mode: a Reference folder is being scanned, so only groups holding a reference file AND
    a normal file are shown (see filter_reference_groups). Size and partial-hash buckets that lack
    either kind are then dropped before their files are read, so no byte is read for duplicates
    that would be hidden anyway.
    """
    def _wanted(files: List[FileRecord]) -> bool:
        if len(files) < 2:
            return False
        if not reference_mode:
            return True
        has_ref = has_other = False
        for f in files:
            if f.is_reference:
                has_ref = True
            else:
                has_other = True
            if has_ref and has_other:
                return True
        return False

    cache = cache_manager or CacheManager()
    cache_writer = cache.create_batch_writer(
        "exact",
        batch_size=2048,
        max_queue=100000,
        name="AsyncExactCacheWriter",
    )

    try:
        # -------------------------------------------------------------------------
        # Stage 1: Group by size (instant discard without I/O)
        # -------------------------------------------------------------------------
        by_size = defaultdict(list)
        for rec in records:
            by_size[rec.size].append(rec)

        # Keep only sizes shared by 2 or more files
        # (Reference mode: only sizes shared by a reference file and a normal file)
        candidates_by_size = [files for size, files in by_size.items() if _wanted(files)]
        total_candidates = sum(len(f) for f in candidates_by_size)

        if total_candidates == 0 or (stop_check and stop_check()):
            return []

        # -------------------------------------------------------------------------
        # Stage 2: Composite signature (Head 4 KB + Tail 4 KB) and fast-path (<= 256 KB)
        # -------------------------------------------------------------------------
        flat_candidates = [f for grp in candidates_by_size for f in grp]
        total_candidates_bytes = sum(r.size for r in flat_candidates)
        if progress_callback:
            _emit_progress(
                progress_callback,
                f"Checking cache ({total_candidates:,} files, {format_size(total_candidates_bytes)})...",
                0,
                total_candidates * 2,
                2,
            )

        def _exact_cache_cb(msg: str, curr: int, tot: int):
            if progress_callback:
                # Reserve 0% -> 50% of Stage 2 for cache lookup, preventing premature 100% and regression
                _emit_progress(progress_callback, msg, curr, tot * 2, 2)

        cached_exact = cache.get_exact_cache(
            flat_candidates,
            progress_callback=_exact_cache_cb if progress_callback else None,
            stop_check=stop_check
        )
        if stop_check and stop_check():
            return []

        by_full_hash = defaultdict(list)
        by_header_hash = defaultdict(list)
        to_header_check: List[FileRecord] = []

        # Strict separation: files <= FAST_PATH_SIZE never enter by_header_hash (resolved in Stage 2)
        for rec in flat_candidates:
            p_key = str(rec.path)
            cached_data = cached_exact.get(p_key)
            if rec.size <= FAST_PATH_SIZE:
                if cached_data and cached_data[1]:
                    rec.hash_value = cached_data[1]
                    by_full_hash[(rec.size, cached_data[1])].append(rec)
                else:
                    to_header_check.append(rec)
            else:
                if cached_data and cached_data[0]:
                    by_header_hash[(rec.size, cached_data[0])].append(rec)
                else:
                    to_header_check.append(rec)

        cache_hits_prefix = total_candidates - len(to_header_check)
        remaining_headers = len(to_header_check)
        stage2_total = total_candidates + remaining_headers
        remaining_header_bytes = sum(r.size for r in to_header_check)
        cached_header_bytes = total_candidates_bytes - remaining_header_bytes

        if progress_callback:
            if remaining_headers == 0:
                _emit_progress(
                    progress_callback,
                    f"Loading cached partial hashes of {total_candidates:,}/{total_candidates:,} files ({format_size(total_candidates_bytes)} / {format_size(total_candidates_bytes)})...",
                    total_candidates,
                    total_candidates,
                    2,
                )
            elif cache_hits_prefix > 0:
                _emit_progress(
                    progress_callback,
                    f"Loading cached partial hashes of {cache_hits_prefix:,}/{total_candidates:,} files ({format_size(cached_header_bytes)} / {format_size(total_candidates_bytes)})...",
                    total_candidates,
                    stage2_total,
                    2,
                )

        if to_header_check and not (stop_check and stop_check()):
            if progress_callback and cache_hits_prefix == 0:
                _emit_progress(
                    progress_callback,
                    f"Calculating partial hashes of 0/{total_candidates:,} files (0.00 B / {format_size(total_candidates_bytes)})...",
                    total_candidates,
                    stage2_total,
                    2,
                )

            # Per-physical-device pull scheduling: every device (SSD, USB disk, NAS...) is read at the same
            # time under its own concurrency cap, each in directory order -> total time ~ slowest device
            cpu = os.cpu_count() or 4
            header_sched = DeviceScheduler.build(to_header_check, lambda k: _drive_worker_cap(k, "header", cpu))
            header_workers = header_sched.suggested_workers(_MAX_IO_THREADS)

            header_processed = cache_hits_prefix
            header_processed_bytes = cached_header_bytes
            last_progress_time = time.perf_counter()

            result_queue: queue.Queue = queue.Queue(maxsize=4096)
            stop_workers = threading.Event()

            def _header_stop() -> bool:
                return stop_workers.is_set() or bool(stop_check and stop_check())

            def _header_worker():
                while True:
                    got = header_sched.next(_header_stop)
                    if got is None:
                        break
                    rec, dev = got
                    try:
                        try:
                            res = _read_signature((rec, stop_check))
                        finally:
                            header_sched.done(dev)
                    except Exception:
                        res = None

                    while not stop_workers.is_set():
                        if stop_check and stop_check():
                            break
                        try:
                            result_queue.put((rec.size, res), timeout=0.05)
                            break
                        except queue.Full:
                            continue

            worker_threads = [
                threading.Thread(target=_header_worker, daemon=True, name=f"HeaderWorker-{i}")
                for i in range(header_workers)
            ]
            for t in worker_threads:
                t.start()

            try:
                while header_processed < total_candidates:
                    if stop_check and stop_check():
                        stop_workers.set()
                        break
                    try:
                        rec_size, res = result_queue.get(timeout=0.05)
                    except queue.Empty:
                        if not any(t.is_alive() for t in worker_threads) and result_queue.empty():
                            break
                        continue

                    header_processed += 1
                    header_processed_bytes += rec_size
                    if res is not None:
                        rec, h, is_full = res
                        if is_full:
                            rec.hash_value = h
                            by_full_hash[(rec.size, h)].append(rec)
                            cache_writer.add((str(rec.path), rec.size, rec.mtime, h, h, rec.volume_id, rec.file_id))
                        else:
                            by_header_hash[(rec.size, h)].append(rec)
                            cache_writer.add((str(rec.path), rec.size, rec.mtime, h, None, rec.volume_id, rec.file_id))

                    now = time.perf_counter()
                    if progress_callback and (
                        now - last_progress_time >= 0.1
                        or header_processed == total_candidates
                    ):
                        stage2_done = total_candidates + (header_processed - cache_hits_prefix)
                        _emit_progress(
                            progress_callback,
                            f"Calculating partial hashes of {header_processed:,}/{total_candidates:,} files ({format_size(header_processed_bytes)} / {format_size(total_candidates_bytes)})...",
                            stage2_done,
                            stage2_total,
                            2
                        )
                        last_progress_time = now
            finally:
                stop_workers.set()
                for t in worker_threads:
                    t.join(timeout=0.5)

        if stop_check and stop_check():
            return []

        # -------------------------------------------------------------------------
        # Stage 3: Full parallel streaming hash with continuous buffer (512 KB)
        # -------------------------------------------------------------------------
        candidates_by_header = [files for key, files in by_header_hash.items() if _wanted(files)]
        total_deep_check = sum(len(f) for f in candidates_by_header)

        to_deep_check: List[FileRecord] = []
        deep_cached_count = 0
        total_deep_bytes = 0
        deep_cached_bytes = 0

        if total_deep_check > 0 and not (stop_check and stop_check()):
            flat_deep_candidates = [f for grp in candidates_by_header for f in grp]

            for rec in flat_deep_candidates:
                total_deep_bytes += rec.size
                p_key = str(rec.path)
                cached_data = cached_exact.get(p_key)
                if cached_data and cached_data[1]:
                    rec.hash_value = cached_data[1]
                    by_full_hash[(rec.size, rec.hash_value)].append(rec)
                    deep_cached_count += 1
                    deep_cached_bytes += rec.size
                else:
                    to_deep_check.append(rec)

        if to_deep_check and not (stop_check and stop_check()):
            # Per-physical-device pull scheduling (see Stage 2): all devices stream concurrently
            cpu = os.cpu_count() or 4
            deep_sched = DeviceScheduler.build(
                to_deep_check, lambda k: _drive_worker_cap(k, "deep", cpu), workload="stream"
            )
            deep_workers = deep_sched.suggested_workers(_MAX_IO_THREADS)

            deep_processed = deep_cached_count
            deep_processed_bytes = deep_cached_bytes
            last_progress_time = time.perf_counter()
            if progress_callback:
                _emit_progress(
                    progress_callback,
                    f"Calculating full hashes of {deep_processed:,}/{total_deep_check:,} files ({format_size(deep_processed_bytes)} / {format_size(total_deep_bytes)})...",
                    deep_processed,
                    total_deep_check,
                    3,
                )

            result_queue: queue.Queue = queue.Queue(maxsize=4096)
            stop_workers = threading.Event()

            def _deep_stop() -> bool:
                return stop_workers.is_set() or bool(stop_check and stop_check())

            def _deep_worker():
                mv = bytearray(STREAM_BUFFER_SIZE)
                while True:
                    got = deep_sched.next(_deep_stop)
                    if got is None:
                        break
                    rec, dev = got
                    res = None
                    try:
                        try:
                            res = _compute_full_hash_worker(rec, mv, stop_check)
                        finally:
                            # whole file streamed: its bytes drive this device's adaptive cap
                            deep_sched.done(dev, rec.size if res is not None else None)
                    except Exception:
                        res = None

                    while not stop_workers.is_set():
                        if stop_check and stop_check():
                            break
                        try:
                            result_queue.put((rec.size, res), timeout=0.05)
                            break
                        except queue.Full:
                            continue

            worker_threads = [
                threading.Thread(target=_deep_worker, daemon=True, name=f"DeepWorker-{i}")
                for i in range(deep_workers)
            ]
            for t in worker_threads:
                t.start()

            try:
                while deep_processed < total_deep_check:
                    if stop_check and stop_check():
                        stop_workers.set()
                        break
                    try:
                        rec_size, res = result_queue.get(timeout=0.05)
                    except queue.Empty:
                        if not any(t.is_alive() for t in worker_threads) and result_queue.empty():
                            break
                        continue

                    deep_processed += 1
                    deep_processed_bytes += rec_size
                    if res is not None:
                        rec, h = res
                        by_full_hash[(rec.size, h)].append(rec)
                        cache_writer.add((str(rec.path), rec.size, rec.mtime, None, h, rec.volume_id, rec.file_id))

                    now = time.perf_counter()
                    if progress_callback and (
                        now - last_progress_time >= 0.1
                        or deep_processed == total_deep_check
                    ):
                        _emit_progress(
                            progress_callback,
                            f"Calculating full hashes of {deep_processed:,}/{total_deep_check:,} files ({format_size(deep_processed_bytes)} / {format_size(total_deep_bytes)})...",
                            deep_processed,
                            total_deep_check,
                            3
                        )
                        last_progress_time = now
            finally:
                stop_workers.set()
                for t in worker_threads:
                    t.join(timeout=0.5)

        if stop_check and stop_check():
            return []

        # -------------------------------------------------------------------------
        # Build the final duplicate groups
        # -------------------------------------------------------------------------
        duplicate_groups: List[DuplicateGroup] = []
        group_id = 1

        for (size, h_val), dup_files in by_full_hash.items():
            if _wanted(dup_files):
                duplicate_groups.append(DuplicateGroup(
                    group_id=group_id,
                    files=dup_files,
                    similarity=1.0,
                    kind=ScanMode.EXACT
                ))
                group_id += 1

        return duplicate_groups

    finally:
        cache_writer.close()
