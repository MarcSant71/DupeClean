"""
Pixel-level verification of similar-image groups.

The hybrid embedding (DINOv2 + DCT + color) is built to find *similar* images, so visually identical
re-encodes (JPG vs PNG of the same photo) score 99.5-99.9% instead of 100%. This pass compares a small
RGB thumbnail of each group's files and, when every member matches the first one within compression
noise, marks the group as 100% similar.

The thumbnails are made while the embedding decodes each image and kept in the image cache, so this
pass reads no image file in the usual case. Only files without one (cached before thumbnails existed,
or decoded in the DCT-only mode) are read, once, and their thumbnail is stored for the next scans.
"""

from concurrent.futures import ThreadPoolExecutor
import os
from typing import Callable, Dict, List, Optional

import numpy as np
from PIL import Image

from dupeclean.core.error_logger import log_file_error
from dupeclean.core.models import DuplicateGroup, FileRecord

# Thumbnails are box-filtered from the decode the neural embedding already makes (224 px)
from dupeclean.core.neural_backbone import NEURAL_INPUT_SIZE as THUMB_DECODE_SIZE  # noqa: E402
VERIFY_SIZE = 64
THUMB_BYTES = VERIFY_SIZE * VERIFY_SIZE * 3
# Main rule. Calibrated on real JPG/PNG re-encodes and copies (>= 51 dB, max pixel diff <= 2) vs different shots of
# the same session (pixel diff >= 22): PNG, JPEG q60 and 1/2-1/4 downscaled copies pass; a 1-2% crop,
# a small local edit (pixel diff >= 13) or a +3 brightness shift (~39 dB) do not. These are the same
# limits the former 256 px / 4x4-block comparison used: both agreed on all 722 calibration pairs.
MIN_PSNR_DB = 42.0
MAX_PIXEL_DIFF = 8.0
# Noisy photos (dark, high ISO) saved at very different JPEG qualities differ more than that, but only by
# random noise: measured 39.1-46.2 dB, max pixel diff 6.0-8.7, color shift <= 1.7 on 10 such pairs. They
# still count as identical when no pixel moves more than 10 (a local edit moves >= 94, a 0.5% crop >= 54)
# and the average color barely moves. Both rules reject an average shift of any channel above
# MAX_MEAN_SHIFT: +3 brightness or +3 red moves it by ~3.0, those noisy pairs by <= 1.7.
NOISE_MIN_PSNR_DB = 38.0
NOISE_MAX_PIXEL_DIFF = 10.0
MAX_MEAN_SHIFT = 2.5
_IDENTICAL_SIM = 0.9999  # what the results table already shows as "100.0%"
# Clustering threshold the UI sends for the 100% slider position (whole percents, half-step tolerance)
IDENTICAL_ONLY_THRESHOLD = 0.995


def thumb_from_decoded(arr: np.ndarray) -> bytes:
    """64 px verify thumbnail (raw RGB bytes) from a THUMB_DECODE_SIZE RGB uint8 decode."""
    img = Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8), "RGB")
    return np.asarray(img.resize((VERIFY_SIZE, VERIFY_SIZE), Image.Resampling.BOX), dtype=np.uint8).tobytes()


def _read_thumb(path) -> Optional[bytes]:
    from dupeclean.core.hasher_image import _decode_image_from_stream

    try:
        with open(path, "rb") as f:
            return thumb_from_decoded(_decode_image_from_stream(f, THUMB_DECODE_SIZE))
    except Exception as e:
        # Not a scan error: the group stays valid, it just keeps its embedding similarity
        log_file_error("IMAGES", "VERIFY", path, f"{type(e).__name__}: {e}", level="WARNING", count_in_scan=False)
        return None


def _as_array(thumb: bytes) -> np.ndarray:
    return np.frombuffer(thumb, dtype=np.uint8).reshape(VERIFY_SIZE, VERIFY_SIZE, 3).astype(np.float32)


def thumbs_identical(a: np.ndarray, b: np.ndarray) -> bool:
    """True when two VERIFY_SIZE RGB thumbnails differ only by compression/resampling noise."""
    signed = a - b
    # An overall brightness or color change is an edit, however clean (a +3 shift of one channel
    # alone keeps 43 dB and a max pixel diff of 1, so it passed the two checks below on its own)
    if float(np.abs(signed.mean(axis=(0, 1))).max()) > MAX_MEAN_SHIFT:
        return False
    diff = np.abs(signed)
    mse = float((diff * diff).mean())
    psnr = float("inf") if mse == 0.0 else 10.0 * np.log10(255.0 * 255.0 / mse)
    max_diff = float(diff.mean(axis=2).max())
    if psnr >= MIN_PSNR_DB and max_diff <= MAX_PIXEL_DIFF:
        return True
    # Heavier compression noise: still no local change
    return psnr >= NOISE_MIN_PSNR_DB and max_diff <= NOISE_MAX_PIXEL_DIFF


def _identical_clusters(thumbs: List[Optional[bytes]]) -> List[List[int]]:
    """Split a group's files into clusters of pixel-identical images (indices into group.files)."""
    clusters: List[List[int]] = []
    anchors: List[np.ndarray] = []
    for idx, thumb in enumerate(thumbs):
        if thumb is None or len(thumb) != THUMB_BYTES:
            continue
        arr = _as_array(thumb)
        for cluster, anchor in zip(clusters, anchors):
            if thumbs_identical(anchor, arr):
                cluster.append(idx)
                break
        else:
            clusters.append([idx])
            anchors.append(arr)
    return clusters


def _load_thumbs(
    files: List[FileRecord],
    cache_manager,
    progress_callback: Optional[Callable[[str, int, int], None]],
    stop_check: Optional[Callable[[], bool]],
) -> Optional[Dict[str, Optional[bytes]]]:
    """Thumbnails by path: from the cache first, then read (once) the files that have none. None if cancelled."""
    thumbs: Dict[str, Optional[bytes]] = {}
    if cache_manager is not None:
        try:
            thumbs.update(cache_manager.get_verify_thumbs(files))
        except Exception:
            pass

    missing = [r for r in files if str(r.path) not in thumbs]
    if not missing:
        return thumbs

    total = len(missing)
    workers = max(2, min(16, os.cpu_count() or 4))
    to_store = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [(r, pool.submit(_read_thumb, r.path)) for r in missing]
        for done, (rec, fut) in enumerate(futures, 1):
            if stop_check and stop_check():
                for _, f in futures:
                    f.cancel()
                return None
            thumb = fut.result()
            thumbs[str(rec.path)] = thumb
            if thumb is not None:
                to_store.append((str(rec.path), rec.size, rec.mtime, thumb))
            if progress_callback and (done == total or done % 16 == 0):
                progress_callback(f"Reading images to verify ({done:,}/{total:,})...", done, total)

    if cache_manager is not None and to_store:
        try:
            cache_manager.save_verify_thumbs(to_store)
        except Exception:
            pass
    return thumbs


def verify_identical_groups(
    groups: List[DuplicateGroup],
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
    identical_only: bool = False,
    cache_manager=None,
) -> List[DuplicateGroup]:
    """
    Set similarity to 1.0 on groups whose files are all pixel-identical (within compression noise).
    With identical_only (the 100% slider setting), groups are reduced to their pixel-identical
    files: burst shots that only look alike to the embedding are dropped, identical copies kept.
    """
    pending = [g for g in groups if g.similarity < _IDENTICAL_SIM and len(g.files) > 1]
    total = len(pending)
    if total == 0:
        return groups

    seen = set()
    files: List[FileRecord] = []
    for g in pending:
        for rec in g.files:
            key = str(rec.path)
            if key not in seen:
                seen.add(key)
                files.append(rec)
    thumbs = _load_thumbs(files, cache_manager, progress_callback, stop_check)
    if thumbs is None:
        return groups

    split: dict = {}
    for done, g in enumerate(pending, 1):
        if stop_check and stop_check():
            return groups
        clusters = _identical_clusters([thumbs.get(str(r.path)) for r in g.files])
        if len(clusters) == 1 and len(clusters[0]) == len(g.files):
            g.similarity = 1.0
        elif identical_only:
            split[id(g)] = [
                DuplicateGroup(group_id=g.group_id, files=[g.files[i] for i in c], similarity=1.0, kind=g.kind)
                for c in clusters if len(c) > 1
            ]
        if progress_callback and (done == total or done % 256 == 0):
            progress_callback(f"Verifying identical images ({done:,}/{total:,})...", done, total)

    if not identical_only:
        return groups
    result: List[DuplicateGroup] = []
    for g in groups:
        result.extend(split.get(id(g), [g]))
    return result
