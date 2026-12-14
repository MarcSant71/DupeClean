"""
Pixel-level verification of similar-image groups.

The hybrid embedding (DINOv2 + DCT + color) is built to find *similar* images, so visually identical
re-encodes (JPG vs PNG of the same photo) score 99.5-99.9% instead of 100%. This pass decodes each
group's files to a small thumbnail and, when every member matches the first one within compression
noise, marks the group as 100% similar.
"""

from concurrent.futures import ThreadPoolExecutor
import os
from typing import Callable, List, Optional

import numpy as np

from dupeclean.core.error_logger import log_file_error
from dupeclean.core.models import DuplicateGroup

VERIFY_SIZE = 256
# Calibrated on real JPG/PNG re-encodes (>= 49 dB, block <= 2.5) vs different shots of the same
# session (<= 20 dB): downscaled copies and JPEG q60 pass; a 2% crop, a small local edit
# (block >= 50) or a +3 brightness shift (~39 dB) do not.
MIN_PSNR_DB = 42.0
_BLOCK = 4
MAX_BLOCK_MEAN_DIFF = 8.0
_IDENTICAL_SIM = 0.9999  # what the results table already shows as "100.0%"


def _decode_thumb(path) -> Optional[np.ndarray]:
    from dupeclean.core.hasher_image import _decode_image_from_stream

    try:
        with open(path, "rb") as f:
            return _decode_image_from_stream(f, VERIFY_SIZE).astype(np.float32)
    except Exception as e:
        # Not a scan error: the group stays valid, it just keeps its embedding similarity
        log_file_error("IMAGES", "VERIFY", path, f"{type(e).__name__}: {e}", level="WARNING", count_in_scan=False)
        return None


def thumbs_identical(a: np.ndarray, b: np.ndarray) -> bool:
    """True when two VERIFY_SIZE RGB thumbnails differ only by compression/resampling noise."""
    diff = np.abs(a - b)
    mse = float((diff * diff).mean())
    if mse > 0.0 and 10.0 * np.log10(255.0 * 255.0 / mse) < MIN_PSNR_DB:
        return False
    n = VERIFY_SIZE // _BLOCK
    block_means = diff.mean(axis=2).reshape(n, _BLOCK, n, _BLOCK).mean(axis=(1, 3))
    return float(block_means.max()) <= MAX_BLOCK_MEAN_DIFF


def _group_identical(group: DuplicateGroup, stop_check: Optional[Callable[[], bool]]) -> bool:
    anchor = None
    for rec in group.files:
        if stop_check and stop_check():
            return False
        thumb = _decode_thumb(rec.path)
        if thumb is None:
            return False
        if anchor is None:
            anchor = thumb
        elif not thumbs_identical(anchor, thumb):
            return False
    return anchor is not None


def verify_identical_groups(
    groups: List[DuplicateGroup],
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> List[DuplicateGroup]:
    """Set similarity to 1.0 on groups whose files are all pixel-identical (within compression noise)."""
    pending = [g for g in groups if g.similarity < _IDENTICAL_SIM and len(g.files) > 1]
    total = len(pending)
    if total == 0:
        return groups

    workers = max(2, min(16, os.cpu_count() or 4))
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [(g, pool.submit(_group_identical, g, stop_check)) for g in pending]
        for g, fut in futures:
            if stop_check and stop_check():
                for _, f in futures:
                    f.cancel()
                break
            if fut.result():
                g.similarity = 1.0
            done += 1
            if progress_callback and (done == total or done % 16 == 0):
                progress_callback(f"Verifying identical images ({done:,}/{total:,})...", done, total)
    return groups
