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
# Clustering threshold the UI sends for the 100% slider position (whole percents, half-step tolerance)
IDENTICAL_ONLY_THRESHOLD = 0.995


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


def _identical_clusters(group: DuplicateGroup, stop_check: Optional[Callable[[], bool]]) -> List[List[int]]:
    """Split a group's files into clusters of pixel-identical images (indices into group.files)."""
    clusters: List[List[int]] = []
    anchors: List[np.ndarray] = []
    for idx, rec in enumerate(group.files):
        if stop_check and stop_check():
            return []
        thumb = _decode_thumb(rec.path)
        if thumb is None:
            continue
        for cluster, anchor in zip(clusters, anchors):
            if thumbs_identical(anchor, thumb):
                cluster.append(idx)
                break
        else:
            clusters.append([idx])
            anchors.append(thumb)
    return clusters


def verify_identical_groups(
    groups: List[DuplicateGroup],
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
    identical_only: bool = False,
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

    split: dict = {}
    workers = max(2, min(16, os.cpu_count() or 4))
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [(g, pool.submit(_identical_clusters, g, stop_check)) for g in pending]
        for g, fut in futures:
            if stop_check and stop_check():
                for _, f in futures:
                    f.cancel()
                return groups
            clusters = fut.result()
            if len(clusters) == 1 and len(clusters[0]) == len(g.files):
                g.similarity = 1.0
            elif identical_only:
                split[id(g)] = [
                    DuplicateGroup(group_id=g.group_id, files=[g.files[i] for i in c], similarity=1.0, kind=g.kind)
                    for c in clusters if len(c) > 1
                ]
            done += 1
            if progress_callback and (done == total or done % 16 == 0):
                progress_callback(f"Verifying identical images ({done:,}/{total:,})...", done, total)

    if not identical_only:
        return groups
    result: List[DuplicateGroup] = []
    for g in groups:
        result.extend(split.get(id(g), [g]))
    return result
