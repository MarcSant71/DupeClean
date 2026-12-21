"""
Hybrid visual signature extractor for images on the GPU (RTX Tensor Cores + CPU fallback).
Combines DINOv2-ViT-S/14 semantic embeddings (384-D, FlashAttention FP16) with a YCbCr 2D DCT
and signed color vector (384-D) into a compact 768-D signature (1,536 bytes in FP16),
detecting resized, cropped, watermarked, burst and native .heic duplicates.
"""

from typing import Dict, List, Callable, Optional, Set, Tuple
import io
import os
import math
import time
import queue
import threading
from PIL import Image, ImageFile
import torch

ImageFile.LOAD_TRUNCATED_IMAGES = True
import numpy as np

from dupeclean.core.models import FileRecord, format_size
from dupeclean.core.error_logger import log_file_error
from dupeclean.core.pixel_verify import THUMB_DECODE_SIZE, thumb_from_decoded
from dupeclean.core.hardware import (
    choose_embedding_storage_device,
    get_compute_device,
    get_optimal_gpu_budgets,
)
from dupeclean.core.scanner import get_volume_capabilities
from dupeclean.core.io_scheduler import DeviceScheduler, device_read_cap
from dupeclean.core.cache import (
    CacheManager,
    _get_drive_volume_id,
    _open_random_binary,
    compute_prefix_hash_from_bytes,
    compute_prefix_hash_from_stream,
    normalize_file_id,
    normalize_volume_id,
)
from dupeclean.core.neural_backbone import (
    NEURAL_INPUT_SIZE,
    compute_hybrid_visual_embeddings,
    get_neural_backbone,
)

_HEIF_REGISTERED = False


def ensure_heif_registered() -> bool:
    """Register pillow-heif opener once so .heic/.heif files decode natively in Pillow."""
    global _HEIF_REGISTERED
    if _HEIF_REGISTERED:
        return True
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
        _HEIF_REGISTERED = True
        return True
    except Exception:
        return False


ensure_heif_registered()

# High-discrimination visual signature extraction parameters
IMG_SIZE = 64
LOW_FREQ_SIZE = 16
CHANNELS = 3
ALPHA = 1.2  # Calibrated spectral whitening: attenuates static background without amplifying compression noise
DIM_SIZE = CHANNELS * LOW_FREQ_SIZE * LOW_FREQ_SIZE  # 768 dimensions (1,536 bytes in FP16)
# Files up to this size are read into RAM in one request, then decoded after the device slot is freed
# (bounded RAM: at most one such buffer per worker thread, <= 16 x 16 MB). Larger files decode as a stream.
_SINGLE_READ_IMAGE_THRESHOLD = 16 * 1024 * 1024
_HEIF_THUMBNAIL_FAST_PATH = True  # Decode embedded HEIC thumbnails (>= target size) instead of full HEVC grids

_EXIF_TRANSPOSE_MAP = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def _to_opaque_rgb(img: Image.Image) -> Image.Image:
    """Convert any mode (alpha, transparent palette or 16-bit) to RGB on a neutral background."""
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (128, 128, 128))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    if img.mode.startswith("I;16"):
        arr16 = np.asarray(img, dtype=np.uint16)
        return Image.fromarray((arr16 >> 8).astype(np.uint8), mode="L").convert("RGB")
    return img if img.mode == "RGB" else img.convert("RGB")


_HEIF_BRANDS = frozenset({b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1"})
# Embedded thumbnail aspect ratio must match the primary image within this relative tolerance
_HEIF_THUMB_ASPECT_TOL = 0.03


def _decode_heif_thumbnail(stream, target_size: int) -> Optional[np.ndarray]:
    """
    HEIC fast path: decode the embedded HEIF thumbnail (iPhone: 512 px long edge, ~7 ms) instead of
    the full 12-48 MP tiled HEVC grid (~170 ms), when its short side still covers target_size and its
    aspect ratio matches the primary image. libheif applies the same irot/imir transforms to the
    thumbnail as to the primary image. Returns None (stream rewound) to fall back to a full decode.
    """
    try:
        head = stream.read(12)
        stream.seek(0)
        if len(head) < 12 or head[4:8] != b"ftyp" or head[8:12] not in _HEIF_BRANDS:
            return None
        import pillow_heif

        heif_file = pillow_heif.open_heif(stream, convert_hdr_to_8bit=True)
        primary = heif_file[heif_file.primary_index]
        n_thumbs = len(primary.info.get("thumbnails") or ())
        if n_thumbs == 0:
            stream.seek(0)
            return None
        main_w, main_h = primary.size
        main_ar = main_w / max(1, main_h)
        best = None
        for t_idx in range(n_thumbs):
            thumb = primary.get_thumbnail(t_idx)
            t_w, t_h = thumb.size
            if min(t_w, t_h) < target_size:
                continue
            if abs((t_w / max(1, t_h)) - main_ar) > _HEIF_THUMB_ASPECT_TOL * main_ar:
                continue
            if best is None or t_w * t_h < best.size[0] * best.size[1]:
                best = thumb
        if best is None:
            stream.seek(0)
            return None
        resampling = Image.Resampling.BILINEAR if target_size > IMG_SIZE else Image.Resampling.HAMMING
        rgb = _to_opaque_rgb(best.to_pillow()).resize((target_size, target_size), resampling)
        # The thumbnail is stored in the primary image's color space (Display P3 on iPhones)
        rgb = _to_srgb(rgb, primary.info.get("icc_profile"))
        return np.asarray(rgb, dtype=np.uint8)
    except Exception:
        try:
            stream.seek(0)
        except Exception:
            pass
        return None


# ----------------------------------------------------------------------------------------------
# Color management: pixels are compared as sRGB. A photo kept in Adobe RGB or Display P3 (an embedded
# ICC profile) and its sRGB copy look the same on screen but store different numbers; without the
# conversion they score ~98.7% and fail the pixel-identical check.
# ----------------------------------------------------------------------------------------------
_SRGB_NAMES = ("srgb", "iec61966-2", "iec 61966-2")
_COLOR_TRANSFORMS: Dict[bytes, object] = {}   # ICC profile bytes -> transform to sRGB (None: no conversion)
_COLOR_LOCK = threading.Lock()


def _profile_needs_conversion(icc: Optional[bytes]) -> bool:
    """True for an embedded RGB profile other than sRGB (Adobe RGB, Display P3, ProPhoto...)."""
    if not icc:
        return False
    return _srgb_transform(icc) is not None


def _srgb_transform(icc: bytes):
    """Cached ImageCms transform from this RGB profile to sRGB; None for sRGB, non-RGB or unreadable profiles."""
    with _COLOR_LOCK:
        if icc in _COLOR_TRANSFORMS:
            return _COLOR_TRANSFORMS[icc]
    transform = None
    try:
        from PIL import ImageCms
        src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        desc = (ImageCms.getProfileDescription(src) or "").strip().lower()
        if src.profile.xcolor_space.strip().upper() == "RGB" and not any(n in desc for n in _SRGB_NAMES):
            transform = ImageCms.buildTransform(
                src, ImageCms.createProfile("sRGB"), "RGB", "RGB",
                renderingIntent=ImageCms.Intent.PERCEPTUAL,
            )
    except Exception:
        transform = None
    with _COLOR_LOCK:
        _COLOR_TRANSFORMS[icc] = transform
    return transform


def _to_srgb(rgb: Image.Image, icc: Optional[bytes]) -> Image.Image:
    """Convert a small RGB buffer from its embedded profile to sRGB (after the resize: a few KB of work)."""
    if not icc or rgb.mode != "RGB":
        return rgb
    transform = _srgb_transform(icc)
    if transform is None:
        return rgb
    try:
        from PIL import ImageCms
        return ImageCms.applyTransform(rgb, transform)
    except Exception:
        return rgb


def needs_color_conversion(path) -> Optional[bool]:
    """
    Header-only check for images cached before color management: True when the file embeds an RGB
    profile other than sRGB (its cached embedding was made from unconverted pixels). Reads only the
    header (where the profile is). None when the file cannot be read.
    """
    try:
        with open(path, "rb") as f:
            head = f.read(12)
            f.seek(0)
            if len(head) >= 12 and head[4:8] == b"ftyp" and head[8:12] in _HEIF_BRANDS:
                import pillow_heif
                heif = pillow_heif.open_heif(f, convert_hdr_to_8bit=True)
                icc = heif[heif.primary_index].info.get("icc_profile")
            else:
                with Image.open(f) as img:
                    if img.mode not in ("RGB", "RGBA", "P", "PA"):
                        return False  # grayscale and CMYK profiles are not converted
                    icc = img.info.get("icc_profile")
        return _profile_needs_conversion(icc)
    except Exception:
        return None


def _decode_image_from_stream(stream, target_size: int = IMG_SIZE) -> np.ndarray:
    """Decode with draft prescaling, anti-aliased downsampling, EXIF orientation and conversion to sRGB."""
    if _HEIF_THUMBNAIL_FAST_PATH:
        thumb_arr = _decode_heif_thumbnail(stream, target_size)
        if thumb_arr is not None:
            return thumb_arr
    with Image.open(stream) as img:
        img.draft("RGB", (target_size * 2, target_size * 2))
        orient = 1
        try:
            orient = img.getexif().get(274, 1)
        except Exception:
            pass
        icc = img.info.get("icc_profile") if img.mode in ("RGB", "RGBA", "P", "PA") else None
        # Because (target_size, target_size) is square, resizing before EXIF transpose operates on tiny buffers
        resampling = Image.Resampling.BILINEAR if target_size > IMG_SIZE else Image.Resampling.HAMMING
        rgb = _to_srgb(_to_opaque_rgb(img).resize((target_size, target_size), resampling), icc)
        op = _EXIF_TRANSPOSE_MAP.get(orient)
        if op is not None:
            rgb = rgb.transpose(op)
        return np.asarray(rgb, dtype=np.uint8)


def _get_dct_matrix(n: int, device: str = "cuda", dtype=torch.float16) -> torch.Tensor:
    """Generate orthogonal DCT-II transform matrix."""
    matrix = np.zeros((n, n), dtype=np.float32)
    s = math.sqrt(2.0 / n)
    s0 = math.sqrt(1.0 / n)
    for i in range(n):
        for j in range(n):
            scale = s0 if i == 0 else s
            matrix[i, j] = scale * math.cos((math.pi * i * (2 * j + 1)) / (2.0 * n))
    return torch.tensor(matrix, device=device, dtype=dtype)


def _check_cached_color(
    records: List[FileRecord],
    cache: CacheManager,
    progress_callback: Optional[Callable[[str, int, int], None]],
    stop_check: Optional[Callable[[], bool]],
) -> Optional[Set[str]]:
    """
    Header check of images cached before color management. Returns the paths whose cache entry must be
    recomputed (an RGB profile other than sRGB); the others are marked checked so this runs once per
    file. Unreadable headers are left unchecked (tried again next scan). None if stopped.
    """
    from concurrent.futures import ThreadPoolExecutor

    total = len(records)
    stale: Set[str] = set()
    ok: List[FileRecord] = []
    workers = max(4, min(16, os.cpu_count() or 4))
    last = 0.0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [(r, pool.submit(needs_color_conversion, r.path)) for r in records]
        for done, (rec, fut) in enumerate(futures, 1):
            if stop_check and stop_check():
                for _, f in futures:
                    f.cancel()
                return None
            verdict = fut.result()
            if verdict is True:
                stale.add(str(rec.path))
            elif verdict is False:
                ok.append(rec)
            now = time.monotonic()
            if progress_callback and (done == total or now - last >= 0.1):
                last = now
                progress_callback(f"Checking color profiles of cached images ({done:,}/{total:,})...", done, total)
            if len(ok) >= 2000:
                cache.mark_color_checked(ok)
                ok = []
    cache.mark_color_checked(ok)
    return stale


def extract_image_embeddings(
    records: List[FileRecord],
    batch_size: int = 1024,
    progress_callback: Optional[Callable[[str, int, int], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
    cache_manager: Optional[CacheManager] = None
) -> Tuple[List[FileRecord], torch.Tensor]:
    """
    Load images in parallel maximizing CPU efficiency and I/O throughput,
    feed the RTX Tensor Cores (or CPU FP32 fallback) in VRAM-adaptive batches,
    and compute compact 768-D Hybrid Visual Embeddings (DINOv2-ViT-S/14 + YCbCr 2D DCT).
    Uses persistent SQLite cache (WAL) to load already-analyzed images instantaneously.
    """
    device, dtype = get_compute_device()
    cache = cache_manager or CacheManager()

    total = len(records)
    total_bytes = sum(r.size for r in records)
    dim_size = DIM_SIZE
    if total == 0:
        return [], torch.empty((0, dim_size), device=device, dtype=dtype)

    # 1. Zero-I/O Stage-2 L1 lookup + lightweight RAM index preload (L2/L3 execute inline in Stage 3)
    if progress_callback:
        progress_callback(f"Checking cache ({total:,} images, {format_size(total_bytes)})...", 0, total)

    color_unchecked: Set[str] = set()
    cached_map, l2_index, l3_index, l3_known_sizes, l2_known_volumes = cache.get_image_cache_l1_and_indexes(
        records,
        expected_bytes=dim_size * 2,
        progress_callback=progress_callback,
        stop_check=stop_check,
        color_unchecked=color_unchecked,
    )
    if stop_check and stop_check():
        return [], torch.empty((0, dim_size), device=device, dtype=dtype)
    if color_unchecked:
        # Cached before color management: read each header once; only images with a non-sRGB profile
        # lose their cache entry and are decoded again below (their pixels were compared unconverted).
        stale = _check_cached_color(
            [r for r in records if str(r.path) in color_unchecked], cache, progress_callback, stop_check
        )
        if stale is None:
            return [], torch.empty((0, dim_size), device=device, dtype=dtype)
        for p in stale:
            cached_map.pop(p, None)
        color_unchecked.clear()
    cached_count = len(cached_map)

    valid_records: List[FileRecord] = []
    cached_recs: List[FileRecord] = []
    to_process: List[FileRecord] = []

    # Separate L1-cached images (ignoring b"" tombstones) from those entering Stage 3
    for rec in records:
        if stop_check and stop_check():
            return [], torch.empty((0, dim_size), device=device, dtype=dtype)
        p_key = str(rec.path)
        if p_key in cached_map:
            if len(cached_map[p_key]) > 0:
                cached_recs.append(rec)
        else:
            to_process.append(rec)

    all_embeddings_list: List[torch.Tensor] = []
    store_device = choose_embedding_storage_device(total, dim_size, device, dtype)
    store_dtype = torch.float16 if (store_device == "cpu" and device == "cuda") else dtype

    if cached_recs:
        valid_records.extend(cached_recs)
        cached_mat = np.empty((len(cached_recs), dim_size), dtype=np.float16)
        for idx, r in enumerate(cached_recs):
            cached_mat[idx] = np.frombuffer(cached_map[str(r.path)], dtype=np.float16)
        cached_map.clear()
        with torch.inference_mode():
            all_embeddings_list.append(
                torch.from_numpy(cached_mat).to(
                    device=store_device,
                    dtype=store_dtype,
                    non_blocking=(store_device == "cuda"),
                )
            )
        del cached_mat
    else:
        cached_map.clear()

    cached_bytes = sum(r.size for r in cached_recs)
    if progress_callback and cached_count > 0:
        progress_callback(
            f"Loading cached images of {cached_count:,}/{total:,} files ({format_size(cached_bytes)} / {format_size(total_bytes)})...",
            total,
            total,
        )

    # 2. If all images were already L1-cached, finish immediately
    if not to_process or (stop_check and stop_check()):
        if not all_embeddings_list:
            return [], torch.empty((0, dim_size), device=device, dtype=dtype)
        with torch.inference_mode():
            all_embeddings = torch.cat(all_embeddings_list, dim=0)
            all_embeddings_list.clear()
        return valid_records, all_embeddings

    # 3. Unified Single-Open Streaming Pipeline: inline L2/L3 + CPU decode + RTX GPU inference
    uncached_total = len(to_process)
    if progress_callback:
        progress_callback(
            f"Processing images of {cached_count:,}/{total:,} files ({format_size(cached_bytes)} / {format_size(total_bytes)})...",
            0,
            uncached_total,
        )

    # Pre-resolve per-drive capabilities once; I/O concurrency is capped per PHYSICAL device below
    cpu_cnt = os.cpu_count() or 4
    drive_supports_fid: Dict[str, bool] = {}
    drive_has_l2: Dict[str, bool] = {}
    drive_vol_cache: Dict[str, int] = {}
    has_l2_index = bool(l2_index)

    for r in to_process:
        drv = os.path.splitdrive(str(r.path))[0].upper()
        if drv in drive_supports_fid:
            continue
        sup_fid = get_volume_capabilities(r.path)[1]
        drive_supports_fid[drv] = sup_fid
        if sup_fid and has_l2_index:
            d_vol = _get_drive_volume_id(r.path, drive_vol_cache)
            drive_has_l2[drv] = (d_vol == 0) or (d_vol in l2_known_volumes)
        else:
            drive_has_l2[drv] = False


    def _image_device_cap(kind: str) -> int:
        return device_read_cap(kind, "bulk", cpu_cnt)

    # Per-physical-device pull scheduler: SSD, USB disks and NAS are all read AT THE SAME TIME, each under its
    # own cap and in directory order. A slot covers only the READ of a file: decoding runs after the slot is
    # freed, so a HDD read by one reader at a time still feeds every CPU core with photos to decode. Rotation staggers each device's starting point so mirrored backups read
    # different halves first: every copy met later on the other device resolves via the 8 KB intra-L3 probe.
    io_sched = DeviceScheduler.build(to_process, _image_device_cap, rotate=True, workload="bulk")

    # Identify sizes repeated within this scan; intra_l3_sizes is populated dynamically ONLY after
    # copy #1 actually completes GPU inference, so copy #1 uses full sequential read-ahead (zero O_RANDOM penalty!)
    size_counts: Dict[int, int] = {}
    for r in to_process:
        size_counts[r.size] = size_counts.get(r.size, 0) + 1
    dup_sizes: Set[int] = {sz for sz, cnt in size_counts.items() if cnt >= 2}
    intra_l3: Dict[Tuple[int, str], bytes] = {}
    intra_l3_sizes: Set[int] = set()
    intra_l3_lock = threading.Lock()

    backbone_bundle = get_neural_backbone(device=device, dtype=dtype)
    use_neural = backbone_bundle is not None
    decode_size = NEURAL_INPUT_SIZE if use_neural else IMG_SIZE

    dct_mat = _get_dct_matrix(IMG_SIZE, device=device, dtype=torch.float32)
    dct_mat_t = dct_mat.t()
    u16 = torch.arange(LOW_FREQ_SIZE, device=device, dtype=torch.float32).unsqueeze(1)
    v16 = torch.arange(LOW_FREQ_SIZE, device=device, dtype=torch.float32).unsqueeze(0)
    sw16 = (u16 + v16 + 1.0).pow(ALPHA)
    sw16[0, 0] = 0.0
    u8 = torch.arange(8, device=device, dtype=torch.float32).unsqueeze(1)
    v8 = torch.arange(8, device=device, dtype=torch.float32).unsqueeze(0)
    sw8 = (u8 + v8 + 1.0).pow(ALPHA)
    sw8[0, 0] = 0.0
    # Fallback pure-DCT spectral weight shape (1, 1, 16, 16)
    spectral_weight_rgb = (u16 + v16 + 1.0).pow(ALPHA).unsqueeze(0).unsqueeze(0)

    # Enough threads to fill every device's read slots AND keep the CPU decoding while they read
    # (devices adapt their read cap at run time, so the pool is sized for their upper bounds)
    num_workers = max(
        io_sched.suggested_workers(min(32, max(16, cpu_cnt))),
        min(uncached_total, max(4, min(16, cpu_cnt))),
    )

    if use_neural:
        budgets = get_optimal_gpu_budgets()
        neural_cap = int(budgets.get("neural_batch_size", 64 if device == "cuda" else 32))
        effective_batch = max(16, min(batch_size, neural_cap))
        queue_cap = 256  # Caps decoded 224x224 RGB queue RAM to ~38 MB
    else:
        effective_batch = max(64, min(batch_size, 1024))
        queue_cap = 512

    img_queue: queue.Queue = queue.Queue(maxsize=queue_cap)
    stop_event = threading.Event()
    cache_writer = cache.create_batch_writer(
        "images",
        batch_size=1024,
        max_queue=50000,
        name="AsyncImageCacheWriter",
    )

    def _producer_stop() -> bool:
        return stop_event.is_set() or bool(stop_check and stop_check())

    def _worker_producer():
        while True:
            got = io_sched.next(_producer_stop)
            if got is None:
                return
            rec, dev_key = got
            opened_ok = False
            slot = [dev_key]

            def _release_slot(read_bytes: Optional[int] = None) -> None:
                # read_bytes: whole file read -> drives this device's adaptive cap; None = cache hit/failure
                if slot:
                    io_sched.done(slot.pop(), read_bytes)

            drv = os.path.splitdrive(str(rec.path))[0].upper()
            supports_fid = drive_supports_fid.get(drv, False)
            has_l2 = drive_has_l2.get(drv, False)
            # Only probe 8 KB L3 when an embedding of this size ALREADY exists in SQLite or intra_l3
            check_l3 = (rec.size in l3_known_sizes) or (rec.size in intra_l3_sizes)
            # Tuple format: (rec, decoded_arr, is_tombstone, inline_emb_blob, stale_src_path)
            try:
                try:
                    opener = _open_random_binary(rec.path, rec.size) if check_l3 else open(rec.path, "rb")
                    with opener as f:
                        opened_ok = True
                        if supports_fid and (rec.volume_id == 0 or rec.file_id == 0):
                            st = os.fstat(f.fileno())
                            rec.volume_id = normalize_volume_id(getattr(st, "st_dev", 0))
                            rec.file_id = normalize_file_id(getattr(st, "st_ino", 0))

                        # Inline Tier 2 (L2): 0 bytes read from image body on moved/renamed files
                        if has_l2 and rec.volume_id > 0 and rec.file_id > 0:
                            l2_hit = l2_index.get((rec.volume_id, rec.file_id))
                            if (
                                l2_hit is not None
                                and rec.size == l2_hit[1]
                                and abs(rec.mtime - l2_hit[2]) < 0.001
                            ):
                                c_path, _, _, emb_blob, c_prefix = l2_hit
                                if c_prefix:
                                    rec.prefix_hash = c_prefix
                                item = (rec, None, False, emb_blob, c_path)
                                while not stop_event.is_set():
                                    if stop_check and stop_check():
                                        return
                                    try:
                                        img_queue.put(item, timeout=0.05)
                                        break
                                    except queue.Full:
                                        continue
                                continue

                        # Inline Tier 3 (L3): read at most 8 KB (Head 4 KB + Tail 4 KB) before full decode
                        if check_l3:
                            if rec.prefix_hash is None:
                                rec.prefix_hash = compute_prefix_hash_from_stream(f, rec.size)
                            if rec.prefix_hash:
                                l3_hit = l3_index.get((rec.size, rec.prefix_hash))
                                if l3_hit is not None:
                                    c_path, emb_blob = l3_hit
                                    item = (rec, None, False, emb_blob, c_path)
                                    while not stop_event.is_set():
                                        if stop_check and stop_check():
                                            return
                                        try:
                                            img_queue.put(item, timeout=0.05)
                                            break
                                        except queue.Full:
                                            continue
                                    continue
                                if rec.size in dup_sizes:
                                    with intra_l3_lock:
                                        intra_emb = intra_l3.get((rec.size, rec.prefix_hash))
                                    if intra_emb is not None:
                                        item = (rec, None, False, intra_emb, None)
                                        while not stop_event.is_set():
                                            if stop_check and stop_check():
                                                return
                                            try:
                                                img_queue.put(item, timeout=0.05)
                                                break
                                            except queue.Full:
                                                continue
                                        continue
                            f.seek(0)

                        # Full decode on the SAME already-open handle (single bulk read avoids 4 KB loop)
                        if rec.size <= _SINGLE_READ_IMAGE_THRESHOLD:
                            raw_bytes = f.read(max(rec.size + 1, 8192))
                            if len(raw_bytes) > rec.size:
                                raw_bytes += f.read()
                            _release_slot(len(raw_bytes))  # the file is in RAM: free the device for the next reader
                            if rec.prefix_hash is None:
                                rec.prefix_hash = compute_prefix_hash_from_bytes(raw_bytes)
                            arr = _decode_image_from_stream(io.BytesIO(raw_bytes), target_size=decode_size)
                        else:
                            if rec.prefix_hash is None:
                                rec.prefix_hash = compute_prefix_hash_from_stream(f, rec.size)
                                f.seek(0)
                            arr = _decode_image_from_stream(f, target_size=decode_size)
                            _release_slot(rec.size)
                finally:
                    _release_slot()
                # Keep the pixel-verify thumbnail from this same decode: that pass then never reads the file
                thumb = thumb_from_decoded(arr) if decode_size == THUMB_DECODE_SIZE else None
                item = (rec, arr, False, None, None, thumb)
            except Exception as exc:
                # Log real failure reason to logs/error.log without ever interrupting the batch
                log_file_error(
                    "IMAGES",
                    "DECODE" if opened_ok else "READ",
                    rec.path,
                    f"{type(exc).__name__}: {exc}",
                )
                # Only write a permanent tombstone if the file opened and content decoding failed
                item = (rec, None, opened_ok, None, None)

            while not stop_event.is_set():
                if stop_check and stop_check():
                    return
                try:
                    img_queue.put(item, timeout=0.05)
                    break
                except queue.Full:
                    continue

    worker_threads: List[threading.Thread] = []
    for _ in range(num_workers):
        t = threading.Thread(target=_worker_producer, daemon=True)
        t.start()
        worker_threads.append(t)

    # Consumer: Feeds the GPU in contiguous blocks, handles inline L2/L3 hits, persists via AsyncCacheWriter
    batch_records: List[FileRecord] = []
    batch_images: List[np.ndarray] = []
    batch_thumbs: List[Optional[bytes]] = []
    inline_hit_recs: List[FileRecord] = []
    inline_hit_blobs: List[bytes] = []
    inline_upsert_entries: List[Tuple] = []
    tombstone_entries: List[Tuple] = []
    stale_src_paths: Set[str] = set()
    active_paths: Set[str] = {str(r.path) for r in cached_recs}
    processed_count = 0
    processed_bytes = cached_bytes
    last_progress_time = 0.0

    def _flush_inline_hits() -> None:
        if not inline_hit_recs:
            return
        mat = np.empty((len(inline_hit_recs), dim_size), dtype=np.float16)
        for h_idx, blob in enumerate(inline_hit_blobs):
            mat[h_idx] = np.frombuffer(blob, dtype=np.float16)
        all_embeddings_list.append(
            torch.from_numpy(mat).to(
                device=store_device,
                dtype=store_dtype,
                non_blocking=(store_device == "cuda"),
            )
        )
        valid_records.extend(inline_hit_recs)
        inline_hit_recs.clear()
        inline_hit_blobs.clear()

    try:
        with torch.inference_mode():
            while processed_count < uncached_total:
                if stop_check and stop_check():
                    stop_event.set()
                    break

                try:
                    rec, arr, is_tombstone, inline_blob, stale_src, *extra = img_queue.get(timeout=0.05)
                    processed_count += 1
                    processed_bytes += rec.size
                    p_str = str(rec.path)
                    active_paths.add(p_str)

                    if inline_blob is not None:
                        if len(inline_blob) > 0:
                            inline_hit_recs.append(rec)
                            inline_hit_blobs.append(inline_blob)
                            if len(inline_hit_recs) >= 4096:
                                _flush_inline_hits()
                        inline_upsert_entries.append(
                            (p_str, rec.size, rec.mtime, inline_blob, rec.volume_id, rec.file_id, rec.prefix_hash)
                        )
                        if stale_src and stale_src != p_str:
                            stale_src_paths.add(stale_src)
                        if len(inline_upsert_entries) >= 1024:
                            cache_writer.add_batch(inline_upsert_entries)
                            inline_upsert_entries.clear()
                    elif arr is not None:
                        batch_records.append(rec)
                        batch_images.append(arr)
                        batch_thumbs.append(extra[0] if extra else None)
                    elif is_tombstone:
                        tombstone_entries.append((p_str, rec.size, rec.mtime, b"", rec.volume_id, rec.file_id, rec.prefix_hash))
                        if rec.prefix_hash and rec.size in dup_sizes:
                            with intra_l3_lock:
                                intra_l3.setdefault((rec.size, rec.prefix_hash), b"")
                                intra_l3_sizes.add(rec.size)

                    # Start with smaller initial batch for instant UI response, then scale to effective_batch
                    initial_target = min(32 if use_neural else 64, effective_batch)
                    target_batch = initial_target if processed_count < 128 else effective_batch
                    if batch_records and (len(batch_records) >= target_batch or processed_count == uncached_total):
                        stacked = np.stack(batch_images)
                        t_cpu = torch.from_numpy(stacked)
                        if device == "cuda":
                            t_dev = t_cpu.pin_memory().to(device=device, non_blocking=True)
                        else:
                            t_dev = t_cpu
                        t_batch = t_dev.permute(0, 3, 1, 2).to(dtype=torch.float32).mul_(1.0 / 255.0)

                        if use_neural and backbone_bundle is not None:
                            normalized = compute_hybrid_visual_embeddings(
                                t_rgb_224=t_batch,
                                dct64=dct_mat,
                                dct64_t=dct_mat_t,
                                sw16=sw16,
                                sw8=sw8,
                                backbone_bundle=backbone_bundle,
                                out_dtype=dtype,
                            )
                        else:
                            dct_3d = torch.matmul(dct_mat, torch.matmul(t_batch, dct_mat_t))
                            low_freq = dct_3d[:, :, :LOW_FREQ_SIZE, :LOW_FREQ_SIZE].clone()
                            low_freq[:, :, 0, 0] = 0.0
                            weighted = low_freq * spectral_weight_rgb
                            flat = weighted.reshape(weighted.shape[0], -1)
                            norms = torch.norm(flat, p=2, dim=1, keepdim=True).clamp(min=1e-6)
                            normalized = (flat / norms).to(dtype=dtype)

                        all_embeddings_list.append(
                            normalized if store_device == device else normalized.to(device=store_device, dtype=store_dtype)
                        )
                        valid_records.extend(batch_records)

                        norm_cpu_np = normalized.to(dtype=torch.float16).cpu().numpy()
                        new_entries = []
                        intra_updates = []
                        for b_idx, b_rec in enumerate(batch_records):
                            emb_bytes = norm_cpu_np[b_idx:b_idx + 1].tobytes()
                            new_entries.append(
                                (str(b_rec.path), b_rec.size, b_rec.mtime, emb_bytes, b_rec.volume_id, b_rec.file_id,
                                 b_rec.prefix_hash, batch_thumbs[b_idx])
                            )
                            if b_rec.prefix_hash and b_rec.size in dup_sizes:
                                intra_updates.append(((b_rec.size, b_rec.prefix_hash), emb_bytes))
                        if intra_updates:
                            with intra_l3_lock:
                                for k_intra, v_intra in intra_updates:
                                    intra_l3.setdefault(k_intra, v_intra)
                                    intra_l3_sizes.add(k_intra[0])
                        cache_writer.add_batch(new_entries)

                        batch_records.clear()
                        batch_images.clear()
                        batch_thumbs.clear()

                    if tombstone_entries and (len(tombstone_entries) >= 512 or processed_count == uncached_total):
                        cache_writer.add_batch(tombstone_entries)
                        tombstone_entries.clear()

                    now = time.time()
                    if progress_callback and (now - last_progress_time >= 0.08 or processed_count == uncached_total):
                        last_progress_time = now
                        done_count = cached_count + processed_count
                        progress_callback(
                            f"Processing images of {done_count:,}/{total:,} files ({format_size(processed_bytes)} / {format_size(total_bytes)})...",
                            processed_count,
                            uncached_total,
                        )
                except queue.Empty:
                    if all(not t.is_alive() for t in worker_threads) and img_queue.empty():
                        break

            # Flush any remaining buffered inline hits
            _flush_inline_hits()
    finally:
        if inline_upsert_entries:
            cache_writer.add_batch(inline_upsert_entries)
            inline_upsert_entries.clear()
        if tombstone_entries:
            cache_writer.add_batch(tombstone_entries)
            tombstone_entries.clear()
        stop_event.set()
        cache_writer.close()
        for t in worker_threads:
            t.join(timeout=0.5)

    if stale_src_paths and not (stop_check and stop_check()):
        try:
            cache.cleanup_stale_paths("cache_images", stale_src_paths, active_paths)
        except Exception:
            pass

    if not all_embeddings_list:
        return [], torch.empty((0, DIM_SIZE), device=device, dtype=dtype)

    with torch.inference_mode():
        all_embeddings = torch.cat(all_embeddings_list, dim=0)
        all_embeddings_list.clear()
    return valid_records, all_embeddings
