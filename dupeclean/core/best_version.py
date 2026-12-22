"""
Best version of a photo: in a group of identical images (the same photo saved at other sizes or JPEG
qualities), find the best copy and plan to copy it over the worse ones.

Which copy is better:
1. More pixels (width x height) wins: more resolution is more detail.
2. Same pixels and same format: the larger file wins (less compression), if it is at least MIN_SIZE_GAIN
   larger; a smaller gap can be only metadata, so neither copy wins.
3. Same pixels, different formats: neither wins. Size says nothing there: a JPG converted from a HEIC
   photo, or a PNG made from a JPG, is larger than its original without being better.

Not detectable from the header: an enlarged photo (more pixels, no more detail) and a poor JPEG saved
again at a higher quality (larger, no more detail) still count as better.

Safety: only groups whose files are pixel-identical (100%, see pixel_verify) are used, so crops, edits
and watermarks never count as a better version; copies with another aspect ratio (a crop or a stretch)
are left out too. Files in Reference folders are never replaced. When the worse copy has a date taken
(EXIF) and the better one has none, replacing it would lose that date: the file is reported as such and
not selected on its own.

Width, height and the date-taken flag come from the image header (a few KB, no decode). They are kept in
the image cache, so each file's header is read once.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from dupeclean.core.models import DuplicateGroup, FileRecord

IDENTICAL_SIM = 0.9999        # groups the results table shows as 100.0%
MIN_SIZE_GAIN = 0.05          # same pixels: the better file is at least 5% larger
MAX_ASPECT_DIFF = 0.01        # 1%: 3:2 vs 3:2 after rounding; a crop or stretch differs more

_EXIF_ORIENTATION = 274
_EXIF_DATETIME = 306
_EXIF_IFD = 0x8769
_EXIF_DATETIME_ORIGINAL = 36867
_EXIF_DATETIME_DIGITIZED = 36868


@dataclass(frozen=True)
class ImageInfo:
    width: int       # as displayed (EXIF rotation applied)
    height: int
    has_date: bool   # EXIF date taken (or date/time) present

    @property
    def pixels(self) -> int:
        return self.width * self.height

    def encode(self) -> str:
        return f"{self.width}x{self.height}:{int(self.has_date)}"

    @staticmethod
    def decode(text: Optional[str]) -> Optional["ImageInfo"]:
        try:
            dims, date = str(text).split(":")
            w, h = dims.split("x")
            return ImageInfo(int(w), int(h), date == "1")
        except (ValueError, AttributeError):
            return None


def read_image_info(path) -> Optional[ImageInfo]:
    """Width, height and date-taken flag from the image header; None when it cannot be read."""
    from PIL import Image
    from dupeclean.core.hasher_image import ensure_heif_registered

    ensure_heif_registered()
    try:
        with Image.open(path) as img:
            w, h = img.size
            exif = img.getexif()
            if exif.get(_EXIF_ORIENTATION, 1) in (5, 6, 7, 8):
                w, h = h, w
            has_date = bool(exif.get(_EXIF_DATETIME))
            if not has_date:
                try:
                    sub = exif.get_ifd(_EXIF_IFD)
                    has_date = bool(sub.get(_EXIF_DATETIME_ORIGINAL) or sub.get(_EXIF_DATETIME_DIGITIZED))
                except Exception:
                    pass
        if w <= 0 or h <= 0:
            return None
        return ImageInfo(int(w), int(h), has_date)
    except Exception:
        return None


def load_image_infos(
    records: Sequence[FileRecord],
    cache_manager=None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Optional[Dict[str, ImageInfo]]:
    """Info by path: from the cache first, then the header of the files that have none (read once and
    stored). None if stopped."""
    infos: Dict[str, ImageInfo] = {}
    if cache_manager is not None:
        try:
            for path, text in cache_manager.get_image_infos(records).items():
                info = ImageInfo.decode(text)
                if info is not None:
                    infos[path] = info
        except Exception:
            pass

    missing = [r for r in records if str(r.path) not in infos]
    if not missing:
        return infos
    total = len(missing)
    to_store: List[Tuple[str, int, float, str]] = []
    workers = max(2, min(8, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [(r, pool.submit(read_image_info, r.path)) for r in missing]
        for done, (rec, fut) in enumerate(futures, 1):
            if stop_check and stop_check():
                for _, f in futures:
                    f.cancel()
                return None
            info = fut.result()
            if info is not None:
                infos[str(rec.path)] = info
                to_store.append((str(rec.path), rec.size, rec.mtime, info.encode()))
            if progress_callback and (done == total or done % 16 == 0):
                progress_callback(done, total)
    if cache_manager is not None and to_store:
        try:
            cache_manager.save_image_infos(to_store)
        except Exception:
            pass
    return infos


@dataclass
class Upgrade:
    """A worse copy and the best copy of the same photo."""
    target: FileRecord
    best: FileRecord
    loses_date: bool   # the target has a date taken, the best copy has none


def _aspect(info: ImageInfo) -> float:
    return info.width / info.height


def is_better(a: ImageInfo, a_size: int, b: ImageInfo, b_size: int, same_format: bool = True) -> bool:
    """True when copy a is clearly better than copy b of the same photo."""
    if a.pixels != b.pixels:
        return a.pixels > b.pixels
    return same_format and a_size >= b_size * (1.0 + MIN_SIZE_GAIN)


def plan_group(group: DuplicateGroup, infos: Dict[str, ImageInfo]) -> List[Upgrade]:
    """Upgrades in one group: every non-Reference copy with a clearly better copy, and the best of those."""
    if group.similarity < IDENTICAL_SIM or len(group.files) < 2:
        return []
    known = [(rec, infos.get(str(rec.path))) for rec in group.files]
    if any(info is None for _rec, info in known):
        return []  # a copy we cannot measure might be the best one
    out: List[Upgrade] = []
    for rec, info in known:
        if rec.is_reference:
            continue
        fmt = _ext_key(rec.path.suffix)
        # (pixels, same format as this copy, size): the last two only choose among equal pixels
        better = [
            ((c_info.pixels, same, c_rec.size), c_rec, c_info)
            for c_rec, c_info in known
            for same in (_ext_key(c_rec.path.suffix) == fmt,)
            if c_rec is not rec
            and abs(_aspect(info) - _aspect(c_info)) <= MAX_ASPECT_DIFF * _aspect(c_info)
            and is_better(c_info, c_rec.size, info, rec.size, same)
        ]
        if not better:
            continue
        _rank, best_rec, best_info = max(better, key=lambda x: x[0])
        out.append(Upgrade(rec, best_rec, info.has_date and not best_info.has_date))
    return out


def plan_upgrades(
    groups: Sequence[DuplicateGroup],
    cache_manager=None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Optional[List[Upgrade]]:
    """Upgrades across the results; None if stopped while reading headers."""
    candidates = [g for g in groups if g.similarity >= IDENTICAL_SIM and len(g.files) > 1]
    seen = set()
    records: List[FileRecord] = []
    for g in candidates:
        for rec in g.files:
            key = str(rec.path)
            if key not in seen:
                seen.add(key)
                records.append(rec)
    infos = load_image_infos(records, cache_manager, progress_callback, stop_check)
    if infos is None:
        return None
    out: List[Upgrade] = []
    for g in candidates:
        out.extend(plan_group(g, infos))
    return out


# ----------------------------------------------------------------------------------------------
# Replacing on disk
# ----------------------------------------------------------------------------------------------
_SAME_EXT = {".jpeg": ".jpg", ".jpe": ".jpg", ".tiff": ".tif", ".heif": ".heic"}


def _ext_key(ext: str) -> str:
    ext = ext.lower()
    return _SAME_EXT.get(ext, ext)


def target_name(target_path: str, best_path: str) -> str:
    """Final name: the worse copy's name, with the best copy's extension when the formats differ
    (photo.jpg replaced by a PNG becomes photo.png; .jpg and .jpeg count as the same)."""
    folder, name = os.path.split(target_path)
    stem, ext = os.path.splitext(name)
    best_ext = os.path.splitext(best_path)[1]
    if _ext_key(ext) == _ext_key(best_ext):
        return target_path
    return os.path.join(folder, stem + best_ext)


@dataclass
class Replaced:
    old_path: str      # the worse copy (now in the Recycle Bin)
    new_path: str      # same place, best copy's content (extension may differ)
    best_path: str
    size: int
    mtime: float


def replace_with_best(
    upgrades: Sequence[Upgrade],
    stop_check: Optional[Callable[[], bool]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Tuple[List[Replaced], List[str]]:
    """
    For each upgrade: copy the best copy next to the worse one under a temporary name, give it the worse
    copy's dates, send the worse copy to the Recycle Bin, then give the new file its final name. A step
    that fails leaves the worse copy where it was.
    """
    import shutil
    import send2trash

    done: List[Replaced] = []
    errors: List[str] = []
    total = len(upgrades)
    token = os.urandom(4).hex()
    for i, up in enumerate(upgrades, 1):
        if stop_check and stop_check():
            break
        src, dst = str(up.best.path), str(up.target.path)
        final = target_name(dst, src)
        folder = os.path.dirname(dst)
        temp = os.path.join(folder, f"~dupeclean-{token}-{i}.tmp")
        try:
            if final != dst and os.path.lexists(final):
                raise FileExistsError(f"{os.path.basename(final)} already exists")
            st = os.stat(dst)
            shutil.copyfile(src, temp)
            os.utime(temp, ns=(st.st_atime_ns, st.st_mtime_ns))
        except Exception as e:
            _remove_quietly(temp)
            errors.append(f"{dst}: {_reason(e)}")
            _progress(progress_callback, i, total)
            continue
        try:
            send2trash.send2trash(dst)
        except Exception as e:
            _remove_quietly(temp)
            errors.append(f"{dst}: could not be sent to the Recycle Bin ({_reason(e)})")
            _progress(progress_callback, i, total)
            continue
        try:
            os.rename(temp, final)
        except OSError as e:
            errors.append(f"{dst}: replaced, but left as {os.path.basename(temp)} ({_reason(e)})")
            _progress(progress_callback, i, total)
            continue
        done.append(Replaced(dst, final, src, os.path.getsize(final), st.st_mtime))
        _progress(progress_callback, i, total)
    return done, errors


def _progress(cb, i: int, total: int) -> None:
    if cb and (i % 5 == 0 or i == total):
        cb(i, total)


def _reason(e: Exception) -> str:
    return getattr(e, "strerror", None) or str(e) or type(e).__name__


def _remove_quietly(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass
