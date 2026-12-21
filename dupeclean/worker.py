"""
Multithreaded worker (QThread) for asynchronous scanning without freezing the GUI.
"""

import os
import shutil
import stat
import time
from pathlib import Path
from typing import List, Optional, Set, Tuple
import send2trash
import torch
from PySide6.QtCore import QThread, Signal

from dupeclean.core.models import FileRecord, ScanPath, ScanMode, DuplicateGroup, format_size
from dupeclean.core.error_logger import reset_scan_error_count
from dupeclean.core.scanner import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, crawl_directories, reset_drive_caches
from dupeclean.core.hasher_exact import find_exact_duplicates
from dupeclean.core.hasher_image import extract_image_embeddings
from dupeclean.core.hasher_video import extract_video_embeddings
from dupeclean.core.matcher import cluster_by_similarity, filter_reference_groups
from dupeclean.core.pixel_verify import IDENTICAL_ONLY_THRESHOLD, verify_identical_groups
from dupeclean.core.cache import CacheManager


class ScanWorker(QThread):
    """Execute scanning and GPU processing in the background with multi-stage telemetry."""
    
    progress_stage = Signal(str, "qint64", "qint64", int, int)           # (message, current_item, total_items, stage_num, total_stages)
    folder_counts_ready = Signal(dict)                                   # ({folder_path: file_count})
    scan_finished = Signal(list)                               # (List[DuplicateGroup])
    scan_error = Signal(str)

    def __init__(
        self,
        scan_paths: List[ScanPath],
        excluded_paths: List[Path],
        mode: ScanMode,
        similarity_threshold: float = 0.85,
        parent=None
    ):
        super().__init__(parent)
        self.scan_paths = scan_paths
        self.excluded_paths = excluded_paths
        self.mode = mode
        self.similarity_threshold = similarity_threshold
        self.last_scanned_records: List[FileRecord] = []

    def run(self):
        try:
            reset_scan_error_count()
            # Disks may have been swapped since the last scan: classify every drive letter afresh
            reset_drive_caches()
            total_stages = 3 if self.mode == ScanMode.EXACT else 4
            cache = CacheManager()

            records = self._crawl(self.mode, total_stages, cache)
            if records is None:
                return
            if not records:
                self.scan_finished.emit([])
                return

            # 2. Execution according to Selected Mode with Persistent Cache and Stages
            def _emit(msg: str, curr: int, tot: int, stage: int):
                self.progress_stage.emit(msg, curr, tot, stage, total_stages)

            if self.mode == ScanMode.EXACT:
                groups = self._run_exact(records, cache, _emit)
            elif self.mode == ScanMode.IMAGES:
                groups = self._run_images(records, cache, _emit)
            else:
                groups = self._run_videos(records, cache, _emit)

            if not self.isInterruptionRequested():
                groups = filter_reference_groups(groups, self._reference_mode())
                self.scan_finished.emit(groups)

        except Exception as e:
            self._report_crash(e, locals().get("records"))

    def _reference_mode(self) -> bool:
        """True when any scanned folder is a Reference folder: only groups with a reference file are shown."""
        return any(getattr(sp, "is_reference", False) for sp in self.scan_paths)

    def _prune_to_reference(self) -> bool:
        """Skip reads and comparisons that can only yield groups hidden in reference mode."""
        return self._reference_mode()

    def _report_crash(self, e: Exception, records: Optional[List[FileRecord]]) -> None:
        try:
            from dupeclean.core.crash_logger import log_critical_crash
            ctx = {
                "Scan Mode": getattr(self.mode, "name", str(self.mode)),
                "Files Count": f"{len(records):,}" if records else "0",
            }
            log_critical_crash(e, context=ctx)
        except Exception:
            pass
        self.scan_error.emit(f"Error during scan: {str(e)}")

    def _crawl(self, mode: ScanMode, total_stages: int, cache: CacheManager) -> Optional[List[FileRecord]]:
        """Stage 1: list the folders (no file contents are read). None when stopped."""
        # In Stage 1 (discovery), total is 0 to keep the animation smooth without redundant ETA
        self.progress_stage.emit("Scanning folders...", 0, 0, 1, total_stages)

        def _crawl_cb(msg: str, count: int, tot: int):
            self.progress_stage.emit(msg, count, 0, 1, total_stages)

        folder_counts = {}
        records = crawl_directories(
            scan_paths=self.scan_paths,
            excluded_paths=self.excluded_paths,
            mode=mode,
            progress_callback=_crawl_cb,
            stop_check=self.isInterruptionRequested,
            folder_counts_out=folder_counts,
        )
        if self.isInterruptionRequested():
            return None

        self.last_scanned_records = records
        self.folder_counts_ready.emit(folder_counts)
        if records:
            cache.save_folder_counts(self.scan_paths, len(records))
            total_bytes = sum(r.size for r in records)
            self.progress_stage.emit(
                f"{len(records):,} files ({format_size(total_bytes)}) found.",
                len(records),
                len(records),
                1,
                total_stages,
            )
        return records

    def _run_exact(self, records: List[FileRecord], cache: CacheManager, emit) -> List[DuplicateGroup]:
        """Stages 2-3 of Duplicate Files; emit(msg, curr, tot, stage) gets stage 2 or 3."""
        def _exact_cb(msg: str, curr: int, tot: int, st_num: int = 2):
            emit(msg, curr, tot, st_num)

        return find_exact_duplicates(
            records=records,
            progress_callback=_exact_cb,
            stop_check=self.isInterruptionRequested,
            cache_manager=cache,
            reference_mode=self._prune_to_reference(),
        )

    def _run_images(
        self, records: List[FileRecord], cache: CacheManager, emit, group: bool = True
    ) -> List[DuplicateGroup]:
        """Stages 2-4 of Similar Images; emit(msg, curr, tot, stage) gets stage 2, 3 or 4."""
        from dupeclean.core.hardware import get_optimal_gpu_budgets
        budgets = get_optimal_gpu_budgets()
        img_batch = budgets.get("image_batch_size", 256)

        def _image_cb(msg: str, curr: int, tot: int):
            emit(msg, curr, tot, 2 if "cache" in msg.lower() else 3)

        groups: List[DuplicateGroup] = []
        valid_records, embeddings = extract_image_embeddings(
            records=records,
            batch_size=img_batch,
            progress_callback=_image_cb,
            stop_check=self.isInterruptionRequested,
            cache_manager=cache
        )
        if group and not self.isInterruptionRequested() and valid_records:
            def _cluster_img_cb(msg: str, curr: int, tot: int):
                emit(msg, curr, tot, 4)

            groups = cluster_by_similarity(
                records=valid_records,
                embeddings=embeddings,
                similarity_threshold=self.similarity_threshold,
                mode=ScanMode.IMAGES,
                stop_check=self.isInterruptionRequested,
                progress_callback=_cluster_img_cb,
                reference_mode=self._prune_to_reference(),
            )
            groups = verify_identical_groups(
                groups,
                progress_callback=_cluster_img_cb,
                stop_check=self.isInterruptionRequested,
                # 100% means "the same picture": keep only pixel-identical files
                identical_only=self.similarity_threshold >= IDENTICAL_ONLY_THRESHOLD - 1e-9,
                cache_manager=cache,
            )
            emit("Grouping complete.", len(valid_records), len(valid_records), 4)
        del embeddings
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return groups

    def _run_videos(
        self, records: List[FileRecord], cache: CacheManager, emit, group: bool = True
    ) -> List[DuplicateGroup]:
        """Stages 2-4 of Similar Videos; emit(msg, curr, tot, stage) gets stage 2, 3 or 4."""
        def _video_cb(msg: str, curr: int, tot: int):
            emit(msg, curr, tot, 2 if "cache" in msg.lower() else 3)

        groups: List[DuplicateGroup] = []
        valid_records, embeddings = extract_video_embeddings(
            records=records,
            progress_callback=_video_cb,
            stop_check=self.isInterruptionRequested,
            cache_manager=cache
        )
        if group and not self.isInterruptionRequested() and valid_records:
            def _cluster_vid_cb(msg: str, curr: int, tot: int):
                emit(msg, curr, tot, 4)

            groups = cluster_by_similarity(
                records=valid_records,
                embeddings=embeddings,
                similarity_threshold=self.similarity_threshold,
                mode=ScanMode.VIDEOS,
                stop_check=self.isInterruptionRequested,
                progress_callback=_cluster_vid_cb,
                reference_mode=self._prune_to_reference(),
            )
            emit("Grouping complete.", len(valid_records), len(valid_records), 4)
        del embeddings
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return groups


class FullScanWorker(ScanWorker):
    """
    Full Scan: run Duplicate Files, Similar Images and Similar Videos one after another to fill the
    cache of all three modes, so the next scan in any mode is answered from the cache.

    The folders are listed once (the Duplicate Files listing holds every image and video too) instead of
    three times. Similar Images also groups and pixel-verifies at the current slider value, which caches
    the thumbnails a later Similar Images scan at that value would otherwise read from disk. Similar Videos
    stops after analyzing the videos: grouping them reads nothing and only takes time.
    """

    # Stage plan shown to the user: Scanning folders, then 2 + 3 + 2 stages for the three modes
    MODE_STAGES = (
        (ScanMode.EXACT, "Duplicate Files", {2: 2, 3: 3}),
        (ScanMode.IMAGES, "Similar Images", {2: 4, 3: 5, 4: 6}),
        (ScanMode.VIDEOS, "Similar Videos", {2: 7, 3: 8, 4: 8}),
    )
    TOTAL_STAGES = 8

    @classmethod
    def mode_for_stage(cls, stage: int) -> ScanMode:
        """The mode running at a given stage (stage 1, listing the folders, belongs to Duplicate Files)."""
        for mode, _, stage_map in cls.MODE_STAGES:
            if stage <= max(stage_map.values()):
                return mode
        return cls.MODE_STAGES[-1][0]

    full_scan_finished = Signal(object)  # {ScanMode: {"files": int, "groups": int}} (enum keys: not a QVariantMap)

    def __init__(self, scan_paths: List[ScanPath], excluded_paths: List[Path], similarity_threshold: float, parent=None):
        super().__init__(scan_paths, excluded_paths, ScanMode.EXACT, similarity_threshold, parent=parent)
        # (mode, records) of every mode that finished, for the post-scan cache pruning
        self.records_by_mode: List[Tuple[ScanMode, List[FileRecord]]] = []

    def _prune_to_reference(self) -> bool:
        # Full Scan exists to fill the cache of every file, so it reads and compares everything
        return False

    def run(self):
        with _KeepSystemAwake():
            self._run_all()

    def _run_all(self):
        try:
            reset_scan_error_count()
            reset_drive_caches()
            cache = CacheManager()
            all_records = self._crawl(ScanMode.EXACT, self.TOTAL_STAGES, cache)
            if all_records is None:
                return

            summary = {}
            for mode, label, stage_map in self.MODE_STAGES:
                if self.isInterruptionRequested():
                    return
                self.mode = mode
                if mode == ScanMode.EXACT:
                    records = all_records
                else:
                    exts = IMAGE_EXTENSIONS if mode == ScanMode.IMAGES else VIDEO_EXTENSIONS
                    records = [r for r in all_records if r.ext in exts]

                def _emit(msg: str, curr: int, tot: int, stage: int, label=label, stage_map=stage_map):
                    self.progress_stage.emit(
                        f"{label} - {msg}", curr, tot, stage_map.get(stage, stage), self.TOTAL_STAGES
                    )

                groups: List[DuplicateGroup] = []
                if records:
                    if mode == ScanMode.EXACT:
                        groups = self._run_exact(records, cache, _emit)
                    elif mode == ScanMode.IMAGES:
                        groups = self._run_images(records, cache, _emit)
                    else:
                        groups = self._run_videos(records, cache, _emit, group=False)
                if self.isInterruptionRequested():
                    return
                self.records_by_mode.append((mode, records))
                summary[mode] = {
                    "files": len(records),
                    "groups": len(filter_reference_groups(groups, self._reference_mode())) if groups else 0,
                }
                del groups

            self.full_scan_finished.emit(summary)
        except Exception as e:
            self._report_crash(e, locals().get("all_records"))


class _KeepSystemAwake:
    """Keep Windows from sleeping (the screen may still turn off) while an unattended scan runs."""

    _ES_CONTINUOUS = 0x80000000
    _ES_SYSTEM_REQUIRED = 0x00000001

    def __enter__(self):
        self._set(self._ES_CONTINUOUS | self._ES_SYSTEM_REQUIRED)
        return self

    def __exit__(self, *exc):
        self._set(self._ES_CONTINUOUS)
        return False

    @staticmethod
    def _set(flags: int) -> None:
        # The request belongs to the calling thread, so enter and exit must run on the same thread
        if os.name != "nt":
            return
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint32(flags))
        except Exception:
            pass


def _win_extended_path(path: Path) -> str:
    """Prefix long/trailing-dot/trailing-space Windows paths with \\\\?\\ so Win32 file ops never fail."""
    p_str = os.path.abspath(str(path))
    if os.name == "nt" and not p_str.startswith("\\\\?\\"):
        if p_str.startswith("\\\\"):
            return "\\\\?\\UNC\\" + p_str[2:]
        if len(p_str) >= 248 or p_str.endswith((" ", ".")):
            return "\\\\?\\" + p_str
    return p_str


def _permanent_delete_file(path: Path) -> None:
    """Permanently delete a file on disk, handling read-only flags, special chars, and long paths."""
    target = _win_extended_path(path)
    try:
        os.unlink(target)
    except FileNotFoundError:
        pass
    except PermissionError:
        # Clear read-only attribute (common on SD cards / camera backups) and retry
        os.chmod(target, stat.S_IWRITE)
        os.unlink(target)


class FileActionWorker(QThread):
    """Execute file actions (trash, permanent delete, or move) in the background without freezing the UI."""

    progress = Signal(str, "qint64", "qint64")  # (status_msg, current_count, total_count)
    finished_action = Signal(set, list)        # (deleted_paths_set, errors_list)

    def __init__(
        self,
        paths: List[Path],
        action: str,  # 'trash', 'delete', 'move'
        dest_dir: Optional[Path] = None,
        parent=None,
        cache_manager: Optional[CacheManager] = None,
    ):
        super().__init__(parent)
        self.paths = paths
        self.action = action
        self.dest_dir = dest_dir
        self.cache_manager = cache_manager

    def run(self):
        deleted_set: Set[Path] = set()
        removed_paths: List[Path] = []
        moved_pairs: List[Tuple[Path, Path]] = []
        errors: List[str] = []
        total = len(self.paths)

        verb_map = {
            "trash": "Moving to Recycle Bin",
            "delete": "Permanently deleting",
            "move": "Moving files"
        }
        verb = verb_map.get(self.action, "Processing")

        for idx, path in enumerate(self.paths, 1):
            if self.isInterruptionRequested():
                break

            try:
                if self.action == "trash":
                    send2trash.send2trash(str(path))
                    deleted_set.add(path)
                    removed_paths.append(path)
                elif self.action == "delete":
                    _permanent_delete_file(path)
                    deleted_set.add(path)
                    removed_paths.append(path)
                elif self.action == "move" and self.dest_dir:
                    target = self.dest_dir / path.name
                    if target.exists():
                        stem = path.stem
                        suffix = path.suffix
                        c = 1
                        while target.exists():
                            target = self.dest_dir / f"{stem}_dup{c}{suffix}"
                            c += 1
                    shutil.move(str(path), str(target))
                    deleted_set.add(path)
                    moved_pairs.append((path, target))
            except Exception as e:
                errors.append(f"{path.name}: {str(e)}")

            # Emit periodic telemetry (every 20 files or at endpoints) to keep the event loop light at 60fps
            if idx % 20 == 0 or idx == total or idx == 1:
                self.progress.emit(f"{verb} ({idx:,}/{total:,}) - {path.name}", idx, total)

        if removed_paths or moved_pairs:
            try:
                cache = self.cache_manager or CacheManager()
                if removed_paths:
                    cache.remove_paths(removed_paths)
                if moved_pairs:
                    cache.relocate_paths(moved_pairs)
            except Exception:
                pass

        self.finished_action.emit(deleted_set, errors)


class CacheMaintenanceWorker(QThread):
    """Run post-scan orphan pruning and WAL checkpoint asynchronously without blocking the UI."""

    def __init__(
        self,
        scan_paths: List[ScanPath],
        excluded_paths: List[Path],
        records_by_mode: List[Tuple[ScanMode, List[FileRecord]]],
        parent=None,
    ):
        super().__init__(parent)
        self.scan_paths = scan_paths
        self.excluded_paths = excluded_paths
        self.records_by_mode = records_by_mode

    def run(self):
        try:
            if self.isInterruptionRequested():
                return
            cache = CacheManager()
            for mode, records in self.records_by_mode:
                if self.isInterruptionRequested():
                    return
                cache.prune_scanned_roots(
                    self.scan_paths,
                    self.excluded_paths,
                    records,
                    mode,
                    stop_check=self.isInterruptionRequested,
                )
            if not self.isInterruptionRequested():
                cache.checkpoint()
        except Exception:
            pass


class CacheClearWorker(QThread):
    """Clears the persistent SQLite cache in the background without freezing the UI."""

    finished_clear = Signal(bool, str)  # (success, error_message)

    def run(self):
        try:
            cache = CacheManager()
            cache.clear()
            self.finished_clear.emit(True, "")
        except Exception as e:
            self.finished_clear.emit(False, str(e))


class EmptyFolderWorker(QThread):
    """
    Find empty folders inside the folders to scan (skipping excluded folders), or remove a list found
    earlier. Removal uses os.rmdir, which Windows refuses for a folder that is not empty, so a folder
    that got a file after it was found is kept instead of losing that file.
    """

    progress = Signal(str, "qint64", "qint64")  # (status_msg, current, total); total 0 while searching
    found = Signal(list)                 # (empty folder paths, deepest first)
    removed = Signal(list, list)         # (removed paths, errors)

    def __init__(
        self,
        roots: List[Path],
        excluded_paths: List[Path],
        to_remove: Optional[List[str]] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.roots = roots
        self.excluded_paths = excluded_paths
        self.to_remove = to_remove

    def run(self):
        if self.to_remove is None:
            self._find()
        else:
            self._remove()

    def _find(self):
        from dupeclean.core.empty_dirs import find_empty_dirs

        def _cb(checked: int, empty: int):
            self.progress.emit(f"Looking for empty folders... ({checked:,} folders checked, {empty:,} empty)", 0, 0)

        try:
            result = find_empty_dirs(
                self.roots, self.excluded_paths, progress_callback=_cb, stop_check=self.isInterruptionRequested
            )
        except Exception:
            result = []
        if not self.isInterruptionRequested():
            self.found.emit(result)

    def _remove(self):
        removed: List[str] = []
        errors: List[str] = []
        total = len(self.to_remove)
        for idx, path_str in enumerate(self.to_remove, 1):
            if self.isInterruptionRequested():
                break
            target = _win_extended_path(Path(path_str))
            try:
                try:
                    os.rmdir(target)
                except PermissionError:
                    # Read-only folders (common on camera cards / copied discs) refuse removal until cleared
                    os.chmod(target, stat.S_IWRITE)
                    os.rmdir(target)
                removed.append(path_str)
            except FileNotFoundError:
                removed.append(path_str)
            except OSError as e:
                errors.append(f"{path_str}: {e.strerror or e}")
            if idx % 50 == 0 or idx == total:
                self.progress.emit(f"Deleting empty folders... ({idx:,}/{total:,})", idx, total)
        self.removed.emit(removed, errors)


class BestVersionWorker(QThread):
    """
    Replace with Best Version. Without upgrades: plan them for the result groups (reads only the image
    headers the cache does not have yet). With upgrades: copy each best version over its worse copy and
    update the cache so the next scan reads nothing.
    """

    progress = Signal(str, "qint64", "qint64")
    planned = Signal(object)        # List[Upgrade], or None when stopped
    replaced = Signal(list, list)   # (List[Replaced], errors)

    def __init__(self, groups: Optional[list] = None, upgrades: Optional[list] = None, parent=None):
        super().__init__(parent)
        self.groups = groups
        self.upgrades = upgrades

    def run(self):
        from dupeclean.core.best_version import plan_upgrades, replace_with_best

        if self.upgrades is None:
            def _cb(done: int, total: int):
                self.progress.emit(f"Reading image sizes ({done:,}/{total:,})...", done, total)

            try:
                cache = CacheManager()
            except Exception:
                cache = None
            try:
                plan = plan_upgrades(self.groups or [], cache, _cb, self.isInterruptionRequested)
            except Exception:
                plan = None
            self.planned.emit(plan)
            return

        def _cb2(done: int, total: int):
            self.progress.emit(f"Replacing with the best version ({done:,}/{total:,})...", done, total)

        done, errors = replace_with_best(self.upgrades, self.isInterruptionRequested, _cb2)
        if done:
            try:
                CacheManager().copy_rows_for_replaced(
                    [(r.old_path, r.new_path, r.best_path, r.size, r.mtime) for r in done]
                )
            except Exception:
                pass  # the next scan reads these files again
        self.replaced.emit(done, errors)


class RenameApplyWorker(QThread):
    """
    Rename files for the Rename tool (or undo the last rename), then move their cache rows to the new
    names so the next scan reads nothing again. The renames done are saved as the new undo log; an undo
    clears it.
    """

    progress = Signal(str, "qint64", "qint64")  # (status_msg, current, total)
    renamed = Signal(list, list)                # ([(old path, new path)], errors)

    def __init__(self, moves: list, undo: bool = False, parent=None):
        super().__init__(parent)
        self.moves = moves
        self.undo = undo

    def run(self):
        from dupeclean.core.renamer import UNDO_FILE_NAME, apply_moves, save_undo_log
        from dupeclean.core.cache import get_default_cache_db_path

        verb = "Undoing rename" if self.undo else "Renaming"
        last = [0.0]

        def _cb(current: int, total: int):
            now = time.monotonic()
            if now - last[0] >= 0.1 or current == total:
                last[0] = now
                self.progress.emit(f"{verb}... ({current:,}/{total:,})", current, total)

        done, errors = apply_moves(self.moves, stop_check=self.isInterruptionRequested, progress_callback=_cb)

        try:
            log_path = get_default_cache_db_path().parent / UNDO_FILE_NAME
            if self.undo:
                log_path.unlink(missing_ok=True)
            elif done:
                save_undo_log(log_path, done)
        except Exception as e:
            if not self.undo:
                errors.append(f"The undo list could not be saved: {e}")

        if done:
            try:
                CacheManager().rename_paths(done)
            except Exception:
                pass  # the next scan finds the files again through their NTFS file id

        self.renamed.emit(done, errors)


class RenameListWorker(QThread):
    """List the files of the Folders to Scan for the Rename tool: directory entries only, no file is opened."""

    progress = Signal(str)
    listed = Signal(object)  # FolderListing, or None when stopped

    def __init__(self, scan_paths: List[ScanPath], excluded_paths: List[Path], parent=None):
        super().__init__(parent)
        self.scan_paths = scan_paths
        self.excluded_paths = excluded_paths

    def run(self):
        from dupeclean.core.renamer import list_files_to_rename

        last = [0.0]

        def _cb(folders: int, files: int):
            now = time.monotonic()
            if now - last[0] >= 0.1:
                last[0] = now
                self.progress.emit(f"Listing files... ({folders:,} folders, {files:,} files)")

        try:
            listing = list_files_to_rename(
                [(sp.path, sp.is_reference) for sp in self.scan_paths],
                self.excluded_paths,
                stop_check=self.isInterruptionRequested,
                progress_callback=_cb,
            )
        except Exception:
            listing = None
        self.listed.emit(None if self.isInterruptionRequested() else listing)
