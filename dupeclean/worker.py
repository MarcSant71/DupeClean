"""
Multithreaded worker (QThread) for asynchronous scanning without freezing the GUI.
"""

import os
import shutil
import stat
from pathlib import Path
from typing import List, Optional, Set, Tuple
import send2trash
import torch
from PySide6.QtCore import QThread, Signal

from dupeclean.core.models import FileRecord, ScanPath, ScanMode, DuplicateGroup, format_size
from dupeclean.core.error_logger import reset_scan_error_count
from dupeclean.core.scanner import crawl_directories, reset_drive_caches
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

            # In Stage 1 (discovery), total is 0 to keep the animation smooth without redundant ETA
            self.progress_stage.emit("Scanning folders...", 0, 0, 1, total_stages)

            # 1. Recursive file crawling on disk (Discovery Mode - Stage 1)
            def _crawl_cb(msg: str, count: int, tot: int):
                self.progress_stage.emit(msg, count, 0, 1, total_stages)

            folder_counts = {}
            records = crawl_directories(
                scan_paths=self.scan_paths,
                excluded_paths=self.excluded_paths,
                mode=self.mode,
                progress_callback=_crawl_cb,
                stop_check=self.isInterruptionRequested,
                folder_counts_out=folder_counts,
            )

            if self.isInterruptionRequested():
                return

            self.last_scanned_records = records
            self.folder_counts_ready.emit(folder_counts)

            if not records:
                self.scan_finished.emit([])
                return

            cache.save_folder_counts(self.scan_paths, len(records))
            total_bytes = sum(r.size for r in records)
            self.progress_stage.emit(
                f"{len(records):,} files ({format_size(total_bytes)}) found.",
                len(records),
                len(records),
                1,
                total_stages,
            )

            # 2. Execution according to Selected Mode with Persistent Cache and Stages
            groups: List[DuplicateGroup] = []

            if self.mode == ScanMode.EXACT:
                def _exact_cb(msg: str, curr: int, tot: int, st_num: int = 2):
                    self.progress_stage.emit(msg, curr, tot, st_num, 3)

                groups = find_exact_duplicates(
                    records=records,
                    progress_callback=_exact_cb,
                    stop_check=self.isInterruptionRequested,
                    cache_manager=cache
                )

            elif self.mode == ScanMode.IMAGES:
                from dupeclean.core.hardware import get_optimal_gpu_budgets
                budgets = get_optimal_gpu_budgets()
                img_batch = budgets.get("image_batch_size", 256)

                def _image_cb(msg: str, curr: int, tot: int):
                    st_num = 2 if "cache" in msg.lower() else 3
                    self.progress_stage.emit(msg, curr, tot, st_num, 4)

                valid_records, embeddings = extract_image_embeddings(
                    records=records,
                    batch_size=img_batch,
                    progress_callback=_image_cb,
                    stop_check=self.isInterruptionRequested,
                    cache_manager=cache
                )
                if not self.isInterruptionRequested() and valid_records:
                    def _cluster_img_cb(msg: str, curr: int, tot: int):
                        self.progress_stage.emit(msg, curr, tot, 4, 4)

                    groups = cluster_by_similarity(
                        records=valid_records,
                        embeddings=embeddings,
                        similarity_threshold=self.similarity_threshold,
                        mode=ScanMode.IMAGES,
                        stop_check=self.isInterruptionRequested,
                        progress_callback=_cluster_img_cb
                    )
                    groups = verify_identical_groups(
                        groups,
                        progress_callback=_cluster_img_cb,
                        stop_check=self.isInterruptionRequested,
                        # 100% means "the same picture": keep only pixel-identical files
                        identical_only=self.similarity_threshold >= IDENTICAL_ONLY_THRESHOLD - 1e-9,
                        cache_manager=cache,
                    )
                    self.progress_stage.emit("Grouping complete.", len(valid_records), len(valid_records), 4, 4)
                del embeddings
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            elif self.mode == ScanMode.VIDEOS:
                def _video_cb(msg: str, curr: int, tot: int):
                    st_num = 2 if "cache" in msg.lower() else 3
                    self.progress_stage.emit(msg, curr, tot, st_num, 4)

                valid_records, embeddings = extract_video_embeddings(
                    records=records,
                    progress_callback=_video_cb,
                    stop_check=self.isInterruptionRequested,
                    cache_manager=cache
                )
                if not self.isInterruptionRequested() and valid_records:
                    def _cluster_vid_cb(msg: str, curr: int, tot: int):
                        self.progress_stage.emit(msg, curr, tot, 4, 4)

                    groups = cluster_by_similarity(
                        records=valid_records,
                        embeddings=embeddings,
                        similarity_threshold=self.similarity_threshold,
                        mode=ScanMode.VIDEOS,
                        stop_check=self.isInterruptionRequested,
                        progress_callback=_cluster_vid_cb
                    )
                    self.progress_stage.emit("Grouping complete.", len(valid_records), len(valid_records), 4, 4)
                del embeddings
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if not self.isInterruptionRequested():
                groups = filter_reference_groups(groups)
                self.scan_finished.emit(groups)

        except Exception as e:
            try:
                from dupeclean.core.crash_logger import log_critical_crash
                ctx = {
                    "Scan Mode": getattr(self.mode, "name", str(self.mode)),
                    "Files Count": f"{len(records):,}" if "records" in locals() and records else "0"
                }
                log_critical_crash(e, context=ctx)
            except Exception:
                pass
            self.scan_error.emit(f"Error during scan: {str(e)}")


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
        records: List[FileRecord],
        mode: ScanMode,
        parent=None,
    ):
        super().__init__(parent)
        self.scan_paths = scan_paths
        self.excluded_paths = excluded_paths
        self.records = records
        self.mode = mode

    def run(self):
        try:
            if self.isInterruptionRequested():
                return
            cache = CacheManager()
            cache.prune_scanned_roots(
                self.scan_paths,
                self.excluded_paths,
                self.records,
                self.mode,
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
