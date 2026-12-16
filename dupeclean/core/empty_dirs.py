"""
Find empty folders inside the folders to scan, never touching excluded folders.

A folder is "empty" when it holds no files at all, only (possibly) other empty folders.
Only directory metadata is read (os.scandir), never file contents.
"""

import os
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

from dupeclean.core.scanner import _is_directory_link

# Hidden+system folders such as "$RECYCLE.BIN" or "System Volume Information" belong to Windows.
_FILE_ATTRIBUTE_SYSTEM = 0x4

_IS_NT = os.name == "nt"


def _norm(p: str) -> str:
    s = os.path.normpath(p).rstrip("\\/")
    return s.lower() if _IS_NT else s


def _norm_variants(path: Path) -> Set[str]:
    """Normalized forms of a path as typed and as resolved (a mapped drive may resolve to its UNC path)."""
    out: Set[str] = set()
    try:
        out.add(_norm(os.path.abspath(str(path))))
    except (OSError, ValueError):
        pass
    try:
        out.add(_norm(str(path.resolve())))
    except (OSError, RuntimeError, ValueError):
        pass
    out.discard("")
    return out


def find_empty_dirs(
    roots: Iterable[Path],
    excluded_paths: Iterable[Path],
    progress_callback: Optional[Callable[[int, int], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> List[str]:
    """
    Return every empty folder below the given roots, deepest first (the order to remove them in).

    Never returned: the roots themselves, excluded folders and anything inside them, folders that
    contain an excluded folder or another root, directory links (junctions/symlinks), Windows system
    folders, and folders that could not be listed (treated as not empty).
    """
    excl_exact: Set[str] = set()
    for p in excluded_paths:
        excl_exact |= _norm_variants(Path(p))
    excl_prefixes: Tuple[str, ...] = tuple(e + os.sep for e in excl_exact)

    def _is_excluded(norm_path: str) -> bool:
        return norm_path in excl_exact or norm_path.startswith(excl_prefixes)

    root_list: List[str] = []
    protected: Set[str] = set()
    for r in roots:
        variants = _norm_variants(Path(r))
        if not variants or any(_is_excluded(v) for v in variants):
            continue
        protected |= variants
        root_list.append(os.path.normpath(os.path.abspath(str(r))))

    empty_set: Set[str] = set()
    result: List[str] = []
    visited: Set[str] = set()
    checked = 0
    last_report = 0.0

    def _report(force: bool = False) -> None:
        nonlocal last_report
        if progress_callback is None:
            return
        now = time.monotonic()
        if force or now - last_report >= 0.1:
            last_report = now
            progress_callback(checked, len(result))

    for root in root_list:
        if _norm(root) in visited:
            continue
        # Post-order walk with an explicit stack: deep trees never hit the recursion limit.
        has_content: Dict[str, bool] = {}
        children: Dict[str, List[str]] = {}
        stack: List[Tuple[str, bool]] = [(root, False)]
        while stack:
            if stop_check and stop_check():
                return result
            path, expanded = stack.pop()
            key = _norm(path)
            if expanded:
                subs = children.pop(path, [])
                full = has_content.pop(path, True) or any(_norm(s) not in empty_set for s in subs)
                if not full and key not in protected:
                    empty_set.add(key)
                    result.append(path)
                continue

            if key in visited:
                continue
            visited.add(key)
            checked += 1
            content = False
            subs: List[str] = []
            try:
                with os.scandir(path) as it:
                    for entry in it:
                        try:
                            if not entry.is_dir(follow_symlinks=False):
                                content = True  # a file (of any size) or another non-folder item
                                continue
                            if _IS_NT and _is_directory_link(entry):
                                content = True
                                continue
                            sub_key = _norm(entry.path)
                            if _is_excluded(sub_key) or sub_key in protected:
                                content = True
                                continue
                            if _IS_NT:
                                attrs = getattr(entry.stat(follow_symlinks=False), "st_file_attributes", 0)
                                if attrs & _FILE_ATTRIBUTE_SYSTEM:
                                    content = True
                                    continue
                            subs.append(entry.path)
                        except OSError:
                            content = True
            except OSError:
                content = True  # unreadable folder: never treat it as empty

            has_content[path] = content
            children[path] = subs
            stack.append((path, True))
            stack.extend((s, False) for s in subs)
            _report()

    _report(force=True)
    return result

