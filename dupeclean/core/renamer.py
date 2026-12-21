"""
Batch rename: list the files of the Folders to Scan and plan their new names from a few rules.

build_plan only computes names (pure logic, no file is opened or renamed): the UI shows the plan as a
preview, and apply_moves renames the files once confirmed (safe order, nothing overwritten). Rules run in this order on each file's name without its extension (the extension is kept):

1. Normalize (optional): repair names damaged by encoding mix-ups and replace what cannot be repaired
   with "_" (see normalize_stem).
2. Find / replace.
3. Numbering (optional): a pattern such as "{base}{n}" renumbers every series without holes.
4. Upper / lower / title case.

Files that share a name in a folder (photo.jpg + photo.xmp, RAW + JPG pairs) are numbered together, so
they keep matching. Conflicts (two files ending with the same name, or a name another file in the
folder already has) are flagged instead of renamed.
"""

from __future__ import annotations

import os
import re
import stat as stat_mod
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from dupeclean.core.scanner import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, _is_directory_link

# Plan statuses
UNCHANGED = "unchanged"
RENAME = "rename"
CONFLICT = "conflict"
INVALID = "invalid"

# File kinds offered by the Rename tool
KIND_ALL = "all"
KIND_IMAGES = "images"
KIND_VIDEOS = "videos"
KIND_MEDIA = "media"  # images and videos

CASE_KEEP = "keep"
CASE_LOWER = "lower"
CASE_UPPER = "upper"
CASE_TITLE = "title"

SORT_NAME = "name"
SORT_MODIFIED = "modified"

_INVALID_CHARS = set('<>:"/\\|?*')
_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}
# Never renamed: Windows / macOS folder bookkeeping files
_SYSTEM_FILE_NAMES = {"desktop.ini", "thumbs.db", "ehthumbs.db", ".ds_store", "folder.jpg", "albumart.jpg"}
_HIDDEN_OR_SYSTEM = getattr(stat_mod, "FILE_ATTRIBUTE_HIDDEN", 2) | getattr(stat_mod, "FILE_ATTRIBUTE_SYSTEM", 4)

# Placeholder for a run of characters that could not be repaired; collapsed to a single "_"
_BAD = "\uffff"
_MOJIBAKE_HINTS = ("Ã", "Â", "â€", "Ä", "Å", "Ð", "Ñ")
# A trailing number: bracketed " (2)" / "[2]" is removed with its spaces, a bare one only its digits
_TRAILING_NUMBER = re.compile(r"(\s*[\(\[]\s*\d+\s*[\)\]]\s*|\d+)$")
# Copy marks that Windows, macOS and people add: " - Copia", " - Cópia (2)", " - Copy", " copy 2", "_copy"
_COPY_MARK = re.compile(
    r"(?:(?:\s*[-_]\s*|\s+)(?:c[oó]pia|copy|kopie|copie)(?:\s*\(?\s*\d+\s*\)?)?)$",
    re.IGNORECASE,
)
_NATURAL_SPLIT = re.compile(r"(\d+)")
# Plain ASCII names with none of these need no normalization (fast path for large folders)
_ASCII_DIRTY = re.compile(r'[\x00-\x1f\x7f<>:"/\\|?*]| {2}')
_INVALID_RE = re.compile(r'[\x00-\x1f<>:"/\\|?*]')


@dataclass
class RenameRules:
    only_containing: str = ""     # only files whose name contains this text (any case) are renamed
    normalize: bool = False
    ascii_only: bool = False      # with normalize: "Café" -> "Cafe"
    find: str = ""
    replace: str = ""
    match_case: bool = False
    numbering: bool = False
    pattern: str = "{base}{n}"    # tokens: {name}, {base}, {n}, {folder}
    start: int = 1
    padding: int = 0              # minimum digits of {n}; 0 = no leading zeros
    per_folder: bool = True       # restart numbering in every folder
    sort_by: str = SORT_NAME
    case: str = CASE_KEEP


class RenameFile:
    """A file to rename: folder and name kept as strings (cheap to compare in large folders)."""
    __slots__ = ("folder", "name", "mtime")

    def __init__(self, path, mtime: float):
        self.folder, self.name = os.path.split(str(path))
        self.mtime = mtime

    @property
    def path(self) -> Path:
        return Path(self.folder, self.name)


class PlanEntry:
    __slots__ = ("folder", "folder_key", "name", "new_name", "status", "note")

    def __init__(self, folder: str, folder_key: str, name: str, new_name: str, status: str, note: str = ""):
        self.folder = folder
        self.folder_key = folder_key  # os.path.normcase(folder)
        self.name = name
        self.new_name = new_name
        self.status = status
        self.note = note

    @property
    def path(self) -> Path:
        return Path(self.folder, self.name)

    def __repr__(self) -> str:
        return f"PlanEntry({self.name!r} -> {self.new_name!r}, {self.status})"


@dataclass
class FolderListing:
    """Files to rename plus, per folder, every name already taken there (files and subfolders)."""
    files: List[RenameFile] = field(default_factory=list)
    taken_names: Dict[str, Set[str]] = field(default_factory=dict)  # folder -> casefolded names
    skipped_reference: int = 0


# ----------------------------------------------------------------------------------------------
# Listing
# ----------------------------------------------------------------------------------------------
def _kind_matches(ext: str, kind: str) -> bool:
    if kind == KIND_ALL:
        return True
    is_img = ext in IMAGE_EXTENSIONS
    is_vid = ext in VIDEO_EXTENSIONS
    if kind == KIND_IMAGES:
        return is_img
    if kind == KIND_VIDEOS:
        return is_vid
    return is_img or is_vid


def list_files_to_rename(
    roots: Sequence[Tuple[Path, bool]],
    excluded: Sequence[Path],
    kind: str = KIND_ALL,
    stop_check: Optional[Callable[[], bool]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> FolderListing:
    """
    Walk the folders (root, is_reference) once with os.scandir: only directory entries are read, no
    file is opened. Reference folders are protected, so their files are left out. Hidden and system
    files, folder bookkeeping files and directory links are skipped.
    """
    is_nt = os.name == "nt"
    norm = (lambda s: os.path.normcase(os.path.normpath(s)).rstrip("\\/"))
    excl = [norm(str(p)) for p in excluded]
    excl_exact = set(excl)
    excl_prefix = tuple(e + os.sep for e in excl)

    def _excluded(path_str: str) -> bool:
        n = norm(path_str)
        return n in excl_exact or n.startswith(excl_prefix)

    # Reference roots first: a folder inside both a reference and a normal root stays protected
    ordered = sorted(roots, key=lambda r: not r[1])
    out = FolderListing()
    seen_dirs: Set[str] = set()
    n_dirs = 0

    for root, is_ref in ordered:
        stack = [str(root)]
        while stack:
            if stop_check and stop_check():
                return out
            folder = stack.pop()
            key = norm(folder)
            if key in seen_dirs or _excluded(folder):
                continue
            seen_dirs.add(key)
            n_dirs += 1
            taken: Set[str] = set()
            files_here: List[RenameFile] = []
            subdirs: List[str] = []
            try:
                with os.scandir(folder) as it:
                    for entry in it:
                        taken.add(entry.name.casefold())
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                if not (is_nt and _is_directory_link(entry)) and not entry.is_symlink():
                                    subdirs.append(entry.path)
                                continue
                            if not entry.is_file(follow_symlinks=False):
                                continue
                            name = entry.name
                            if name.casefold() in _SYSTEM_FILE_NAMES:
                                continue
                            st = entry.stat(follow_symlinks=False)
                            if getattr(st, "st_file_attributes", 0) & _HIDDEN_OR_SYSTEM:
                                continue
                            if not is_nt and name.startswith("."):
                                continue
                            dot = name.rfind(".")
                            ext = name[dot:].lower() if dot > 0 else ""
                            if not _kind_matches(ext, kind):
                                continue
                            if is_ref:
                                out.skipped_reference += 1
                                continue
                            files_here.append(RenameFile(Path(entry.path), st.st_mtime))
                        except OSError:
                            continue
            except OSError:
                continue
            out.taken_names[os.path.normcase(folder)] = taken
            out.files.extend(files_here)
            stack.extend(sorted(subdirs, reverse=True))
            if progress_callback:
                progress_callback(n_dirs, len(out.files))
    return out


# ----------------------------------------------------------------------------------------------
# Name rules
# ----------------------------------------------------------------------------------------------
def split_name(name: str) -> Tuple[str, str]:
    """('photo', '.jpg'); a leading dot ('.profile') or no dot is all stem."""
    dot = name.rfind(".")
    if dot <= 0:
        return name, ""
    return name[:dot], name[dot:]


def _repair_mojibake(text: str) -> str:
    """UTF-8 text that was decoded as Windows-1252/Latin-1 ('CafÃ©' -> 'Café').
    Only accepted when the bytes decode as valid UTF-8, which correct names practically never do."""
    if not any(h in text for h in _MOJIBAKE_HINTS):
        return text
    for enc in ("cp1252", "latin-1"):
        try:
            fixed = text.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if fixed != text:
            return fixed
    return text


def _map_char(ch: str) -> str:
    """One character of a damaged name: kept, removed (''), mapped, or marked unrecoverable (_BAD)."""
    code = ord(ch)
    if ch == "\ufffd":                       # replacement character: the original is lost
        return _BAD
    if 0xF001 <= code <= 0xF029:             # Services for Mac / Samba mapping of characters Windows forbids
        if code == 0xF028:
            return " "
        if code == 0xF029:
            return "."
        return _BAD
    if 0xE000 <= code <= 0xF8FF:             # other private-use characters: no meaning in a name
        return _BAD
    cat = unicodedata.category(ch)
    if cat == "Cf":                          # invisible format marks (zero-width space, BOM, bidi)
        return ""
    if cat in ("Cc", "Cs", "Cn"):            # control, lone surrogate, unassigned
        return _BAD
    if ch in _INVALID_CHARS:
        return _BAD
    if cat.startswith("Z") or ch in "\t\n\r":
        return " "
    return ch


def normalize_stem(stem: str, ascii_only: bool = False) -> str:
    """Repair a damaged file name (without its extension); unrecoverable characters become '_'."""
    if stem.isascii() and stem and not _ASCII_DIRTY.search(stem) and stem[0] != " " and stem[-1] not in ". ":
        return stem
    text = _repair_mojibake(stem)
    text = unicodedata.normalize("NFC", text)  # macOS writes accents as two characters (NFD)
    text = "".join(_map_char(ch) for ch in text)
    if ascii_only:
        decomposed = unicodedata.normalize("NFKD", text)
        text = "".join(
            ch if ord(ch) < 128 or ch == _BAD else ("" if unicodedata.combining(ch) else _BAD)
            for ch in decomposed
        )
    text = re.sub(f"{_BAD}+", "_", text)
    text = re.sub(r" {2,}", " ", text).strip(" ")
    text = text.rstrip(". ")
    return text or "_"


def base_of(stem: str) -> str:
    """Name without its copy marks and trailing number, so copies join their series:
    'Holiday12' -> 'Holiday', 'IMG_0001' -> 'IMG_', 'photo (2)' -> 'photo', '0001' -> '',
    'IMG_0042 - Copy' -> 'IMG_', 'photo - Copy (2)' -> 'photo'."""
    text = stem
    while True:
        m = _COPY_MARK.search(text)
        if not m or m.start() == 0:
            break
        text = text[:m.start()]
    m = _TRAILING_NUMBER.search(text)
    return text[:m.start()] if m else text


def natural_key(text: str):
    return [int(p) if p.isdigit() else p.casefold() for p in _NATURAL_SPLIT.split(text)]


def _apply_case(text: str, case: str) -> str:
    if case == CASE_LOWER:
        return text.lower()
    if case == CASE_UPPER:
        return text.upper()
    if case == CASE_TITLE:
        return text.title()
    return text


def _invalid_reason(stem: str, ext: str) -> str:
    if not stem.strip(" ."):
        return "Empty name"
    if _INVALID_RE.search(stem) or _INVALID_RE.search(ext):
        return 'Name has a character Windows does not allow (< > : " / \\ | ? *)'
    if stem.rstrip(" .") != stem:
        return "Name ends with a space or a dot"
    if stem.split(".")[0].upper() in _RESERVED_NAMES:
        return "Name reserved by Windows"
    return ""


def _replace(text: str, rules: RenameRules) -> str:
    if not rules.find:
        return text
    if rules.match_case:
        return text.replace(rules.find, rules.replace)
    return re.sub(re.escape(rules.find), lambda _m: rules.replace, text, flags=re.IGNORECASE)


def build_plan(
    files: Sequence[RenameFile],
    rules: RenameRules,
    taken_names: Optional[Dict[str, Set[str]]] = None,
) -> List[PlanEntry]:
    """
    New name of every file, in display order (folder, then numbering order). taken_names holds, per
    folder (os.path.normcase), the casefolded names already there; a file being renamed away frees its name.
    """
    taken_names = taken_names or {}
    normcase = os.path.normcase
    if rules.only_containing:
        needle = rules.only_containing.casefold()
        files = [f for f in files if needle in f.name.casefold()]

    # 1. Rules before numbering, per name group (files sharing a stem in a folder move together)
    groups: Dict[Tuple[str, str], List[RenameFile]] = {}
    folder_of: Dict[str, str] = {}
    for f in files:
        stem, _ext = split_name(f.name)
        fk = normcase(f.folder)
        folder_of.setdefault(fk, f.folder)
        groups.setdefault((fk, stem), []).append(f)

    prepared = []  # (sort key, folder_key, new_stem_before_numbering, files)
    folder_sort = {fk: natural_key(fk) for fk in folder_of}
    by_date = rules.sort_by == SORT_MODIFIED
    for (fk, stem), members in groups.items():
        new_stem = normalize_stem(stem, rules.ascii_only) if rules.normalize else stem
        new_stem = _replace(new_stem, rules)
        primary = (min(m.mtime for m in members), natural_key(stem)) if by_date else (natural_key(stem),)
        key = (folder_sort[fk], primary) if rules.per_folder else (primary, folder_sort[fk])
        prepared.append((key, fk, new_stem, members))
    prepared.sort(key=lambda item: item[0])

    # 2. Numbering: one counter per folder (or global) and per name the pattern gives without {n} and {name}
    final: List[Tuple[RenameFile, str, str]] = []  # (file, folder_key, new stem)
    if rules.numbering:
        folder_names: Dict[str, str] = {}
        for fk, folder in folder_of.items():
            name = os.path.basename(folder.rstrip("\\/")) or folder
            folder_names[fk] = normalize_stem(name, rules.ascii_only) if rules.normalize else name
        counters: Dict[Tuple[str, str], int] = {}
        number_fmt = max(rules.padding, 0)
        for _key, fk, new_stem, members in prepared:
            template = (
                rules.pattern.replace("{name}", new_stem)
                .replace("{base}", base_of(new_stem))
                .replace("{folder}", folder_names[fk])
            )
            # A series is what the pattern writes apart from {name}: "{base}{n}" keeps one series per base
            # (Holiday2, Holiday5 -> Holiday1, Holiday2), while "{name}_{n}" numbers every file in one run
            # (a_1, b_2, c_3) instead of giving each file its own series that never passes the start number.
            series = (
                rules.pattern.replace("{name}", "")
                .replace("{base}", base_of(new_stem))
                .replace("{folder}", folder_names[fk])
            )
            ckey = (fk if rules.per_folder else "", series.casefold())
            idx = counters.get(ckey, 0)
            counters[ckey] = idx + 1
            text = template.replace("{n}", str(rules.start + idx).zfill(number_fmt))
            for m in members:
                final.append((m, fk, text))
    else:
        for _key, fk, new_stem, members in prepared:
            for m in members:
                final.append((m, fk, new_stem))

    # 3. Case, extension, validation and conflicts
    entries: List[PlanEntry] = []
    for f, fk, new_stem in final:
        _stem, ext = split_name(f.name)
        new_stem = _apply_case(new_stem, rules.case)
        new_name = new_stem + ext
        if new_name == f.name:
            entries.append(PlanEntry(f.folder, fk, f.name, new_name, UNCHANGED))
            continue
        reason = _invalid_reason(new_stem, ext)
        status = INVALID if reason else RENAME
        entries.append(PlanEntry(f.folder, fk, f.name, new_name, status, reason))

    _flag_conflicts(entries, taken_names)
    return entries


def _flag_conflicts(entries: List[PlanEntry], taken_names: Dict[str, Set[str]]) -> None:
    """
    A rename conflicts when its new name ends up on two files, or when another file or folder keeps that
    name. A file that is renamed frees its old name, but only if its own rename goes ahead, so this
    repeats until no more renames turn into conflicts.
    """
    changed = True
    while changed:
        changed = False
        leaving: Dict[str, Set[str]] = {}
        targets: Dict[Tuple[str, str], List[PlanEntry]] = {}
        for e in entries:
            fk = e.folder_key
            moving = e.status == RENAME
            if moving:
                leaving.setdefault(fk, set()).add(e.name.casefold())
            final_name = e.new_name if moving else e.name
            targets.setdefault((fk, final_name.casefold()), []).append(e)

        for (fk, name_cf), members in targets.items():
            renames = [e for e in members if e.status == RENAME]
            if not renames:
                continue
            if len(members) > 1:
                for e in renames:
                    e.status = CONFLICT
                    e.note = f"{len(members)} files would be named {e.new_name}"
                changed = True
                continue
            e = renames[0]
            if name_cf == e.name.casefold():
                continue  # only the letter case changes
            if name_cf in taken_names.get(fk, set()) and name_cf not in leaving.get(fk, set()):
                e.status = CONFLICT
                e.note = "Another file or folder already has this name"
                changed = True


def summarize(entries: Iterable[PlanEntry]) -> Dict[str, int]:
    counts = {UNCHANGED: 0, RENAME: 0, CONFLICT: 0, INVALID: 0}
    for e in entries:
        counts[e.status] = counts.get(e.status, 0) + 1
    return counts


# ----------------------------------------------------------------------------------------------
# Renaming on disk
# ----------------------------------------------------------------------------------------------
# One rename inside a folder: (folder, current name, new name)
Move = Tuple[str, str, str]


def _long_path(path: str) -> str:
    """\\\\?\\ prefix on Windows so long names and names ending with a space or dot can be renamed."""
    if os.name != "nt" or path.startswith("\\\\?\\"):
        return path
    # abspath would drop a trailing space or dot, the very names Normalize repairs
    full = (path if os.path.isabs(path) else os.path.abspath(path)).replace("/", "\\")
    if full.startswith("\\\\"):
        return "\\\\?\\UNC\\" + full[2:]
    return "\\\\?\\" + full


def _rename_no_overwrite(src: str, dst: str) -> None:
    """Rename without ever replacing a file. Windows refuses an existing target by itself; elsewhere it is
    checked first. A change of letter case only (photo -> Photo) is the same file and always allowed."""
    if os.name != "nt" and os.path.basename(src).casefold() != os.path.basename(dst).casefold():
        if os.path.lexists(dst):
            raise FileExistsError(17, "A file with the new name already exists", dst)
    os.rename(_long_path(src), _long_path(dst))


def apply_moves(
    moves: Sequence[Move],
    stop_check: Optional[Callable[[], bool]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """
    Rename files, each inside its own folder; no file is opened or read, only directory entries change.

    A rename whose new name is still held by another file of the same run (swaps like 1 <-> 2, or chains
    like 2 -> 1 while 1 -> 0) first moves to a temporary name, and takes its final name once every other
    rename is done; all other renames go straight to their new name. A file whose final name turns out to
    be taken goes back to its old name. Nothing is ever overwritten.

    Returns (done, errors): done holds (old path, new path) for every file that changed name.
    """
    total = len(moves)
    done: List[Tuple[str, str]] = []
    errors: List[str] = []
    if not total:
        return done, errors

    sources: Dict[str, Set[str]] = {}
    for folder, old, _new in moves:
        sources.setdefault(os.path.normcase(folder), set()).add(old.casefold())

    direct: List[Move] = []
    via_temp: List[Move] = []
    for mv in moves:
        folder, old, new = mv
        held = sources[os.path.normcase(folder)]
        if new.casefold() != old.casefold() and new.casefold() in held:
            via_temp.append(mv)
        else:
            direct.append(mv)

    count = 0

    def _step() -> None:
        nonlocal count
        count += 1
        if progress_callback and (count % 50 == 0 or count == total):
            progress_callback(count, total)

    def _stopped() -> bool:
        return bool(stop_check and stop_check())

    # 1. Files whose new name is still taken step aside to a temporary name
    token = os.urandom(4).hex()
    parked: List[Tuple[Move, str]] = []
    for i, mv in enumerate(via_temp):
        if _stopped():
            break
        folder, old, new = mv
        temp = f"~dupeclean-{token}-{i}.tmp"
        try:
            _rename_no_overwrite(os.path.join(folder, old), os.path.join(folder, temp))
            parked.append((mv, temp))
        except OSError as e:
            errors.append(f"{os.path.join(folder, old)}: {e.strerror or e}")
            _step()

    # 2. Straight renames (stopping here still lets the parked files finish below, so none keeps a temp name)
    for folder, old, new in direct:
        if _stopped():
            break
        src, dst = os.path.join(folder, old), os.path.join(folder, new)
        try:
            _rename_no_overwrite(src, dst)
            done.append((src, dst))
        except OSError as e:
            errors.append(f"{src}: {e.strerror or e}")
        _step()

    # 3. Parked files take their final name, or their old one back if it is still taken
    for (folder, old, new), temp in parked:
        src, dst, tmp = os.path.join(folder, old), os.path.join(folder, new), os.path.join(folder, temp)
        try:
            _rename_no_overwrite(tmp, dst)
            done.append((src, dst))
        except OSError as e:
            try:
                _rename_no_overwrite(tmp, src)
                errors.append(f"{src}: {e.strerror or e} (name kept)")
            except OSError:
                errors.append(f"{src}: {e.strerror or e} (left as {temp})")
        _step()

    return done, errors


def moves_from_plan(entries: Iterable[PlanEntry]) -> List[Move]:
    return [(e.folder, e.name, e.new_name) for e in entries if e.status == RENAME]


# Undo of the last rename: a small JSON file next to the database
UNDO_FILE_NAME = "last_rename.json"


def save_undo_log(path: Path, done: Sequence[Tuple[str, str]]) -> None:
    import json
    import time
    data = {"time": time.time(), "renamed": [[old, new] for old, new in done]}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def load_undo_log(path: Path) -> Optional[Dict]:
    import json
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not data.get("renamed"):
        return None
    return data


def undo_moves(renamed: Sequence[Sequence[str]]) -> List[Move]:
    """Moves that give every renamed file its old name back (each file stays in its folder)."""
    out: List[Move] = []
    for old, new in renamed:
        folder, new_name = os.path.split(new)
        out.append((folder, new_name, os.path.basename(old)))
    return out
