"""
In-app updates from GitHub Releases.

Each release publishes, next to the full portable .7z, a small `update.json` manifest and an
`...-app.zip` holding only `DupeClean.exe`. The exe carries all of DupeClean's code; `lib/`
(PyTorch, CUDA, Qt, codecs, model) rarely changes and is identified by a runtime id stored in
`lib/runtime_id.txt`. When the installed runtime id matches the new release's, the update is
a ~10 MB exe swap: Windows lets a running exe be renamed, so the current one becomes
`DupeClean.old.exe`, the new one takes its place and the app restarts. Otherwise the user is
sent to the release page for the full download.
"""

from dataclasses import dataclass
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Optional, Tuple

REPO = "MarcSant71/DupeClean"
LATEST_URL = f"https://api.github.com/repos/{REPO}/releases/latest"
MANIFEST_NAME = "update.json"
RUNTIME_ID_FILE = "runtime_id.txt"
EXE_NAME = "DupeClean.exe"
OLD_EXE_NAME = "DupeClean.old.exe"
UPDATE_DIR = "update"
_USER_AGENT = "DupeClean-Updater"
_TIMEOUT_S = 15


@dataclass
class UpdateInfo:
    version: str
    html_url: str
    summary: str = ""
    app_url: str = ""
    app_sha256: str = ""
    app_size: int = 0
    runtime_id: str = ""
    full_size: int = 0


def parse_version(text: str) -> Tuple[int, ...]:
    parts = []
    for piece in text.strip().lstrip("vV").split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def is_newer(remote: str, local: str) -> bool:
    return parse_version(remote) > parse_version(local)


def app_dir() -> Path:
    """Folder that holds DupeClean.exe and lib/ (the repository root when running from source)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent.parent


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def compute_runtime_id(lib_dir: Path) -> str:
    """Fingerprint of lib/: relative path and size of every file (the runtime id file excluded)."""
    h = hashlib.sha256()
    entries = []
    for root, _dirs, files in os.walk(lib_dir):
        for name in files:
            full = Path(root) / name
            rel = full.relative_to(lib_dir).as_posix()
            if rel == RUNTIME_ID_FILE:
                continue
            entries.append((rel.lower(), full.stat().st_size))
    for rel, size in sorted(entries):
        h.update(f"{rel}\t{size}\n".encode("utf-8"))
    return h.hexdigest()


def installed_runtime_id(base: Optional[Path] = None) -> str:
    try:
        return ((base or app_dir()) / "lib" / RUNTIME_ID_FILE).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_latest(current_version: str) -> Optional[UpdateInfo]:
    """Return the latest release when it is newer than current_version, else None. Raises on network errors."""
    rel = _get_json(LATEST_URL)
    tag = rel.get("tag_name") or ""
    if rel.get("draft") or rel.get("prerelease") or not is_newer(tag, current_version):
        return None
    info = UpdateInfo(version=tag.lstrip("vV"), html_url=rel.get("html_url") or f"https://github.com/{REPO}/releases/latest")
    assets = {a.get("name"): a for a in rel.get("assets") or []}
    manifest = assets.get(MANIFEST_NAME)
    if manifest:
        try:
            data = _get_json(manifest["browser_download_url"])
            app_asset = assets.get(data.get("app_asset", ""))
            info.summary = str(data.get("summary", ""))
            info.runtime_id = str(data.get("runtime_id", ""))
            info.app_sha256 = str(data.get("app_sha256", "")).lower()
            info.app_size = int(data.get("app_size", 0) or 0)
            info.full_size = int(data.get("full_size", 0) or 0)
            if app_asset:
                info.app_url = app_asset.get("browser_download_url", "")
        except Exception:
            pass  # without a usable manifest the user is simply sent to the release page
    return info


def can_self_update(info: UpdateInfo, base: Optional[Path] = None) -> bool:
    """True when the small exe-only update applies here: packaged build, same runtime, writable folder."""
    base = base or app_dir()
    if not info.app_url or not info.app_sha256 or not info.runtime_id:
        return False
    if not (base / EXE_NAME).is_file() or installed_runtime_id(base) != info.runtime_id:
        return False
    try:
        probe = base / ".dupeclean_write_test"
        probe.write_bytes(b"")
        probe.unlink()
    except OSError:
        return False
    return True


def download_update(
    info: UpdateInfo,
    base: Optional[Path] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Path:
    """Download and verify the app zip, extract DupeClean.exe into update/ and return its path."""
    base = base or app_dir()
    work = base / UPDATE_DIR
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    zip_path = work / "app.zip"
    sha = hashlib.sha256()
    req = urllib.request.Request(info.app_url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as resp, open(zip_path, "wb") as out:
        total = int(resp.headers.get("Content-Length") or info.app_size or 0)
        done = 0
        while True:
            if stop_check and stop_check():
                raise InterruptedError("Update cancelled")
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            sha.update(chunk)
            done += len(chunk)
            if progress_callback:
                progress_callback(done, total)
    if sha.hexdigest().lower() != info.app_sha256:
        raise ValueError("The downloaded update is damaged (checksum mismatch). Please try again.")
    with zipfile.ZipFile(zip_path) as zf:
        if EXE_NAME not in zf.namelist():
            raise ValueError("The update package does not contain DupeClean.exe.")
        zf.extract(EXE_NAME, work)
    zip_path.unlink(missing_ok=True)
    return work / EXE_NAME


def install_update(new_exe: Path, base: Optional[Path] = None) -> Path:
    """Swap DupeClean.exe for new_exe (the running exe is renamed, not overwritten). Rolls back on failure."""
    base = base or app_dir()
    current = base / EXE_NAME
    old = base / OLD_EXE_NAME
    if old.exists():
        old.unlink()
    os.replace(current, old)
    try:
        os.replace(new_exe, current)
    except OSError:
        os.replace(old, current)
        raise
    return current


def restart_into(exe: Path) -> None:
    """Start the updated exe; it waits for this process to exit before opening the database."""
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen(
        [str(exe), "--wait-pid", str(os.getpid())],
        cwd=str(exe.parent),
        creationflags=flags,
        close_fds=True,
    )


def wait_for_pid(argv) -> None:
    """Honor `--wait-pid N` (passed by restart_into): wait up to 30 s for the previous instance to exit."""
    if "--wait-pid" not in argv or os.name != "nt":
        return
    try:
        pid = int(argv[argv.index("--wait-pid") + 1])
        import ctypes

        SYNCHRONIZE = 0x00100000
        handle = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, pid)
        if handle:
            ctypes.windll.kernel32.WaitForSingleObject(handle, 30000)
            ctypes.windll.kernel32.CloseHandle(handle)
    except Exception:
        pass


def cleanup_after_update(base: Optional[Path] = None) -> None:
    """Remove the previous exe and the update work folder left by a completed update."""
    base = base or app_dir()
    try:
        (base / OLD_EXE_NAME).unlink(missing_ok=True)
    except OSError:
        pass
    shutil.rmtree(base / UPDATE_DIR, ignore_errors=True)
