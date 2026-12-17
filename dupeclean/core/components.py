"""
On-demand AI components (PyTorch) for the lightweight package.

The lite download carries DupeClean.exe, Python, Qt, the codecs and the model, but not `lib/torch`.
On first start DupeClean asks the NVIDIA driver (nvcuda.dll, no PyTorch needed) whether a supported
RTX GPU is present and downloads the matching pack once: `cuda` (GPU) or `cpu`. Packs are zip files
on a permanent GitHub release (`components-...`), listed with their size and SHA-256 in
`lib/components.json`, which the build writes into every package.

Each installed pack carries `lib/torch/pack.json` ({"flavor", "id"}). A pack downloaded while
DupeClean runs (by the updater) is extracted to `lib/torch.new` and swapped in at the next start,
before PyTorch is imported.
"""

import ctypes
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

REPO = "MarcSant71/DupeClean"
TORCH_DIR = "torch"
PENDING_DIR = "torch.new"
OLD_DIR = "torch.old"
PACK_INFO = "pack.json"
CATALOG = "components.json"
DOWNLOAD_DIR = "update"
FLAVORS = ("cuda", "cpu")
STANDALONE_URL = f"https://github.com/{REPO}/releases/latest"
_USER_AGENT = "DupeClean-Components"
_TIMEOUT_S = 30
_CHUNK = 1 << 20
MIN_DRIVER_CUDA = 12000  # driver must run CUDA 12.x programs (cuDriverGetVersion format)

ProgressFn = Callable[[int, int], None]


class DownloadUnavailable(Exception):
    """The server answered but doesn't have the file (e.g. 404): retrying won't help."""
StopFn = Callable[[], bool]


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def app_dir() -> Path:
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent.parent


def lib_dir(base: Optional[Path] = None) -> Path:
    return (base or app_dir()) / "lib"


# ---- what is installed ---------------------------------------------------------------------

def installed_pack(base: Optional[Path] = None) -> Optional[Dict[str, str]]:
    """{"flavor", "id"} of the active pack, or None when lib/torch is missing (lite package, first run)."""
    torch_dir = lib_dir(base) / TORCH_DIR
    if not (torch_dir / "__init__.py").is_file():
        return None
    try:
        data = json.loads((torch_dir / PACK_INFO).read_text(encoding="utf-8"))
        return {"flavor": str(data.get("flavor", "")), "id": str(data.get("id", ""))}
    except (OSError, ValueError):
        return {"flavor": "", "id": ""}  # a torch folder without pack.json (older build): present, unknown


def needs_install(base: Optional[Path] = None) -> bool:
    """True when lib/torch is missing or its pack id doesn't match the bundled components catalog."""
    pack = installed_pack(base)
    if pack is None:
        return True
    catalog = load_catalog(base)
    packs = (catalog or {}).get("packs") or {}
    if not packs:
        return False
    entry = packs.get(pack.get("flavor", ""))
    if not entry:
        return True
    return pack.get("id") != entry.get("id")


def load_catalog(base: Optional[Path] = None) -> Optional[dict]:
    try:
        return json.loads((lib_dir(base) / CATALOG).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def pack_url(entry: dict) -> str:
    """Download URL of a catalog entry. DUPECLEAN_COMPONENTS_DIR points to a local folder instead (testing)."""
    local = os.environ.get("DUPECLEAN_COMPONENTS_DIR")
    if local:
        return (Path(local) / entry["asset"]).resolve().as_uri()
    return entry["url"]


# ---- which pack this PC needs ----------------------------------------------------------------

def detect_flavor() -> Tuple[str, str]:
    """
    ("cuda" | "cpu", human description). Uses the NVIDIA driver directly, because PyTorch is not
    installed yet. Mirrors hardware._is_rtx_capability: RTX 30 or newer (compute capability >= 8.6).
    DUPECLEAN_RUNTIME_FLAVOR=cpu|cuda forces a pack (testing).
    """
    forced = (os.environ.get("DUPECLEAN_RUNTIME_FLAVOR") or "").strip().lower()
    if forced in FLAVORS:
        return forced, f"{forced.upper()} components (forced by DUPECLEAN_RUNTIME_FLAVOR)"
    if os.name != "nt":
        return "cpu", "No NVIDIA GPU support on this system"
    try:
        cu = ctypes.WinDLL("nvcuda.dll")
    except OSError:
        return "cpu", "No NVIDIA driver found"
    try:
        if cu.cuInit(0) != 0:
            return "cpu", "The NVIDIA driver could not start CUDA"
        drv, count, dev = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        cu.cuDriverGetVersion(ctypes.byref(drv))
        cu.cuDeviceGetCount(ctypes.byref(count))
        if count.value < 1 or cu.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            return "cpu", "No NVIDIA GPU found"
        major, minor = ctypes.c_int(), ctypes.c_int()
        cu.cuDeviceGetAttribute(ctypes.byref(major), 75, dev)  # COMPUTE_CAPABILITY_MAJOR
        cu.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev)  # COMPUTE_CAPABILITY_MINOR
        buf = ctypes.create_string_buffer(128)
        cu.cuDeviceGetName(buf, 128, dev)
        name = buf.value.decode(errors="replace") or "NVIDIA GPU"
    except Exception:
        return "cpu", "The NVIDIA GPU could not be queried"
    if (major.value, minor.value) < (8, 6):
        return "cpu", f"{name} is older than RTX 30 (the CPU will be used)"
    if drv.value < MIN_DRIVER_CUDA:
        return "cpu", f"The NVIDIA driver is too old for {name}: update it to use the GPU"
    return "cuda", name


# ---- downloading ---------------------------------------------------------------------------

def download_file(url: str, dest: Path, sha256: str, size: int = 0,
                  progress: Optional[ProgressFn] = None, stop: Optional[StopFn] = None) -> Path:
    """Download url to dest, resuming a previous partial download when the server allows it; verify SHA-256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if size and have > size:
        part.unlink()
        have = 0
    sha = hashlib.sha256()
    headers = {"User-Agent": _USER_AGENT}
    if have:
        headers["Range"] = f"bytes={have}-"
    try:
        resp = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=_TIMEOUT_S)
    except urllib.error.HTTPError as e:
        if e.code == 416 and have:  # partial file already complete or stale: start over
            part.unlink(missing_ok=True)
            return download_file(url, dest, sha256, size, progress, stop)
        raise DownloadUnavailable(
            f"The download server doesn't have these components (HTTP {e.code}). "
            "A newer DupeClean may be available."
        ) from e
    except (urllib.error.URLError, OSError) as e:
        raise ConnectionError(f"No connection to the download server ({getattr(e, 'reason', e)}).") from e
    with resp:
        resumed = bool(have) and getattr(resp, "status", None) == 206
        if resumed:
            with open(part, "rb") as f:
                for chunk in iter(lambda: f.read(_CHUNK), b""):
                    sha.update(chunk)
        else:
            have = 0
        total = size or (have + int(resp.headers.get("Content-Length") or 0))
        with open(part, "ab" if resumed else "wb") as out:
            while True:
                if stop and stop():
                    raise InterruptedError("Download cancelled")
                chunk = resp.read(_CHUNK)
                if not chunk:
                    break
                out.write(chunk)
                sha.update(chunk)
                have += len(chunk)
                if progress:
                    progress(have, total)
    if sha.hexdigest().lower() != sha256.lower():
        part.unlink(missing_ok=True)
        raise ValueError("The download is damaged (checksum mismatch). Please try again.")
    os.replace(part, dest)
    return dest


# ---- installing ----------------------------------------------------------------------------

def extract_pack(zip_path: Path, base: Optional[Path] = None,
                 progress: Optional[ProgressFn] = None, stop: Optional[StopFn] = None) -> Path:
    """Extract a pack zip into lib/torch.new and return that folder (activate() or apply_pending() swaps it in)."""
    target = lib_dir(base) / PENDING_DIR
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    root = target.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        if PACK_INFO not in {m.filename for m in members}:
            raise ValueError("The components package is incomplete (pack.json is missing).")
        total = sum(m.file_size for m in members)
        done = 0
        for m in members:
            if stop and stop():
                raise InterruptedError("Installation cancelled")
            out = (target / m.filename).resolve()
            if root not in out.parents:
                raise ValueError(f"Unsafe path in components package: {m.filename}")
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst, _CHUNK)
            done += m.file_size
            if progress:
                progress(done, total)
    return target


def activate(base: Optional[Path] = None) -> bool:
    """Swap lib/torch.new into lib/torch. Only safe while PyTorch is not loaded (startup, first install)."""
    lib = lib_dir(base)
    new, cur, old = lib / PENDING_DIR, lib / TORCH_DIR, lib / OLD_DIR
    if not (new / PACK_INFO).is_file():
        return False
    shutil.rmtree(old, ignore_errors=True)
    if cur.exists():
        os.replace(cur, old)
    try:
        os.replace(new, cur)
    except OSError:
        if old.exists() and not cur.exists():
            os.replace(old, cur)
        raise
    shutil.rmtree(old, ignore_errors=True)
    return True


def apply_pending(base: Optional[Path] = None) -> None:
    """At startup, before PyTorch is imported: install a pack the updater left in lib/torch.new."""
    try:
        activate(base)
    except OSError:
        pass
    shutil.rmtree(lib_dir(base) / OLD_DIR, ignore_errors=True)


def install_from_catalog(flavor: str, base: Optional[Path] = None,
                         progress: Optional[Callable[[str, int, int], None]] = None,
                         stop: Optional[StopFn] = None) -> None:
    """First run: download, verify, extract and activate the pack for flavor."""
    base = base or app_dir()
    catalog = load_catalog(base)
    entry = (catalog or {}).get("packs", {}).get(flavor)
    if not entry:
        raise ValueError("This package doesn't list its components. Please download the full package.")
    zip_path = base / DOWNLOAD_DIR / entry["asset"]
    download_file(pack_url(entry), zip_path, entry["sha256"], int(entry.get("size", 0)),
                  progress=(lambda d, t: progress("download", d, t)) if progress else None, stop=stop)
    extract_pack(zip_path, base, progress=(lambda d, t: progress("install", d, t)) if progress else None, stop=stop)
    activate(base)
    zip_path.unlink(missing_ok=True)
    try:
        (base / DOWNLOAD_DIR).rmdir()
    except OSError:
        pass


# ---- CPU pack, GPU added later ------------------------------------------------------------

DECLINED_FILE = "gpu_offer_declined.txt"  # in data/: the GPU the user said "don't ask again" for


def _declined_path(base: Optional[Path] = None) -> Path:
    return (base or app_dir()) / "data" / DECLINED_FILE


def gpu_upgrade_offer(base: Optional[Path] = None) -> Optional[str]:
    """
    GPU name when the CPU pack is installed but a supported NVIDIA GPU is now present (for example a GPU
    installed after DupeClean), so the GPU pack should be offered; None otherwise or if the user declined
    for this same GPU.
    """
    pack = installed_pack(base)
    if not pack or pack["flavor"] != "cpu":
        return None
    flavor, name = detect_flavor()
    if flavor != "cuda" or not ((load_catalog(base) or {}).get("packs", {}).get("cuda")):
        return None
    try:
        if _declined_path(base).read_text(encoding="utf-8").strip() == name:
            return None
    except OSError:
        pass
    return name


def decline_gpu_offer(name: str, base: Optional[Path] = None) -> None:
    try:
        path = _declined_path(base)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name + "\n", encoding="utf-8")
    except OSError:
        pass


def folder_writable(base: Optional[Path] = None) -> bool:
    base = base or app_dir()
    try:
        probe = base / ".dupeclean_write_test"
        probe.write_bytes(b"")
        probe.unlink()
        return True
    except OSError:
        return False
