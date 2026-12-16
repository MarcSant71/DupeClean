"""
Build the packages and update assets (see dupeclean/core/updater.py and dupeclean/core/components.py).

  python scripts/make_update_assets.py runtime-id   # after PyInstaller: lib/runtime_id.txt + lib/torch/pack.json
  python scripts/make_update_assets.py packs        # components packs (CUDA + CPU) + lib/components.json
  python scripts/make_update_assets.py lite         # after the .7z: dist/DupeClean-vX-windows-lite.zip (no lib/torch)
  python scripts/make_update_assets.py manifest     # dist/DupeClean-vX-update-only.zip + dist/update.json
  python scripts/make_update_assets.py prune        # delete other versions' packages from dist/ (they stay on GitHub)

Components packs are zip files (LZMA, readable by Python's zipfile) named after their id, kept in
dist/components and on a permanent GitHub release `components-<id>`: they are rebuilt and uploaded
only when PyTorch/CUDA change. The CPU pack is built from the official CPU wheel of the same
PyTorch version (downloaded once into dist/_build_cache), restricted to the files PyInstaller
collected for the CUDA build.
"""

import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import dupeclean
from dupeclean.core import components, updater

VERSION = dupeclean.__version__
REPO = components.REPO
DIST = ROOT_DIR / "dist"
APP_DIR = DIST / "DupeClean"
LIB_DIR = APP_DIR / "lib"
TORCH_DIR = LIB_DIR / components.TORCH_DIR
PACKS_DIR = DIST / "components"
CACHE_DIR = DIST / "_build_cache"
APP_ZIP = DIST / f"DupeClean-v{VERSION}-update-only.zip"  # DupeClean.exe alone, for the in-app updater
FULL_7Z = DIST / f"DupeClean-v{VERSION}-windows-full.7z"
LITE_ZIP = DIST / f"DupeClean-v{VERSION}-windows-lite.zip"
MANIFEST = DIST / updater.MANIFEST_NAME
PYTHON = sys.executable


def seven_zip() -> str:
    for cand in (Path(r"C:\Program Files\7-Zip\7z.exe"), Path(r"C:\Program Files (x86)\7-Zip\7z.exe")):
        if cand.is_file():
            return str(cand)
    found = shutil.which("7z")
    if not found:
        raise SystemExit("7-Zip (7z.exe) is required to build the packages.")
    return found


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_pack_info(torch_dir: Path, flavor: str) -> str:
    pid = updater.pack_id(torch_dir)
    (torch_dir / components.PACK_INFO).write_text(json.dumps({"flavor": flavor, "id": pid}) + "\n", encoding="utf-8")
    return pid


# ---- runtime-id ----------------------------------------------------------------------------

def write_runtime_id() -> None:
    rid = updater.base_runtime_id(LIB_DIR)
    (LIB_DIR / updater.RUNTIME_ID_FILE).write_text(rid + "\n", encoding="utf-8")
    pid = write_pack_info(TORCH_DIR, "cuda")
    print(f"base runtime id: {rid}")
    print(f"cuda pack id:    {pid}")


# ---- packs ---------------------------------------------------------------------------------

def torch_version() -> str:
    out = subprocess.check_output([PYTHON, "-c", "import torch; print(torch.__version__)"], text=True)
    return out.strip().split("+")[0]


def cpu_torch_dir() -> Path:
    """Staged CPU PyTorch: the CPU wheel's files for the same paths PyInstaller collected in the CUDA build."""
    ver = torch_version()
    stage = CACHE_DIR / f"torch-{ver}-cpu" / components.TORCH_DIR
    wheels = CACHE_DIR / "wheels"
    wheel = next(wheels.glob(f"torch-{ver}+cpu-*.whl"), None) if wheels.is_dir() else None
    if wheel is None:
        print(f"Downloading the official CPU wheel of PyTorch {ver} from download.pytorch.org...")
        subprocess.check_call([
            PYTHON, "-m", "pip", "download", f"torch=={ver}+cpu", "--no-deps", "--only-binary=:all:",
            "--index-url", "https://download.pytorch.org/whl/cpu", "-d", str(wheels),
        ])
        wheel = next(wheels.glob(f"torch-{ver}+cpu-*.whl"))
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    wanted = {p.relative_to(TORCH_DIR).as_posix().lower() for p in TORCH_DIR.rglob("*") if p.is_file()}
    wanted.discard(components.PACK_INFO)
    copied = 0
    with zipfile.ZipFile(wheel) as zf:
        for m in zf.infolist():
            if m.is_dir() or not m.filename.startswith("torch/"):
                continue
            rel = m.filename[len("torch/"):]
            low = rel.lower()
            # same files as the CUDA build, plus every DLL the CPU build ships in torch/lib
            if low in wanted or (low.startswith("lib/") and low.endswith(".dll")):
                out = stage / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(m) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
                copied += 1
    missing = sorted(w for w in wanted if not (stage / w).exists() and not w.startswith("lib/"))
    print(f"CPU pack: {copied} files from {wheel.name}; {len(missing)} non-DLL files of the CUDA build not in the CPU wheel")
    for m in missing[:10]:
        print(f"  missing: {m}")
    return stage


def zip_pack(torch_dir: Path, out: Path) -> None:
    out.unlink(missing_ok=True)
    subprocess.check_call(
        [seven_zip(), "a", "-tzip", "-mm=LZMA", "-mx=9", "-mmt=on", str(out), "."],
        cwd=str(torch_dir), stdout=subprocess.DEVNULL,
    )


def build_packs() -> None:
    PACKS_DIR.mkdir(parents=True, exist_ok=True)
    packs = {}
    for flavor in components.FLAVORS:
        src = TORCH_DIR if flavor == "cuda" else cpu_torch_dir()
        pid = write_pack_info(src, flavor) if flavor == "cpu" else json.loads((src / components.PACK_INFO).read_text())["id"]
        asset = f"DupeClean-torch-{flavor}-{pid[:12]}.zip"
        out = PACKS_DIR / asset
        if out.is_file():
            print(f"{asset}: unchanged, reusing")
        else:
            print(f"Compressing {asset}...")
            zip_pack(src, out)
        packs[flavor] = {"asset": asset, "id": pid, "sha256": sha256_of(out), "size": out.stat().st_size}
        print(f"  {asset}: {out.stat().st_size / 1048576:.0f} MB")
    tag = "components-" + hashlib.sha256((packs["cuda"]["id"] + packs["cpu"]["id"]).encode()).hexdigest()[:12]
    for entry in packs.values():
        entry["url"] = f"https://github.com/{REPO}/releases/download/{tag}/{entry['asset']}"
    catalog = {"tag": tag, "packs": packs}
    (LIB_DIR / components.CATALOG).write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    keep = {e["asset"] for e in packs.values()}
    for old in PACKS_DIR.glob("*.zip"):
        if old.name not in keep:
            print(f"Removing old pack {old.name}")
            old.unlink()
    print(f"components release: {tag}")


# ---- lite ----------------------------------------------------------------------------------

def build_lite() -> None:
    """Everything but lib/torch, as a regular zip that Windows can extract without 7-Zip."""
    LITE_ZIP.unlink(missing_ok=True)
    subprocess.check_call(
        [seven_zip(), "a", "-tzip", "-mx=9", "-mmt=on", str(LITE_ZIP), "DupeClean",
         "-xr!DupeClean\\lib\\torch", "-x!DupeClean\\data\\*", "-x!DupeClean\\logs\\*"],
        cwd=str(DIST), stdout=subprocess.DEVNULL,
    )
    with zipfile.ZipFile(LITE_ZIP) as zf:
        bad = [n for n in zf.namelist() if n.replace("\\", "/").lower().startswith("dupeclean/lib/torch/")]
    if bad:
        raise SystemExit(f"lite package still contains lib/torch ({len(bad)} files)")
    print(f"{LITE_ZIP.name}: {LITE_ZIP.stat().st_size / 1048576:.0f} MB")


# ---- manifest ------------------------------------------------------------------------------

def _short_summary(bullet: str) -> str:
    """Keep the update prompt short: the bold title (if any) plus the sentence after it, without markdown."""
    m = re.match(r"\*\*(.+?)\*\*\s*(.*)", bullet)
    title, rest = (m.group(1).strip(), m.group(2)) if m else ("", bullet)
    first = re.split(r"(?<=[.!?])\s+", rest.strip(), maxsplit=1)[0]
    text = f"{title} {first}".strip() if title else first
    return re.sub(r"[*`]", "", text).strip()


def release_summary() -> str:
    """First bullet of this version's section in RELEASE_NOTES.md, shortened for the update prompt."""
    text = (ROOT_DIR / "RELEASE_NOTES.md").read_text(encoding="utf-8")
    m = re.search(rf"^### What's New in v{re.escape(VERSION)}\s*$(.*?)(?=^### |\Z)", text, re.M | re.S)
    if not m:
        return ""
    for line in m.group(1).splitlines():
        if line.startswith("- "):
            return _short_summary(line[2:])
    return ""


def write_manifest() -> None:
    exe = APP_DIR / updater.EXE_NAME
    rid = updater.installed_runtime_id(APP_DIR)
    catalog = components.load_catalog(APP_DIR)
    if not exe.is_file() or not rid or not catalog:
        raise SystemExit("dist/DupeClean is incomplete: run the runtime-id and packs steps first.")
    APP_ZIP.unlink(missing_ok=True)
    with zipfile.ZipFile(APP_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.write(exe, updater.EXE_NAME)
    data = APP_ZIP.read_bytes()
    manifest = {
        "version": VERSION,
        "runtime_id": rid,
        "app_asset": APP_ZIP.name,
        "app_sha256": hashlib.sha256(data).hexdigest(),
        "app_size": len(data),
        "full_asset": FULL_7Z.name,
        "full_size": FULL_7Z.stat().st_size if FULL_7Z.is_file() else 0,
        "lite_asset": LITE_ZIP.name,
        "lite_size": LITE_ZIP.stat().st_size if LITE_ZIP.is_file() else 0,
        "components_tag": catalog["tag"],
        "packs": catalog["packs"],
        "summary": release_summary(),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{APP_ZIP.name}: {len(data) / 1048576:.1f} MB")
    print(f"{MANIFEST.name}: written")


def prune_old_packages() -> None:
    """Delete the packages of other versions from dist/: every release keeps them on GitHub."""
    current = {APP_ZIP.name, FULL_7Z.name, LITE_ZIP.name}
    freed = 0
    for pattern in ("DupeClean-v*-update-only.zip", "DupeClean-v*-windows-full.7z", "DupeClean-v*-windows-lite.zip"):
        for old in DIST.glob(pattern):
            if old.name not in current and old.is_file():
                freed += old.stat().st_size
                old.unlink()
                print(f"Removed old package {old.name}")
    if freed:
        print(f"Freed {freed / 1048576:,.0f} MB in dist")


if __name__ == "__main__":
    steps = {"runtime-id": write_runtime_id, "packs": build_packs, "lite": build_lite, "manifest": write_manifest,
             "prune": prune_old_packages}
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step not in steps:
        raise SystemExit(__doc__)
    steps[step]()
