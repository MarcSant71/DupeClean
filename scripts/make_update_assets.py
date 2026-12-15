"""
Build the in-app update assets (see dupeclean/core/updater.py).

  python scripts/make_update_assets.py runtime-id   # before compressing: writes dist/DupeClean/lib/runtime_id.txt
  python scripts/make_update_assets.py manifest     # after compressing: dist/DupeClean-vX-app.zip + dist/update.json
"""

import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import dupeclean
from dupeclean.core import updater

VERSION = dupeclean.__version__
DIST = ROOT_DIR / "dist"
APP_DIR = DIST / "DupeClean"
LIB_DIR = APP_DIR / "lib"
APP_ZIP = DIST / f"DupeClean-v{VERSION}-app.zip"
FULL_7Z = DIST / f"DupeClean-v{VERSION}-windows-cuda.7z"
MANIFEST = DIST / updater.MANIFEST_NAME


def write_runtime_id() -> str:
    rid = updater.compute_runtime_id(LIB_DIR)
    (LIB_DIR / updater.RUNTIME_ID_FILE).write_text(rid + "\n", encoding="utf-8")
    print(f"runtime id: {rid}")
    return rid


def release_summary() -> str:
    """First bullet of this version's section in RELEASE_NOTES.md, without markdown."""
    text = (ROOT_DIR / "RELEASE_NOTES.md").read_text(encoding="utf-8")
    m = re.search(rf"^### What's New in v{re.escape(VERSION)}\s*$(.*?)(?=^### |\Z)", text, re.M | re.S)
    if not m:
        return ""
    for line in m.group(1).splitlines():
        if line.startswith("- "):
            return re.sub(r"[*`]", "", line[2:]).strip()
    return ""


def write_manifest() -> None:
    exe = APP_DIR / updater.EXE_NAME
    rid = updater.installed_runtime_id(APP_DIR)
    if not exe.is_file() or not rid:
        raise SystemExit("dist/DupeClean is incomplete: run the runtime-id step after PyInstaller first.")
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
        "summary": release_summary(),
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{APP_ZIP.name}: {len(data) / 1048576:.1f} MB")
    print(f"{MANIFEST.name}: {json.dumps(manifest)}")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "runtime-id":
        write_runtime_id()
    elif step == "manifest":
        write_manifest()
    else:
        raise SystemExit(__doc__)
