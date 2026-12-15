import os
import sys
import time
import json
import urllib.request
import urllib.error
import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import dupeclean

REPO = "MarcSant71/DupeClean"
VERSION = f"v{dupeclean.__version__}"
ARCHIVE_NAME = f"DupeClean-{VERSION}-windows-full.7z"
ARCHIVE_PATH = ROOT_DIR / "dist" / ARCHIVE_NAME
APP_ZIP_NAME = f"DupeClean-{VERSION}-update-only.zip"
MANIFEST_NAME = "update.json"
# (file, content type): full package plus the in-app update assets (scripts/make_update_assets.py)
UPLOADS = [
    (ARCHIVE_PATH, "application/x-7z-compressed"),
    (ROOT_DIR / "dist" / APP_ZIP_NAME, "application/zip"),
    (ROOT_DIR / "dist" / f"DupeClean-{VERSION}-windows-lite.zip", "application/zip"),
    (ROOT_DIR / "dist" / MANIFEST_NAME, "application/json"),
]
NOTES_PATH = ROOT_DIR / "RELEASE_NOTES.md"

print(f"=== Publishing {VERSION} to GitHub ({REPO}) ===")

# 0. All assets must exist before anything on GitHub is touched
for path, _ in UPLOADS:
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist! Run scripts/build.bat first.")

# Components packs live on a permanent release (components-<id>) that only changes with PyTorch/CUDA
MANIFEST_DATA = json.loads((ROOT_DIR / "dist" / MANIFEST_NAME).read_text(encoding="utf-8"))
COMPONENTS_TAG = MANIFEST_DATA["components_tag"]
PACK_FILES = [ROOT_DIR / "dist" / "components" / p["asset"] for p in MANIFEST_DATA["packs"].values()]
for path in PACK_FILES:
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist! Run scripts/build.bat first.")


# 1. Get GitHub token from Git Credential Manager
res = subprocess.check_output(
    ['git', 'credential', 'fill'],
    input=b'protocol=https\nhost=github.com\n'
).decode('utf-8')

token = None
for line in res.splitlines():
    if line.startswith('password='):
        token = line.split('=', 1)[1]
        break

if not token:
    raise RuntimeError("GitHub token could not be retrieved from Git Credential Manager.")

headers = {
    'Authorization': f'Bearer {token}',
    'Accept': 'application/vnd.github+json',
    'User-Agent': 'DupeClean-Release-Publisher'
}

# 2. Check existing releases and delete older releases per retention policy
print("Listing existing releases...")
req = urllib.request.Request(f"https://api.github.com/repos/{REPO}/releases", headers=headers)
with urllib.request.urlopen(req, timeout=30) as resp:
    releases = json.loads(resp.read().decode('utf-8'))

for r in releases:
    tag = r.get('tag_name')
    rel_id = r.get('id')
    print(f"Found existing release: {tag} (ID: {rel_id})")
    if tag == COMPONENTS_TAG:
        continue  # current components release: kept across versions
    if tag != VERSION:
        print(f"Deleting older release {tag} (ID: {rel_id}) per user retention policy...")
        del_req = urllib.request.Request(
            f"https://api.github.com/repos/{REPO}/releases/{rel_id}",
            headers=headers,
            method='DELETE'
        )
        try:
            with urllib.request.urlopen(del_req, timeout=30) as del_resp:
                print(f"Deleted older release {tag} successfully.")
        except Exception as e:
            print(f"Could not delete release {tag}: {e}")

        # Delete older tag ref on GitHub
        print(f"Deleting older git tag {tag} from GitHub...")
        del_tag_req = urllib.request.Request(
            f"https://api.github.com/repos/{REPO}/git/refs/tags/{tag}",
            headers=headers,
            method='DELETE'
        )
        try:
            with urllib.request.urlopen(del_tag_req, timeout=30) as del_tag_resp:
                print(f"Deleted older tag {tag} successfully.")
        except Exception as e:
            print(f"Could not delete tag {tag}: {e}")

# 2b. Current components release: create it once and upload any missing pack
def _delete_asset_named(release_id, name):
    req = urllib.request.Request(f"https://api.github.com/repos/{REPO}/releases/{release_id}/assets", headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        for a in json.loads(resp.read().decode('utf-8')):
            if a.get('name') == name:
                print(f"Removing incomplete asset {name} before retrying...")
                del_req = urllib.request.Request(
                    f"https://api.github.com/repos/{REPO}/releases/assets/{a['id']}", headers=headers, method='DELETE')
                urllib.request.urlopen(del_req, timeout=30).close()


def upload_asset(release_id, path, content_type, attempts=3):
    """Upload with curl; GitHub error responses count as failures (--fail-with-body) and are retried."""
    size_mb = path.stat().st_size / (1024 * 1024)
    upload_url = f"https://uploads.github.com/repos/{REPO}/releases/{release_id}/assets?name={path.name}"
    for attempt in range(1, attempts + 1):
        print(f"Uploading asset via high-speed curl: {path.name} ({size_mb:.2f} MB), attempt {attempt}...", flush=True)
        proc = subprocess.run([
            "curl.exe", "-L", "--fail-with-body", "-X", "POST",
            "-H", f"Authorization: Bearer {token}",
            "-H", "Accept: application/vnd.github+json",
            "-H", "X-GitHub-Api-Version: 2022-11-28",
            "-H", f"Content-Type: {content_type}",
            "--data-binary", f"@{str(path)}",
            upload_url,
        ])
        if proc.returncode == 0:
            print(f"\nSUCCESS: Uploaded {path.name} successfully!", flush=True)
            return
        print(f"\nUpload of {path.name} failed (curl exit {proc.returncode}).", flush=True)
        _delete_asset_named(release_id, path.name)
        time.sleep(10 * attempt)
    raise RuntimeError(f"Upload of {path.name} failed after {attempts} attempts")


comp_rel = next((r for r in releases if r.get('tag_name') == COMPONENTS_TAG), None)
if comp_rel is None:
    print(f"Creating components release {COMPONENTS_TAG}...")
    post_req = urllib.request.Request(
        f"https://api.github.com/repos/{REPO}/releases",
        data=json.dumps({
            'tag_name': COMPONENTS_TAG,
            'target_commitish': 'main',
            'name': f'DupeClean AI components ({COMPONENTS_TAG})',
            'body': ("AI components (PyTorch for GPU or CPU) that the lightweight DupeClean package "
                     "downloads by itself on first start. You don't need to download these files: "
                     "get DupeClean from the latest release instead."),
            'draft': False,
            'prerelease': True,
            'make_latest': 'false',
        }).encode('utf-8'),
        headers={**headers, 'Content-Type': 'application/json'},
        method='POST'
    )
    with urllib.request.urlopen(post_req, timeout=30) as resp:
        comp_rel = json.loads(resp.read().decode('utf-8'))
uploaded = {a['name'] for a in comp_rel.get('assets', []) if a.get('state') == 'uploaded'}
for path in PACK_FILES:
    if path.name in uploaded:
        print(f"Components pack {path.name} already published.")
    else:
        upload_asset(comp_rel['id'], path, "application/zip")

# 3. Read release notes
body_text = NOTES_PATH.read_text(encoding="utf-8")

# 4. Check if current release already exists
target_rel = next((r for r in releases if r.get('tag_name') == VERSION), None)

if target_rel:
    rel_id = target_rel['id']
    print(f"Release {VERSION} already exists (ID: {rel_id}). Updating notes...")
    patch_req = urllib.request.Request(
        f"https://api.github.com/repos/{REPO}/releases/{rel_id}",
        data=json.dumps({'name': f'DupeClean {VERSION}', 'body': body_text}).encode('utf-8'),
        headers={**headers, 'Content-Type': 'application/json'},
        method='PATCH'
    )
    with urllib.request.urlopen(patch_req, timeout=30) as resp:
        rel_data = json.loads(resp.read().decode('utf-8'))
else:
    print(f"Creating release {VERSION} on GitHub...")
    post_req = urllib.request.Request(
        f"https://api.github.com/repos/{REPO}/releases",
        data=json.dumps({
            'tag_name': VERSION,
            'target_commitish': 'main',
            'name': f'DupeClean {VERSION}',
            'body': body_text,
            'draft': False,
            'prerelease': False
        }).encode('utf-8'),
        headers={**headers, 'Content-Type': 'application/json'},
        method='POST'
    )
    with urllib.request.urlopen(post_req, timeout=30) as resp:
        rel_data = json.loads(resp.read().decode('utf-8'))
    rel_id = rel_data['id']
    print(f"Created release {VERSION} (ID: {rel_id})!")

# 5. Check if asset already exists on this release
existing_assets = rel_data.get('assets', [])
upload_names = {path.name for path, _ in UPLOADS}
for a in existing_assets:
    if a.get('name') in upload_names:
        print(f"Deleting existing asset {a['name']} (ID: {a['id']})...")
        del_asset_req = urllib.request.Request(
            f"https://api.github.com/repos/{REPO}/releases/assets/{a['id']}",
            headers=headers,
            method='DELETE'
        )
        with urllib.request.urlopen(del_asset_req, timeout=30) as resp:
            print("Deleted old asset.")

# 6. Upload .7z asset via streaming with progress updates
# Clean up any older .7z archives in dist/
for old_archive in [*(ROOT_DIR / "dist").glob("*.7z"), *(ROOT_DIR / "dist").glob("*-app.zip"), *(ROOT_DIR / "dist").glob("*-update-only.zip"), *(ROOT_DIR / "dist").glob("*-lite.zip")]:
    if old_archive.name not in upload_names:
        try:
            print(f"Removing old local archive: {old_archive.name}")
            old_archive.unlink()
        except Exception as e:
            print(f"Could not remove {old_archive.name}: {e}")

for path, content_type in UPLOADS:
    upload_asset(rel_id, path, content_type)

print(f"=== Release {VERSION} published successfully! ===")
