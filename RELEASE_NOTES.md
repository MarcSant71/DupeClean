Standalone portable release for Windows x64 featuring NVIDIA RTX GPU acceleration and universal CPU fallback.

> **Which file do I download?** **`…-windows-lite.zip`** (~144 MB, recommended): it downloads the AI components your PC needs on first start. **`…-windows-full.7z`** (~1.55 GB): everything included, for PCs without internet. The other files (`…-update-only.zip`, `update.json`) are used by DupeClean's updater.

### What's New in v2.3.1
- **Delete Empty Folders no longer asks for confirmation.** The folders hold no files, so one click finds and deletes them, and the status bar shows how many were deleted. Excluded Folders are still never touched, and a folder that receives a file in the meantime is kept.
- **Select Worse Versions compares file sizes only within the same format.** With the same pixels, a JPG converted from an iPhone HEIC photo, or a PNG made from a JPG, is larger than its original without being better, and could be chosen to replace it. Now such copies are left for you to decide. More pixels still wins in any format.
- **Only one DupeClean per database.** Opening DupeClean again while it is running now brings the open window to the front instead of starting a second copy on the same database, where the two could overwrite each other's settings or fail while the cache was being cleared or compacted. It also covers a DupeClean folder on a network share opened from two computers, which could damage the database: the second one shows which computer is using it. Copies in different folders have their own database and can still run at the same time.
- **New tagline.** DupeClean now does more than find duplicates: the splash screen (slightly wider), the window title and Help now say "GPU-Powered Duplicate Finder & File Toolkit".

---

📜 **Full version history:** [CHANGELOG.md](https://github.com/MarcSant71/DupeClean/blob/main/CHANGELOG.md)
