Standalone portable release for Windows x64 featuring NVIDIA RTX GPU acceleration and universal CPU fallback.

> **Which file do I download?** **`…-windows-lite.zip`** (~144 MB, recommended): it downloads the AI components your PC needs on first start. **`…-windows-full.7z`** (~1.55 GB): everything included, for PCs without internet. The other files (`…-update-only.zip`, `update.json`) are used by DupeClean's updater.

### What's New in v2.2.2
- **Automatic in-app updates even when runtime libraries change.** Future updates that upgrade Python, Qt, or PyTorch can now download and apply themselves directly inside DupeClean while preserving your `data/` folder.
- **Safer `lite` component verification.** On startup, DupeClean now verifies that `lib/torch` matches the bundled component catalog and refreshes mismatched packs automatically instead of failing on old libraries.
- **Clearer manual update guidance.** When an update must be downloaded manually (such as upgrading from v2.2.0 to Python 3.12), the prompt points to the `lite` package and advises extracting into a new folder and copying your `data/` folder into it.

### What's New in v2.2.1
- **Updated runtime (Python 3.12) with full cache compatibility.** The standalone package now runs on Python 3.12 with updated PySide6 and PyTorch libraries, and fixes a Windows cache error where 64-bit volume serial numbers could prevent saving file signatures to SQLite. Existing caches from previous versions continue working without rescanning.
- Because this release updates the bundled runtime, clicking **Update to 2.2.1** opens the download page so you can grab the new package while keeping your `data/` folder.

### What's New in v2.2.0
- **Full Scan.** A new tool in the left sidebar runs Duplicate Files, Similar Images and Similar Videos one after another with a single click, so all your files are analyzed and saved in the cache, for example overnight or while you're away. Afterwards a scan in any mode only reads files that are new or changed. The folders are listed once for all three modes, the sidebar shows which mode is running, and your PC won't go to sleep until it's done (the screen can still turn off).
- If you have v2.0.0 or later, update with one click: use the **Update to 2.2.0** button at the top (about 12 MB).

### What's New in v2.1.2
- The update prompt is shorter: it shows only the new version, the one you have and the download size. **See what's new** opens the full release notes.
- **Faster cache upgrades.** When an update changes the cache format, DupeClean now reads only the parts it changes instead of checking the whole cache first: on a 20 GB cache it reads about 4 GB instead of 36 GB. The startup screen shows the real percentage of the upgrade instead of a bar that filled up and stopped.
- If you have v2.0.0 or later, update with one click: use the **Update to 2.1.2** button at the top (about 12 MB).

### What's New in v2.1.1
- **Similar Videos finds copies of the same video in another format.** A video and its copy re-encoded in another codec (for example HEVC and H.264) with different timestamps (as video converters often write) could compare at only 30-85% and were never grouped at 95% or 98%. DupeClean now compares exactly the same moments of both copies, so these copies score 98-100%.
- The video preview now shows the same moment for every copy of a video, whatever its format.
- After updating, the first Similar Videos scan analyzes your videos again (their saved analysis is redone once).
- The **Yes** and **No** buttons of confirmations now have the size of Windows' own dialog buttons.
- If you have v2.0.0 or later, update with one click: use the **Update to 2.1.1** button at the top (about 12 MB).

### What's New in v2.1.0
- **Delete Empty Folders.** A new tool in the left sidebar finds every empty folder inside your Folders to Scan and, after you confirm, deletes them. Excluded Folders, the folders you added and Windows system folders are never touched.
- The **Excluded Folders** box now has the same buttons as **Folders to Scan**: **+ Add Folder**, **- Remove Selected** and **Clear All**.
- Every Yes/No confirmation (Clear Cache, Trash, Move, Delete, Delete Empty Folders) now looks, behaves and sounds the same: **No** is preselected, **Yes** turns red on hover when something is deleted, and the Windows warning sound plays.
- If you have v2.0.0 or later, update with one click: use the **Update to 2.1.0** button at the top (about 12 MB).

### What's New in v2.0.5
- **Network and iSCSI drives tune themselves.** DupeClean can't tell what's behind a NAS or iSCSI drive (hard disks, an SSD cache, a fast or slow link), so it now measures each one's speed during the scan and reads more files at once when that helps, or fewer when it doesn't. On a NAS with an SSD cache this measured up to 7% faster (one run up to 36%); local hard drives and SSDs keep their measured settings.
- **Analyzing similarities** shows how many comparisons are done and how many per second, and its progress bar now moves at an even pace (it used to crawl at first and race at the end). Useful on very large libraries, where this step can take minutes.
- If you have v2.0.0 or later, update with one click: use the **Update to 2.0.5** button at the top (about 12 MB).

### What's New in v2.0.4
- The version number moved from the window title to the bottom of the left sidebar.
- If you have v2.0.0 or later, update with one click: use the **Update to 2.0.4** button at the top (about 12 MB).

### What's New in v2.0.3
- While DupeClean reads images to verify them (first scan after updating to v2.0.2), the status line now shows items/s and MB/s.
- The Help (Technical Pipeline tab) now describes how many files DupeClean reads at the same time from each type of drive.
- If you have v2.0.0, v2.0.1 or v2.0.2, update with one click: use the **Update to 2.0.3** button at the top (about 12 MB).

### What's New in v2.0.2
- **Faster rescans of photos on network and iSCSI drives.** Checking which similar photos are really the same picture no longer reads the photos again: DupeClean keeps a small copy of each photo in its cache while it analyzes it. A rescan of 894 photos (1.5 GB) now reads about 0.2 GB instead of 1.6 GB, and a first scan reads each photo only once.
- The first scan after this update still reads the photos found in groups once, to add them to the cache.
- **Faster scans of USB and mechanical hard drives.** These drives slow down when asked to read several files at once, so DupeClean now reads them one file at a time (two videos at a time) while still decoding photos on every CPU core. Reading whole files from a USB hard drive measured about 155 MB/s this way instead of about 100 MB/s. Network and iSCSI drives get a moderate number of simultaneous reads; SSDs are unchanged.
- **Swap disks without restarting.** DupeClean checks the type of each drive again on every scan, so a disk unplugged and replaced by another one under the same letter is read at the right speed.
- If you have v2.0.0 or v2.0.1, update with one click: use the **Update to 2.0.2** button at the top (about 12 MB).

### What's New in v2.0.1
- **Opens faster.** The DupeClean window appears about twice as fast when you open it. The first time after you download a new version, Windows still checks the new program for a few seconds before it starts; DupeClean now shows up right after that check.
- If you have v2.0.0, update with one click: use the **Update to 2.0.1** button at the top (about 12 MB).

---

📜 **Full version history:** [CHANGELOG.md](https://github.com/MarcSant71/DupeClean/blob/main/CHANGELOG.md)
